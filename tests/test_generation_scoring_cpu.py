import json

import numpy as np
import pytest

from src.evaluation import generation_scoring as scoring
from src.evaluation.generation_metrics import generation_metrics
from tests.test_generation_protocol import record


class Decoder:
    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert skip_special_tokens and not clean_up_tokenization_spaces
        return " ".join(map(str, (i for i in ids if i != 0)))


def test_cropped_inputs_use_generator_ids_include_prompt_and_stop_at_eos():
    manifest = [dict(sample_id=0, prompt_ids=[9, 17])]

    def texts(seq, cap, full_text=None):
        full = Decoder().decode(
            [9, 17] + seq, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return scoring.capped_texts(
            manifest,
            [
                dict(
                    sample_id=0,
                    token_ids=seq,
                    generated_tokens=len(seq),
                    full_text=full if full_text is None else full_text,
                )
            ],
            Decoder(),
            cap,
        )

    assert texts([3, 0], 32) == ["9 17 3"]
    assert texts([3] * 32 + [4], 32) == ["9 17" + " 3" * 32]
    with pytest.raises(ValueError, match="original generation"):
        texts([3, 0], 512, "no prompt")


def test_full_fidelity_pipeline_keeps_efficiency_and_never_mixes_corpora(
    tmp_path, monkeypatch
):
    # Real feature paths, digests, rank reassembly and summaries; no GPU required.
    size, ranks = 4, 2
    manifest = [dict(sample_id=i, prompt_ids=[100 + i]) for i in range(size)]
    protocol = dict(
        label="Test model",
        recurrence="vanilla",
        world_size=ranks,
        feature_batch_size=2,
        prompt_tokens=1,
    )
    exp = dict(fingerprint="unit", paths=dict(manifest=None), protocol=protocol)
    decoder = Decoder()

    def rows(mode, seed):
        result = []
        for i in range(size):
            n = 1 if i == 0 else 512
            r = record(n, eos=i == 0)
            if mode == 2:
                r["work"].update(decode_loops=2 * (n - 1), background_decode_loops=0)
            ids = [0] if i == 0 else [seed + (mode == 2)] * n
            r.update(
                sample_id=i,
                token_ids=ids,
                full_text=decoder.decode(
                    [100 + i] + ids,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                ),
            )
            r["decode_visible_seconds"] /= mode + 1
            result.append(r)
        return result

    def encode(_scorer, _model, texts):
        x = np.asarray(
            [[len(t.split()), int(t.split()[0]), int(t.split()[-1])] for t in texts],
            dtype=np.float32,
        )
        return x, x[:, 0].astype(int)

    monkeypatch.setattr(scoring, "SAMPLE_COUNT", size)
    monkeypatch.setitem(scoring.SCORER_PROTOCOL, "hidden_size", 3)
    monkeypatch.setattr(scoring, "load_manifest", lambda _: manifest)
    monkeypatch.setattr(scoring, "generation_tokenizer", lambda _: decoder)
    monkeypatch.setattr(scoring, "scorer_model", lambda _: (None, None))
    monkeypatch.setattr(scoring, "encode_batch", encode)
    monkeypatch.setattr(scoring, "load_records", lambda o, e, m, s: rows(m, s))
    monkeypatch.setattr(
        scoring, "load_record_shard", lambda o, e, m, s, r: rows(m, s)[r::ranks]
    )
    for rank in range(ranks):
        scoring.feature_job(exp, tmp_path, rank)
    assert len(list((tmp_path / "features").rglob("*.npz"))) == 60

    def score(jobs, options, *, max_text_length):
        out = {}
        for (cap, seed), load in jobs.items():
            (p, lp), (q, lq) = load()
            for mode, x, lengths in [(1, p, lp), (2, q, lq)]:
                np.testing.assert_array_equal(x[:, 0], [1] + [1 + cap] * 3)
                np.testing.assert_array_equal(x[:, 1], np.arange(100, 104))
                np.testing.assert_array_equal(x[:, 2], [100] + [seed + (mode == 2)] * 3)
                np.testing.assert_array_equal(lengths, x[:, 0])
            out[cap, seed] = dict(samples_per_side=size, mauve=seed / 5000)
        return out, {}

    monkeypatch.setattr(scoring, "score_feature_pairs", score)
    scoring.aggregate_job(exp, tmp_path)
    report = json.loads((tmp_path / "summary.json").read_text())
    prefill, decode_inputs = (
        len(scoring.SEEDS) * size * 8,
        len(scoring.SEEDS) * (size - 1) * 511,
    )
    savings = 1 - (prefill + 2 * decode_inputs) / (prefill + 8 * decode_inputs)
    assert report["kv_entries"]["kv_entry_savings_vs_exact"] == savings
    assert f"**{savings:.1%}**" in (tmp_path / "RESULTS.md").read_text()
    assert (
        len(report["per_seed"]) == 9
        and len(report["kv_reuse_fidelity"]["per_seed"]) == 15
    )
    assert all(
        s["checked_samples"] == size for s in report["coupled_mode0_mode1_checks"]
    )
    assert set(report["kv_reuse_fidelity"]["by_cap"]) == {
        "32",
        "64",
        "128",
        "256",
        "512",
    }
    for vals in report["kv_reuse_fidelity"]["by_cap"].values():
        assert vals["mauve"]["std"] == pytest.approx(
            np.std(scoring.SEEDS, ddof=1) / 5000
        )
    for row in report["per_seed"]:
        assert "mauve" not in row and row["decode_speedup_vs_mode0"] == pytest.approx(
            row["mode"] + 1
        )
        for k, v in generation_metrics(rows(row["mode"], row["seed"])).items():
            assert row[k] == v
    # Swapping one seed's feature file must not silently produce a plausible score.
    a = scoring.feature_path(tmp_path, 32, 1, 1234, 1)
    b = scoring.feature_path(tmp_path, 32, 1, 2345, 1)
    a.write_bytes(b.read_bytes())
    with pytest.raises(ValueError, match="different texts/protocol"):
        scoring.aggregate_job(exp, tmp_path)


def test_missing_seed_is_not_a_three_seed_score():
    with pytest.raises(ValueError, match="grid"):
        scoring.fidelity_summary({(32, 1234): {"mauve": 0.9}})
