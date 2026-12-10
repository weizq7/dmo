"""Pinned GPT-2-large features and official MAUVE aggregation."""

from __future__ import annotations

import statistics
import time
from functools import partial
from pathlib import Path

import numpy as np

from .generation_metrics import display_mean_sd, generation_metrics, mean_sd, text_hash
from .generation_protocol import (
    CONTINUATION_CAPS,
    MODES,
    SAMPLE_COUNT,
    SCORER_PROTOCOL,
    SEEDS,
    atomic_json,
    load_manifest,
    load_record_shard,
    load_records,
)
from .mauve_cpu import score_feature_pairs


def scorer_model(experiment):
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    path = experiment["paths"]["scorer"]
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    tokenizer.truncation_side = "right"
    model = (
        AutoModel.from_pretrained(path, local_files_only=True, dtype=torch.float32)
        .eval()
        .to("cuda")
    )
    return tokenizer, model


def encode_batch(tokenizer, model, texts):
    import torch

    encoded = tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"]
    lengths = [len(ids) for ids in encoded]
    if not all(lengths):
        raise ValueError("Cannot featurize an empty prompt-plus-continuation")
    clipped = [ids[: SCORER_PROTOCOL["max_text_length"]] for ids in encoded]
    inputs = tokenizer.pad(
        {"input_ids": clipped}, padding=True, return_tensors="pt"
    ).to("cuda")
    with torch.inference_mode():
        states = model(**inputs, use_cache=False, return_dict=True).last_hidden_state
        vectors = states[
            torch.arange(len(texts), device="cuda"), inputs.attention_mask.sum(1) - 1
        ]
        vectors = vectors.float().cpu().numpy()
    if vectors.shape != (len(texts), 1280) or not np.isfinite(vectors).all():
        raise RuntimeError("Invalid GPT-2-large feature vectors")
    return vectors, lengths


def check_scorer(experiment, output):
    import torch

    tokenizer, model = scorer_model(experiment)
    texts = [
        "A short test.",
        "This is a synthetic feature extraction compatibility check.",
    ]
    together, _ = encode_batch(tokenizer, model, texts)
    differences = []
    for index, text in enumerate(texts):
        single, _ = encode_batch(tokenizer, model, [text])
        torch.testing.assert_close(
            torch.from_numpy(together[index]),
            torch.from_numpy(single[0]),
            atol=5e-4,
            rtol=1e-4,
        )
        differences.append(float(np.max(np.abs(together[index] - single[0]))))
    atomic_json(
        Path(output) / "scorer_check.json",
        dict(
            passed=True,
            padding_max_abs_differences=differences,
            experiment_fingerprint=experiment["fingerprint"],
        ),
    )


def generation_tokenizer(experiment):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        experiment["paths"]["tokenizer"], local_files_only=True
    )


def capped_texts(manifest, rows, tokenizer, cap):
    """Crop generated IDs, not decoded text or GPT-2 IDs. Always include the prompt."""
    if cap not in CONTINUATION_CAPS:
        raise ValueError(f"Unknown continuation cap: {cap}")
    texts = []
    for row in rows:
        prompt = manifest[row["sample_id"]]
        if (
            prompt["sample_id"] != row["sample_id"]
            or len(row["token_ids"]) != row["generated_tokens"]
        ):
            raise ValueError(
                "Generation/manifest alignment or generated length mismatch"
            )
        text = tokenizer.decode(
            prompt["prompt_ids"] + row["token_ids"][:cap],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        if row["generated_tokens"] <= cap and text != row["full_text"]:
            raise ValueError(
                "Decoded full-length input differs from the original generation"
            )
        texts.append(text)
    return texts


def feature_path(output, cap, mode, seed, rank):
    return (
        Path(output)
        / "features"
        / f"cap{cap}"
        / f"mode{mode}_seed{seed}_rank{rank}.npz"
    )


def feature_job(experiment, output, rank):
    scorer, model = scorer_model(experiment)
    decoder = generation_tokenizer(experiment)
    manifest = load_manifest(experiment["paths"]["manifest"])
    batch_size = experiment["protocol"]["feature_batch_size"]
    ids = np.arange(
        rank, SAMPLE_COUNT, experiment["protocol"]["world_size"], dtype=np.int64
    )
    for seed in SEEDS:
        for mode in (1, 2):
            rows = load_record_shard(output, experiment, mode, seed, rank)
            for cap in CONTINUATION_CAPS:
                path = feature_path(output, cap, mode, seed, rank)
                texts = capped_texts(manifest, rows, decoder, cap)
                digest = text_hash(texts)
                if path.exists():
                    with np.load(path, allow_pickle=False) as data:
                        validate_feature_shard(
                            data, ids, digest, experiment["fingerprint"]
                        )
                    continue
                vectors, lengths = [], []
                for start in range(0, len(texts), batch_size):
                    x, n = encode_batch(
                        scorer, model, texts[start : start + batch_size]
                    )
                    vectors.append(x)
                    lengths.extend(n)
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(".tmp.npz")
                np.savez(
                    temporary,
                    ids=ids,
                    features=np.concatenate(vectors),
                    token_lengths=np.asarray(lengths),
                    text_sha256=digest,
                    experiment_fingerprint=experiment["fingerprint"],
                )
                temporary.replace(path)
                print(f"FEATURES_COMPLETE cap={cap} {path.name}", flush=True)


def validate_feature_shard(data, ids, digest, fingerprint):
    x, lengths = data["features"], data["token_lengths"]
    if (
        str(data["text_sha256"]) != digest
        or str(data["experiment_fingerprint"]) != fingerprint
        or not np.array_equal(data["ids"], ids)
        or x.shape != (len(ids), SCORER_PROTOCOL["hidden_size"])
        or x.dtype != np.float32
        or lengths.shape != (len(ids),)
        or lengths.dtype.kind not in "iu"
        or not np.isfinite(x).all()
        or np.any(lengths <= 0)
    ):
        raise ValueError(
            "Feature shard is incomplete or belongs to different texts/protocol"
        )
    return x, lengths


def read_features(output, experiment, cap, mode, seed, digests):
    vectors = np.empty((SAMPLE_COUNT, SCORER_PROTOCOL["hidden_size"]), dtype=np.float32)
    lengths = np.empty(SAMPLE_COUNT, dtype=np.int64)
    world_size = experiment["protocol"]["world_size"]
    for rank in range(world_size):
        ids = np.arange(rank, SAMPLE_COUNT, world_size, dtype=np.int64)
        with np.load(
            feature_path(output, cap, mode, seed, rank), allow_pickle=False
        ) as data:
            vectors[ids], lengths[ids] = validate_feature_shard(
                data, ids, digests[rank], experiment["fingerprint"]
            )
    return vectors, lengths


def read_pair(output, experiment, cap, seed, digests):
    return [
        read_features(output, experiment, cap, mode, seed, digests[mode])
        for mode in (1, 2)
    ]


def paired_check(baseline, exact):
    if len(baseline) != len(exact):
        raise ValueError("Mode 0/1 sample counts differ")
    mismatches = [
        a["sample_id"]
        for a, b in zip(baseline, exact)
        if any(a[k] != b[k] for k in ("sample_id", "token_ids", "exit_depths"))
    ]
    if mismatches:
        raise ValueError(
            f"Coupled mode 0/1 equivalence failed at sample IDs {mismatches[:20]}"
        )
    return dict(coupled_sequence_mismatches=0, checked_samples=len(baseline))


def fidelity_summary(quality):
    expected = [(cap, seed) for cap in CONTINUATION_CAPS for seed in SEEDS]
    if set(quality) != set(expected):
        raise ValueError("Incomplete or unexpected cap/seed grid for KV-reuse fidelity")
    by_cap = {}
    for cap in CONTINUATION_CAPS:
        values = [quality[cap, seed]["mauve"] for seed in SEEDS]
        by_cap[str(cap)] = {
            "mauve": {
                "mean": statistics.mean(values),
                "std": statistics.stdev(values),
                "n_defined": len(values),
            }
        }
    return dict(
        p="mode1_exact_kv",
        q="mode2_kv_reuse",
        mauve_seed=SCORER_PROTOCOL["mauve"]["seed"],
        per_seed=[
            dict(cap_tokens=cap, generation_seed=seed, **quality[cap, seed])
            for cap, seed in expected
        ],
        by_cap=by_cap,
    )


def kv_entry_summary(scores, *, prompt_tokens):
    """Appendix D.2: count distinct token-depth entries on the Mode 2 trajectories."""
    reuse = [r for r in scores if r["mode"] == 2]
    if sorted(r["seed"] for r in reuse) != sorted(SEEDS):
        raise ValueError("Expected one Mode 2 result per generation seed")
    depth = 8  # Required by the checkpoint protocol.
    if prompt_tokens <= 0 or any(
        r["n"] <= 0
        or not (
            0
            <= r["decode_input_tokens"]
            <= r["executed_decode_loops"]
            <= depth * r["decode_input_tokens"]
        )
        for r in reuse
    ):
        raise ValueError("Invalid Mode 2 sequence, prefill or decode counts")
    prefill = sum(r["n"] for r in reuse) * prompt_tokens * depth
    # The first emission comes from prefill. For Mode 2 the timed decoder verifies
    # executed_decode_loops == sum(exit_depths[1:]) on each sequence.
    distinct = prefill + sum(r["executed_decode_loops"] for r in reuse)
    exact = prefill + depth * sum(r["decode_input_tokens"] for r in reuse)
    return {
        "prefill_entries": prefill,
        "mode2_distinct_entries": distinct,
        "exact_entries_on_same_sequences": exact,
        "kv_entry_savings_vs_exact": 1 - distinct / exact,
    }


def summarize(scores, equivalence, experiment, quality):
    fields = [
        "repeat_4gram",
        "mean_generated_tokens",
        "sampled_mean_depth",
        "sampled_decode_mean_depth",
        "decode_ms_per_token",
        "decode_speedup_vs_mode0",
        "decode_compute_ratio_vs_mode0",
        "mean_service_seconds",
        "matmul_tflops_per_sample",
        "decode_matmul_gflops_per_generated_token",
        "executed_loops_per_decode_input",
        "foreground_loops_per_decode_input",
        "background_loops_per_decode_input",
    ]
    for seed in SEEDS:
        baseline = next(r for r in scores if r["seed"] == seed and r["mode"] == 0)
        for row in [r for r in scores if r["seed"] == seed]:
            latency = row["decode_ms_per_token"]
            row["decode_speedup_vs_mode0"] = (
                baseline["decode_ms_per_token"] / latency
                if latency and baseline["decode_ms_per_token"] is not None
                else None
            )
            compute = baseline["decode_matmul_gflops_per_generated_token"]
            row["decode_compute_ratio_vs_mode0"] = (
                row["decode_matmul_gflops_per_generated_token"] / compute
                if compute
                else None
            )
    grouped = {
        str(mode): {
            key: mean_sd([r[key] for r in scores if r["mode"] == mode])
            for key in fields
        }
        for mode in MODES
    }
    return dict(
        per_seed=scores,
        three_seed_summary=grouped,
        kv_entries=kv_entry_summary(
            scores, prompt_tokens=experiment["protocol"]["prompt_tokens"]
        ),
        kv_reuse_fidelity=fidelity_summary(quality),
        coupled_mode0_mode1_checks=equivalence,
        experiment_fingerprint=experiment["fingerprint"],
        model=experiment["protocol"]["label"],
        recurrence=experiment["protocol"]["recurrence"],
        scorer=SCORER_PROTOCOL,
        flops_definition="Executed dense GEMM-equivalent FLOPs: QKVO, SwiGLU, QK/AV, vocabulary and exit heads; GRT adds 10*hidden_size^2 per loop-token. Excludes elementwise operations, memory movement, and scheduling.",
        notes=[
            "Decode latency = 1000 * total time between first and last emitted token / total (generated_tokens - 1).",
            "Prompt prefill, TTFT, and final background drain are reported separately. Service time includes drain.",
            "Mode 0 and mode 1 both complete all eight loops; actual loop counters include background work.",
            "Mean exit depth includes the first emitted token. Sampled decode depth and actual loops exclude prefill.",
            "Decode GEMM FLOPs per generated token include the first-token readout and divide by generated_tokens.",
            "Means and sample standard deviations are across three sampling seeds, not prompt-level confidence intervals.",
            "Speedups use this checkpoint's own mode 0. Do not compare absolute latency across different machines.",
        ],
    )


def write_report(output, summary):
    output = Path(output)
    atomic_json(output / "summary.json", summary)
    checks = summary["coupled_mode0_mode1_checks"]
    checked = sum(row["checked_samples"] for row in checks)
    equivalence = (
        f"passed for {checked:,} paired prompts"
        if checks and all(row["coupled_sequence_mismatches"] == 0 for row in checks)
        else "not verified"
    )
    lines = [
        f"# {summary['model']}: text-continuation comparison",
        "",
        "Mean ± sample SD over 3 sampling seeds; 5,000 identical prompts per seed and mode.",
        "",
        "## Decoding efficiency (512-token cap)",
        "",
        "| Mode | Decode ms/token ↓ | Speedup vs mode 0 | Mean exit depth | Executed loops/decode input | Matmul TFLOPs/sample ↓ | Decode GEMM GFLOPs/token ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    names = {
        0: "0 — Full depth",
        1: "1 — Exact early emission",
        2: "2 — Early exit + KV reuse",
    }
    fields = (
        "decode_ms_per_token",
        "decode_speedup_vs_mode0",
        "sampled_mean_depth",
        "executed_loops_per_decode_input",
        "matmul_tflops_per_sample",
        "decode_matmul_gflops_per_generated_token",
    )
    for mode in MODES:
        group = summary["three_seed_summary"][str(mode)]
        lines.append(
            f"| {names[mode]} | "
            + " | ".join(display_mean_sd(group[k]) for k in fields)
            + " |"
        )
    lines += [
        "",
        "Mode 2 vs. exact KV (including prefill): "
        f"**{summary['kv_entries']['kv_entry_savings_vs_exact']:.1%}** fewer distinct KV entries.",
        "",
        f"Mode 0/1 token and exit-depth equivalence: {equivalence}.",
        "",
        "## KV-reuse fidelity (Figure 6)",
        "",
        "MAUVE compares this checkpoint’s exact-KV and KV-reuse generations on the same prompts and seed.",
        "",
        "| Continuation cap (tokens) | MAUVE (exact KV vs. KV reuse) ↑ |",
        "|---:|---:|",
    ]
    for cap, values in summary["kv_reuse_fidelity"]["by_cap"].items():
        lines.append(f"| {cap} | {display_mean_sd(values['mauve'])} |")
    lines += [
        "",
        "## Per-seed efficiency",
        "",
        "| Mode | Seed | Decode ms/token | Mean exit depth | Executed loops/decode input |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summary["per_seed"]:
        cells = [
            "N/A" if row[k] is None else f"{row[k]:.6f}"
            for k in (
                "decode_ms_per_token",
                "sampled_mean_depth",
                "executed_loops_per_decode_input",
            )
        ]
        lines.append(f"| {row['mode']} | {row['seed']} | " + " | ".join(cells) + " |")
    lines += [
        "",
        *["- " + note for note in summary["notes"]],
        "",
        summary["flops_definition"],
        "",
        "See `summary.json` for per-seed MAUVE, lengths, repetition, TTFT, drain, service time and feature truncation rates.",
    ]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n")


def aggregate_job(experiment, output):
    started = time.monotonic()
    output = Path(output)
    manifest = load_manifest(experiment["paths"]["manifest"])
    tokenizer = generation_tokenizer(experiment)
    workers = experiment["protocol"]["world_size"]
    scores, equivalence, feature_jobs = [], [], {}
    for seed in SEEDS:
        baseline = load_records(output, experiment, 0, seed)
        exact = load_records(output, experiment, 1, seed)
        equivalence.append(dict(seed=seed, **paired_check(baseline, exact)))
        digests = {cap: {} for cap in CONTINUATION_CAPS}
        for mode in MODES:
            rows = (
                baseline
                if mode == 0
                else (
                    exact if mode == 1 else load_records(output, experiment, mode, seed)
                )
            )
            name = f"mode{mode}_seed{seed}"
            scores.append(
                dict(mode=mode, seed=seed, n=len(rows), **generation_metrics(rows))
            )
            if mode in (1, 2):
                for cap in CONTINUATION_CAPS:
                    texts = capped_texts(manifest, rows, tokenizer, cap)
                    digests[cap][mode] = [
                        text_hash(texts[rank::workers]) for rank in range(workers)
                    ]
            print(f"METRICS_READY {name}", flush=True)
        for cap in CONTINUATION_CAPS:
            feature_jobs[cap, seed] = partial(
                read_pair, output, experiment, cap, seed, digests[cap]
            )
    quality, runtime = score_feature_pairs(
        feature_jobs,
        SCORER_PROTOCOL["mauve"],
        max_text_length=SCORER_PROTOCOL["max_text_length"],
    )
    summary = summarize(scores, equivalence, experiment, quality)
    for row in scores:
        atomic_json(output / f"mode{row['mode']}_seed{row['seed']}_metrics.json", row)
    write_report(output, summary)
    runtime["aggregate_seconds"] = time.monotonic() - started
    atomic_json(output / "aggregation_runtime.json", runtime)
    print("SCORING_COMPLETE", flush=True)
