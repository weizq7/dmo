from functools import partial
from pathlib import Path

import numpy as np
import pytest

from src.evaluation import mauve_cpu as cpu


def matrix_pair(exact, reuse):
    return tuple((x, np.full(len(x), 50)) for x in (exact, reuse))


@pytest.mark.parametrize("quota,expected", [("max 100000", 12), ("250000 100000", 2)])
def test_cpu_budget_respects_affinity_and_quota(monkeypatch, quota, expected):
    monkeypatch.setattr(cpu.os, "sched_getaffinity", lambda pid: set(range(12)))
    monkeypatch.setattr(Path, "read_text", lambda path: quota)
    assert cpu.available_cpus() == expected


def test_parallel_plan_caps_cpu_use_and_honors_overrides(monkeypatch):
    monkeypatch.setattr(cpu, "available_cpus", lambda: 12)
    monkeypatch.delenv("MAUVE_WORKERS", raising=False)
    monkeypatch.delenv("MAUVE_THREADS", raising=False)
    assert cpu.execution_plan(9, workers=9, threads=8)["workers"] == 1
    assert cpu.execution_plan(9, workers=9, threads=4)["workers"] == 3
    assert cpu.execution_plan(1, threads=40)["threads_per_worker"] == 12
    monkeypatch.setenv("MAUVE_WORKERS", "2")
    monkeypatch.setenv("MAUVE_THREADS", "3")
    plan = cpu.execution_plan(9)
    assert plan["workers"] == 2 and plan["threads_per_worker"] == 3
    for workers, threads in [(0, 8), (1, 0), (-1, 8)]:
        with pytest.raises(ValueError):
            cpu.execution_plan(9, workers, threads)
    with pytest.raises(ValueError):
        cpu.execution_plan(0)


def test_invalid_backend_fails_before_launch(monkeypatch):
    monkeypatch.setenv("MAUVE_DISTANCE_BACKEND", "typo")
    with pytest.raises(ValueError, match="BACKEND"):
        cpu.score_feature_pairs({"a": None}, {}, max_text_length=1024)


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((0, 2), np.float32),
        np.ones((2, 3), np.float32),
        np.ones((2, 2)),
        np.full((2, 2), np.nan, np.float32),
    ],
)
def test_rejects_unpaired_or_invalid_features(bad):
    pytest.importorskip("mauve")
    with pytest.raises(ValueError, match="feature"):
        cpu._score("bad", partial(matrix_pair, np.ones((2, 2), np.float32), bad), 1024)


@pytest.mark.parametrize(
    "backend", ["blas", None], ids=["original_index", "default_replicas"]
)
def test_parallel_scores_match_official_complete_datasets(monkeypatch, backend):
    faiss = pytest.importorskip("faiss")
    mauve = pytest.importorskip("mauve")
    from threadpoolctl import threadpool_limits

    rng = np.random.default_rng(42)
    reference = rng.normal(size=(160, 12)).astype(np.float32)
    a = rng.normal(size=(160, 12)).astype(np.float32)
    b = (rng.normal(size=(160, 12)) + 1).astype(np.float32)
    options = dict(
        num_buckets=4,
        pca_max_data=-1,
        kmeans_num_redo=2,
        kmeans_max_iter=8,
        seed=0,
        mauve_scaling_factor=5,
    )
    if backend is None:
        monkeypatch.delenv("MAUVE_DISTANCE_BACKEND", raising=False)
    else:
        monkeypatch.setenv("MAUVE_DISTANCE_BACKEND", backend)
    old_kmeans = faiss.Kmeans
    old_threshold = faiss.cvar.distance_compute_blas_threshold
    old_threads = faiss.omp_get_max_threads()
    try:
        faiss.omp_set_num_threads(2)
        with threadpool_limits(limits=1, user_api="blas"):
            expected = {}
            # Same q, different p: a global/shared p (or caching on q alone) is incorrect.
            for name, p in (("a", reference), ("b", b)):
                result = mauve.compute_mauve(p_features=p, q_features=a, **options)
                expected[name] = dict(
                    mauve=float(result.mauve), mauve_star=float(result.mauve_star)
                )
        scores, runtime = cpu.score_feature_pairs(
            {"a": partial(matrix_pair, reference, a), "b": partial(matrix_pair, b, a)},
            options,
            max_text_length=1024,
            workers=2,
            threads=2,
        )
        assert expected["a"] != expected["b"]
        for name, metrics in expected.items():
            for key, value in metrics.items():
                assert scores[name][key] == value
            assert scores[name]["samples_per_side"] == len(a)
            assert (
                scores[name]["exact_feature_truncation_rate"]
                == scores[name]["reuse_feature_truncation_rate"]
                == 0.0
            )
        assert runtime["distance_backend"] == (backend or "replicas")
        assert runtime["jobs"] == 2
        assert set(runtime["score_seconds"]) == {"a", "b"}
        # FAISS changes are confined to spawned scoring processes.
        assert faiss.Kmeans is old_kmeans
        assert faiss.cvar.distance_compute_blas_threshold == old_threshold
        assert faiss.omp_get_max_threads() == 2
    finally:
        faiss.omp_set_num_threads(old_threads)
