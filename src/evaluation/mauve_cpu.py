"""Official MAUVE scoring with bounded processes and parallel FAISS queries."""

from __future__ import annotations

import math
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

_OPTIONS = None


def available_cpus():
    """Respect process affinity and a container CPU quota, when present."""
    count = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else (os.cpu_count() or 1)
    )
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            count = min(count, max(1, math.floor(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    return max(1, count)


def execution_plan(job_count, workers=None, threads=None):
    if job_count < 1:
        raise ValueError("At least one MAUVE job is required")
    cpus = available_cpus()
    threads = int(
        threads if threads is not None else os.environ.get("MAUVE_THREADS", "8")
    )
    requested = workers if workers is not None else os.environ.get("MAUVE_WORKERS")
    if threads < 1 or (requested is not None and int(requested) < 1):
        raise ValueError("MAUVE_WORKERS and MAUVE_THREADS must be positive")
    threads = min(threads, cpus)
    workers = min(
        job_count,
        max(1, cpus // threads),
        int(requested) if requested is not None else 6,
    )
    return dict(
        workers=workers,
        threads_per_worker=threads,
        blas_threads=1,
        available_cpus=cpus,
    )


def _initialize(options, threads, backend):
    global _OPTIONS
    omp_threads = 1 if backend == "replicas" else threads
    os.environ.update(
        OMP_NUM_THREADS=str(omp_threads),
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_WAIT_POLICY="PASSIVE",
    )
    import faiss
    from threadpoolctl import threadpool_limits

    threadpool_limits(limits=1)
    faiss.omp_set_num_threads(omp_threads)
    if backend == "replicas":
        original_kmeans = faiss.Kmeans

        class QueryParallelKmeans(original_kmeans):
            def set_index(self):
                super().set_index()
                if (
                    self.gpu
                    or self.cp.spherical
                    or self.cp.__class__ != faiss.ClusteringParameters
                ):
                    raise ValueError(
                        "Query parallelism requires ordinary CPU L2 clustering"
                    )
                # Every index holds ALL centroids. Only query rows are split;
                # clustering still operates on the complete feature dataset.
                self._replicas = [faiss.IndexFlatL2(self.d) for _ in range(threads)]
                self.index = faiss.IndexReplicas(self.d, True)
                for replica in self._replicas:
                    self.index.addIndex(replica)

        # Private to this spawned process; official MAUVE source, PCA, clustering
        # iterations, initializations and best-restart selection are unchanged.
        faiss.Kmeans = QueryParallelKmeans
    _OPTIONS = options


def _score(name, load_pair, max_text_length):
    import mauve

    started = time.monotonic()
    print(f"MAUVE_STARTED {name}", flush=True)
    (p, p_lengths), (q, q_lengths) = load_pair()
    if p.ndim != 2 or q.shape != p.shape or not all(p.shape):
        raise ValueError(
            "Expected equal, nonempty exact-KV and KV-reuse feature matrices"
        )
    for matrix, lengths in ((p, p_lengths), (q, q_lengths)):
        if (
            matrix.dtype != np.float32
            or not np.isfinite(matrix).all()
            or lengths.shape != (len(matrix),)
            or np.any(lengths <= 0)
        ):
            raise ValueError("Invalid feature matrix or scorer token lengths")
    result = mauve.compute_mauve(p_features=p, q_features=q, verbose=False, **_OPTIONS)
    seconds = time.monotonic() - started
    print(f"MAUVE_COMPLETE {name} seconds={seconds:.3f}", flush=True)
    return (
        name,
        dict(
            mauve=float(result.mauve),
            mauve_star=float(result.mauve_star),
            samples_per_side=len(p),
            exact_feature_truncation_rate=float(np.mean(p_lengths > max_text_length)),
            reuse_feature_truncation_rate=float(np.mean(q_lengths > max_text_length)),
        ),
        seconds,
    )


def score_feature_pairs(
    jobs, options, *, max_text_length, workers=None, threads=None, on_result=None
):
    """Load each complete (exact, reuse) pair inside its worker; never pool seeds."""
    started = time.monotonic()
    plan = execution_plan(len(jobs), workers, threads)
    backend = os.environ.get("MAUVE_DISTANCE_BACKEND", "replicas")
    if backend not in ("blas", "replicas"):
        raise ValueError("MAUVE_DISTANCE_BACKEND must be blas or replicas")
    print(
        f"MAUVE_PLAN pairs={len(jobs)} "
        f"workers={plan['workers']} threads={plan['threads_per_worker']} backend={backend}",
        flush=True,
    )
    results, timings = {}, {}
    # Spawn avoids forking a previously initialized Torch/OpenMP runtime.
    with ProcessPoolExecutor(
        max_workers=plan["workers"],
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_initialize,
        initargs=(options, plan["threads_per_worker"], backend),
    ) as pool:
        futures = [
            pool.submit(_score, name, load_pair, max_text_length)
            for name, load_pair in jobs.items()
        ]
        for future in as_completed(futures):
            name, score, seconds = future.result()
            results[name], timings[str(name)] = score, seconds
            if on_result is not None:
                on_result(name, score)
    metadata = dict(
        **plan,
        jobs=len(jobs),
        distance_backend=backend,
        score_seconds=timings,
        wall_seconds=time.monotonic() - started,
    )
    return results, metadata
