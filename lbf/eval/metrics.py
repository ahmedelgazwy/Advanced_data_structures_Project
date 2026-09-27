"""Measurement primitives shared by every benchmark.

* Memory is the length of the serialized bytes of every component (bit arrays
  plus model weights after quantization). It is never estimated from
  parameter counts.
* FPR is the fraction of held-out negatives answered "in set".
* Query time is wall-clock per query from `time.perf_counter_ns`, with garbage
  collection paused and the timer's own overhead subtracted from the summary
  statistics. Reject time is the mean over queries answered "not in set".
"""

from __future__ import annotations

import gc
import math
import time
from typing import Any, Callable, Sequence

import numpy as np


def serialized_size(*components: Any) -> int:
    """Total bytes of `to_bytes()` over filters/models (None entries are skipped)."""
    return sum(len(c.to_bytes()) for c in components if c is not None)


def false_negatives(filt: Any, keys: Sequence) -> int:
    """Number of keys the filter rejects. Must be 0 for every correct filter."""
    return int((~filt.contains_batch(keys)).sum()) if len(keys) else 0


def false_positive_count(filt: Any, negatives: Sequence) -> int:
    return int(filt.contains_batch(negatives).sum()) if len(negatives) else 0


def wilson_interval(successes: int, trials: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (95% by default)."""
    if trials == 0:
        return 0.0, 1.0
    p = successes / trials
    denom = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denom
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def timer_overhead_ns(samples: int = 20_000) -> float:
    """Mean cost of one back-to-back pair of perf_counter_ns calls."""
    clock = time.perf_counter_ns
    total = 0
    for _ in range(samples):
        t0 = clock()
        t1 = clock()
        total += t1 - t0
    return total / samples


def per_query_times_ns(
    fn: Callable[[Any], Any], queries: Sequence, warmup: int = 200
) -> tuple[np.ndarray, np.ndarray]:
    """Time `fn(q)` for each query individually. Returns (ns per query, results)."""
    clock = time.perf_counter_ns
    for q in queries[:warmup]:
        fn(q)
    times = np.empty(len(queries), dtype=np.int64)
    results = [None] * len(queries)
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        for i, q in enumerate(queries):
            t0 = clock()
            r = fn(q)
            t1 = clock()
            times[i] = t1 - t0
            results[i] = r
    finally:
        if gc_was_enabled:
            gc.enable()
    return times, np.asarray(results)


def batched_time_ns(fn: Callable[[Sequence], Any], queries: Sequence, repeats: int = 3) -> float:
    """Best-of-`repeats` ns per query when all queries go through one batch call."""
    if not len(queries):
        return float("nan")
    best = math.inf
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        fn(queries)
        best = min(best, time.perf_counter_ns() - t0)
    return best / len(queries)


def summarize_query_times(times: np.ndarray, answers: np.ndarray, overhead_ns: float = 0.0) -> dict[str, float]:
    """mean / p99 over all queries and mean over rejected queries, in ns."""
    t = times.astype(np.float64) - overhead_ns
    rejected = ~answers.astype(bool)
    return {
        "mean_query_ns": float(t.mean()) if len(t) else float("nan"),
        "p99_query_ns": float(np.percentile(t, 99)) if len(t) else float("nan"),
        "mean_reject_ns": float(t[rejected].mean()) if rejected.any() else float("nan"),
    }
