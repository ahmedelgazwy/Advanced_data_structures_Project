"""Explain how a filter answers one query: the score, the path through the filter, and who answered.

Each `explain_*` function follows exactly the rule of the filter's own `contains`, so the
explained answer always equals `filter.contains(x)` (tests/test_demo.py checks this).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from lbf.filters import (
    AdaptiveLBF,
    BloomFilter,
    CascadedLBF,
    LearnedBloomFilter,
    PartitionedLBF,
    SandwichedLBF,
)
from lbf.filters.bloom import ALL, EMPTY
from lbf.filters.learned import region_index


@dataclass
class Explanation:
    answer: bool  # True = "in the set"
    answered_by: str  # the component whose answer is final
    steps: list[str] = field(default_factory=list)
    score: float | None = None  # model score in [0, 1], if the model was evaluated
    trees: int | None = None  # CLBF: boosting trees evaluated for this query
    model_called: bool = False


def _bloom_step(bf: BloomFilter, x, name: str) -> tuple[bool, str]:
    """Query one Bloom filter and describe the result."""
    if bf.mode == ALL:
        return True, f"{name} accepts everything (FPR 1)"
    if bf.mode == EMPTY:
        return False, f"{name} is empty, so it rejects"
    hit = bf.contains(x)
    verdict = "all probed bits set: maybe in set" if hit else "a probed bit is 0: definitely not in set"
    return hit, f"{name} ({bf.k} probes, {bf.m:,} bits): {verdict}"


def explain_bloom(f: BloomFilter, x) -> Explanation:
    hit, step = _bloom_step(f, x, "Bloom filter")
    return Explanation(hit, "Bloom filter", [step])


def explain_lbf(f: LearnedBloomFilter, x) -> Explanation:
    s = float(f.model.score(x))
    if s >= f.threshold:
        return Explanation(True, "model", [f"model score {s:.4f} >= threshold {f.threshold:.4f}: accept"], s,
                           model_called=True)
    hit, step = _bloom_step(f.backup, x, "backup filter")
    return Explanation(hit, "backup filter",
                       [f"model score {s:.4f} < threshold {_fmt_threshold(f.threshold)}: ask the backup filter", step],
                       s, model_called=True)


def explain_sandwiched(f: SandwichedLBF, x) -> Explanation:
    hit, step = _bloom_step(f.initial, x, "initial filter")
    if not hit:
        return Explanation(False, "initial filter", [step + " (the model is never called)"])
    e = explain_lbf(f, x)  # same rule after the initial filter
    e.steps = [step] + e.steps
    return e


def explain_plbf(f: PartitionedLBF, x) -> Explanation:
    s = float(f.model.score(x))
    region = int(region_index(f.boundaries, np.array([s]))[0])
    k = len(f.filters)
    lo, hi = f.boundaries[region - 1], f.boundaries[region]
    fpr = f", region FPR {f.plan.region_fpr[region - 1]:.2g}" if f.plan is not None else ""
    hit, step = _bloom_step(f.filters[region - 1], x, f"region {region} filter")
    return Explanation(hit, f"region {region} of {k}",
                       [f"model score {s:.4f} falls in region {region} of {k} (scores {lo:.4f}-{hi:.4f}{fpr})",
                        step], s, model_called=True)


def explain_adabf(f: AdaptiveLBF, x) -> Explanation:
    s = float(f.model.score(x))
    group = int(region_index(f.boundaries, np.array([s]))[0])
    k = int(f.probes[group - 1])
    hit = bool(f.contains_scored(x, s))
    if k == 0:
        how = "this group checks 0 probes: accept"
    else:
        how = f"checks {k} of {int(max(f.probes))} probes in the shared bit array: " + (
            "all set, maybe in set" if hit else "a bit is 0, not in set")
    return Explanation(hit, f"group {group} of {len(f.probes)}",
                       [f"model score {s:.4f} falls in group {group} of {len(f.probes)}", how], s,
                       model_called=True)


def explain_clbf(f: CascadedLBF, x) -> Explanation:
    if f.depth == 0:
        hit, step = _bloom_step(f.trunks[0], x, "plain Bloom filter (the plan stores no model)")
        return Explanation(hit, "Bloom filter", [step], trees=0)
    steps: list[str] = []
    scores = f.model.iter_raw_scores(x, f.depth)
    raw = 0.0
    for j in range(f.depth):
        hit, step = _bloom_step(f.trunks[j], x, f"stage {j + 1} trunk filter")
        if f.trunks[j].mode != ALL or not hit:
            steps.append(step)
        if not hit:
            return Explanation(False, f"trunk filter, stage {j + 1}", steps, _sigmoid(raw) if j else None,
                               trees=j, model_called=j > 0)
        raw = next(scores)
        if j < f.depth - 1:
            if raw > f.branch_thresholds[j]:
                steps.append(f"tree {j + 1}: running score {_sigmoid(raw):.4f} is above the stage-{j + 1} branch "
                             "threshold: exit early")
                hit, step = _bloom_step(f.branches[j], x, f"stage {j + 1} branch filter")
                steps.append(step)
                return Explanation(hit, f"branch filter, stage {j + 1}", steps, _sigmoid(raw), trees=j + 1,
                                   model_called=True)
        else:
            r = int(np.searchsorted(f.final_thresholds, raw, side="left"))
            steps.append(f"after {f.depth} trees: score {_sigmoid(raw):.4f} falls in final region {r + 1} "
                         f"of {len(f.finals)}")
            hit, step = _bloom_step(f.finals[r], x, f"final region {r + 1} filter")
            steps.append(step)
            return Explanation(hit, f"final region {r + 1} of {len(f.finals)}", steps, _sigmoid(raw),
                               trees=f.depth, model_called=True)
    raise AssertionError("cascade has no terminal stage")


def explain(f, x) -> Explanation:
    for cls, fn in ((CascadedLBF, explain_clbf), (SandwichedLBF, explain_sandwiched), (PartitionedLBF, explain_plbf),
                    (AdaptiveLBF, explain_adabf), (LearnedBloomFilter, explain_lbf), (BloomFilter, explain_bloom)):
        if isinstance(f, cls):
            return fn(f, x)
    raise TypeError(f"no explanation for {type(f).__name__}")


def _sigmoid(raw: float) -> float:
    return float(1.0 / (1.0 + math.exp(-raw)))


def _fmt_threshold(t: float) -> str:
    return "infinity (the model never accepts on its own)" if math.isinf(t) else f"{t:.4f}"
