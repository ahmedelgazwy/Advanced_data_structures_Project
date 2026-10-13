"""Partition optimizer for the partitioned learned Bloom filter (PLBF).

NumPy port of the fast-PLBF construction (Sato & Matsui, NeurIPS 2023; same
structure as Vaidya et al., ICLR 2021), following the authors' reference code
(third_party/FastPLBF) step by step:

1. Cut [0, 1] into N equal-width segments; g_i / h_i are the fractions of key /
   tuning-negative scores in segment i.
2. One dynamic program, O(N^2 k), finds for every prefix of segments and every
   region count q the split into q regions maximising sum Pos * ln(Pos / Neg)
   (the KL divergence of keys from negatives). Regions without negatives are
   not allowed.
3. For every candidate start j of the last region (segments j..N), the first
   k - 1 regions are read off the DP table, region FPRs f_i are chosen in
   closed form, and the candidate with the best objective wins:
   * objective "fpr":    minimise backup bits subject to expected FPR = F
   * objective "memory": minimise expected FPR subject to backup bits = M

`smoothing` adds pseudo-counts per segment before normalising. 0 is the
paper-era rule, and the default because our Phase 0 ablation showed that the
post-paper +1 rule distorts sparse segments at large N. 1 reproduces the
current upstream code exactly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

LOG2E = math.log2(math.e)


def segment_counts(scores: np.ndarray, n_segments: int) -> np.ndarray:
    """Counts per segment 1..N, using the reference code's bisect_left convention."""
    thresholds = np.arange(n_segments + 1) / n_segments
    idx = np.searchsorted(thresholds, np.asarray(scores, dtype=np.float64), side="left")
    idx[idx == 0] = 1  # a score of exactly 0 belongs to segment 1
    return np.bincount(idx, minlength=n_segments + 1)[1:]


def segment_distribution(counts: np.ndarray, smoothing: float = 0.0) -> np.ndarray:
    counts = np.asarray(counts, dtype=np.float64) + smoothing
    return counts / counts.sum()


def max_kl_dp(g: np.ndarray, h: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """DP[n, q] = best KL for segments 1..n in q regions; PRE[n, q] = end of region q-1 (-1: none)."""
    n_seg = len(g)
    acc_g = np.r_[0.0, np.cumsum(g)]
    acc_h = np.r_[0.0, np.cumsum(h)]
    dp = np.full((n_seg + 1, k + 1), -np.inf)
    pre = np.full((n_seg + 1, k + 1), -1, dtype=np.int64)
    dp[0, 0] = 0.0
    for n in range(1, n_seg + 1):
        pos = acc_g[n] - acc_g[:n]  # region (i..n] for i = 0..n-1, i.e. segments i+1..n
        neg = acc_h[n] - acc_h[:n]
        with np.errstate(divide="ignore", invalid="ignore"):
            weight = np.where(neg == 0, -np.inf, np.where(pos == 0, 0.0, pos * np.log(pos / neg)))
        for q in range(1, k + 1):
            cand = dp[:n, q - 1] + weight
            best = int(np.argmax(cand))  # first maximum, like the reference's strict "<" update
            if cand[best] > -np.inf:
                dp[n, q] = cand[best]
                pre[n, q] = best
    return dp, pre


def _boundaries(pre: np.ndarray, j: int, k: int) -> np.ndarray | None:
    """Segment-index boundaries b_0 = 0 < ... < b_{k-1} = j-1 < b_k = N, or None."""
    n_seg = pre.shape[0] - 1
    b = [n_seg, j - 1]
    now = j - 1
    for q in range(k - 1, 0, -1):
        now = int(pre[now, q])
        if now < 0:
            return None
        b.append(now)
    b = np.array(b[::-1], dtype=np.int64)
    return b if b[0] == 0 else None


def optimal_fpr(pos: np.ndarray, neg: np.ndarray, target_fpr: float) -> np.ndarray | None:
    """Region FPRs minimising backup bits at expected FPR = F (reference OptimalFPR)."""
    k = len(pos)
    valid = neg > 0
    while True:
        valid_pos, valid_neg = pos[valid].sum(), neg[valid].sum()
        invalid_neg = neg[~valid].sum()
        if valid_pos == 0:
            return np.where(valid, 0.0, 1.0)
        normed = (target_fpr - invalid_neg) / (1 - invalid_neg)
        if normed <= 0:
            return None  # regions answering "yes" already exceed the target
        f = np.ones(k)
        f[valid] = normed * (pos[valid] / valid_pos) / (neg[valid] / valid_neg)
        over = valid & (f > 1)
        if not over.any():
            return f
        valid &= ~over


def optimal_fpr_memory(pos: np.ndarray, neg: np.ndarray, memory_bits: float, n_keys: int) -> np.ndarray:
    """Region FPRs minimising expected FPR at backup bits = M (reference OptimalFPR_M)."""
    k = len(pos)
    valid = neg > 0
    f = np.ones(k)
    while True:
        g_sum = pos[~valid].sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            k_sum = np.where(valid & (pos > 0), pos * np.log2(pos / neg), 0.0).sum()
        beta = (memory_bits + LOG2E * n_keys * k_sum) / (LOG2E * n_keys * (1 - g_sum))
        with np.errstate(divide="ignore", invalid="ignore"):
            f = np.where(valid, 2.0 ** -beta * pos / neg, 1.0)
        over = f > 1
        if not over.any():
            return f
        valid &= ~over


def backup_bits(pos: np.ndarray, f: np.ndarray, n_keys: int) -> float:
    """Reference SpaceUsed: sum over regions with keys of n_i * log2(1/f_i) / ln 2.

    Written in the reference's exact operation order (log(f) / log(0.5) * n / ln 2)
    so that near-ties between candidate partitions resolve the same way.
    """
    total = 0.0
    for p, fi in zip(pos, f):
        keys = p * n_keys
        if keys == 0:
            continue
        total += (math.log(fi) / math.log(0.5)) * keys / math.log(2)
    return total


@dataclass(frozen=True)
class PartitionPlan:
    boundaries: np.ndarray  # score thresholds t_0 = 0 < ... < t_k = 1
    region_fpr: np.ndarray  # f_1..f_k
    bits: float  # backup bits by the formula
    expected_fpr: float  # on the tuning negatives
    segments: int
    regions: int


def optimize_partition(
    key_scores: np.ndarray,
    neg_scores: np.ndarray,
    n_segments: int = 1000,
    n_regions: int = 5,
    target_fpr: float | None = None,
    memory_bits: float | None = None,
    smoothing: float = 0.0,
) -> PartitionPlan:
    """Fast-PLBF thresholds and region FPRs for one of the two objectives."""
    if (target_fpr is None) == (memory_bits is None):
        raise ValueError("give exactly one of target_fpr or memory_bits")
    if not 1 <= n_regions <= n_segments:
        raise ValueError("need 1 <= n_regions <= n_segments")
    n_keys = len(key_scores)
    g = segment_distribution(segment_counts(key_scores, n_segments), smoothing)
    h = segment_distribution(segment_counts(neg_scores, n_segments), smoothing)
    _, pre = max_kl_dp(g, h, n_regions)
    acc_g, acc_h = np.r_[0.0, np.cumsum(g)], np.r_[0.0, np.cumsum(h)]
    grid = np.arange(n_segments + 1) / n_segments

    best = None
    for j in range(n_regions, n_segments + 1):
        b = _boundaries(pre, j, n_regions)
        if b is None:
            continue
        pos, neg = np.diff(acc_g[b]), np.diff(acc_h[b])
        if target_fpr is not None:
            f = optimal_fpr(pos, neg, target_fpr)
            if f is None:
                continue
            value = backup_bits(pos, f, n_keys)
        else:
            f = optimal_fpr_memory(pos, neg, memory_bits, n_keys)
            value = float((neg * f).sum())
        if best is None or value < best[0]:
            best = (value, b, f, pos, neg)
    if best is None:
        raise ValueError("no feasible partition for this target")
    _, b, f, pos, neg = best
    return PartitionPlan(grid[b], f, backup_bits(pos, f, n_keys), float((neg * f).sum()), n_segments, n_regions)
