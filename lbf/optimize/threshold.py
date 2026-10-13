"""Threshold search for the basic and sandwiched learned Bloom filters.

Both searches choose a score threshold tau on *tuning* negatives (never test
data) to minimise filter memory for a target overall FPR F. A Bloom filter
holding n keys at FPR f costs n * ln(1/f) / ln^2 2 bits (`bloom_bits`), the same
sizing `BloomFilter.for_fpr` uses, so the plan matches what gets built.

Only key scores need to be tried as thresholds: between two consecutive key
scores the backup set is fixed while raising tau only removes false positives,
so the optimum sits on a key score (or above all of them, which leaves the model
unused). Every candidate is evaluated in one vectorised pass.

Basic LBF (Kraska et al. 2018): accept if score >= tau, else ask the backup
filter holding the keys below tau. With model FPR m(tau):
    FPR = m + (1 - m) * f_b   =>   f_b = (F - m) / (1 - m).

Sandwiched LBF (Mitzenmacher 2018): an initial filter over all keys in front.
With Fp = m(tau) and Fn = fraction of keys below tau, minimising
ln(1/f1) + Fn * ln(1/f2) subject to f1 * (Fp + (1 - Fp) f2) = F gives
    f2* = Fn * Fp / ((1 - Fp) * (1 - Fn)),   f1 = F / (Fp + (1 - Fp) f2*),
which is Eq. (2) of the paper; if f1 would exceed 1 the initial filter is
dropped and the plan is the basic LBF.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LN2_SQ = np.log(2.0) ** 2


def bloom_bits(n, fpr):
    """Optimal Bloom filter bits for n keys at FPR `fpr` (0 when no filter is needed)."""
    n = np.asarray(n, dtype=np.float64)
    fpr = np.asarray(fpr, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        bits = np.where(fpr >= 1, 0.0, n * np.log(1.0 / fpr) / LN2_SQ)
    return np.where(n == 0, 0.0, bits)


def _threshold_stats(key_scores: np.ndarray, neg_scores: np.ndarray):
    """Candidate thresholds with the keys below each and the negatives at or above each."""
    keys = np.sort(np.asarray(key_scores, dtype=np.float64))
    negs = np.sort(np.asarray(neg_scores, dtype=np.float64))
    tau = np.r_[np.unique(keys), np.inf]
    n_below = np.searchsorted(keys, tau, side="left")
    model_fpr = (len(negs) - np.searchsorted(negs, tau, side="left")) / len(negs)
    return tau, n_below.astype(np.float64), model_fpr


@dataclass(frozen=True)
class LBFPlan:
    threshold: float
    backup_fpr: float
    n_backup: int
    bits: float
    model_fpr: float
    key_recall: float
    expected_fpr: float


def optimize_lbf(key_scores: np.ndarray, neg_scores: np.ndarray, target_fpr: float) -> LBFPlan:
    if not 0 < target_fpr < 1:
        raise ValueError("target FPR must be in (0, 1)")
    tau, n_b, m = _threshold_stats(key_scores, neg_scores)
    with np.errstate(divide="ignore", invalid="ignore"):
        f_b = np.where(n_b > 0, (target_fpr - m) / (1 - m), 1.0)
    feasible = (m < target_fpr) | ((m <= target_fpr) & (n_b == 0))
    bits = np.where(feasible, bloom_bits(n_b, np.clip(f_b, 1e-300, 1.0)), np.inf)
    i = int(np.argmin(bits))
    if not np.isfinite(bits[i]):
        raise ValueError("no threshold reaches the target FPR")
    n = len(key_scores)
    f = float(min(f_b[i], 1.0)) if n_b[i] else 1.0
    return LBFPlan(float(tau[i]), f, int(n_b[i]), float(bits[i]), float(m[i]),
                   1.0 - n_b[i] / n, float(m[i] + (1 - m[i]) * f if n_b[i] else m[i]))


@dataclass(frozen=True)
class SandwichPlan:
    threshold: float
    initial_fpr: float
    backup_fpr: float
    n_backup: int
    bits: float
    model_fpr: float
    key_recall: float
    expected_fpr: float


def optimize_sandwich(key_scores: np.ndarray, neg_scores: np.ndarray, target_fpr: float) -> SandwichPlan:
    if not 0 < target_fpr < 1:
        raise ValueError("target FPR must be in (0, 1)")
    F = target_fpr
    n = len(key_scores)
    tau, n_b, fp = _threshold_stats(key_scores, neg_scores)
    fn = n_b / n
    with np.errstate(divide="ignore", invalid="ignore"):
        # No key below tau: the backup is empty and rejects, so FPR = f1 * Fp.
        f1_empty = np.where(fp > F, F / fp, 1.0)
        # Otherwise the interior optimum (Eq. 2); Fp = 0 needs no initial filter at all.
        f2 = np.where(fp == 0, F, fn * fp / ((1 - fp) * (1 - fn)))
        f2 = np.clip(np.nan_to_num(f2, nan=1.0, posinf=1.0), 1e-300, 1.0)
        f1 = F / (fp + (1 - fp) * f2)
        # f1 > 1 means the initial filter does not pay off: fall back to the basic LBF.
        drop_initial = f1 > 1
        f2 = np.where(drop_initial, (F - fp) / (1 - fp), f2)
        f1 = np.where(drop_initial, 1.0, f1)
        bits = np.where(n_b == 0, bloom_bits(n, f1_empty),
                        bloom_bits(n, f1) + bloom_bits(n_b, np.clip(f2, 1e-300, 1.0)))
        f1 = np.where(n_b == 0, f1_empty, f1)
        f2 = np.where(n_b == 0, 0.0, f2)
    i = int(np.argmin(bits))
    if not np.isfinite(bits[i]):
        raise ValueError("no threshold reaches the target FPR")
    expected = f1[i] * (fp[i] + (1 - fp[i]) * f2[i])
    return SandwichPlan(float(tau[i]), float(f1[i]), float(f2[i]), int(n_b[i]), float(bits[i]), float(fp[i]),
                        1.0 - n_b[i] / n, float(expected))
