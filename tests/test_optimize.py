"""Optimizer tests: threshold search, Mitzenmacher's sandwich optimum, the PLBF DP."""

import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from lbf.optimize.partition import max_kl_dp, optimize_partition, segment_counts
from lbf.optimize.threshold import bloom_bits, optimize_lbf, optimize_sandwich

REPO = Path(__file__).resolve().parents[1]


def scores(seed=0, n_keys=4000, n_negs=8000):
    rng = np.random.default_rng(seed)
    return rng.beta(4, 1, n_keys), rng.beta(1, 4, n_negs)


# ------------------------------------------------------------- basic LBF
def test_lbf_plan_hits_the_target_on_tuning_data():
    ks, ns = scores()
    plan = optimize_lbf(ks, ns, 0.01)
    assert plan.expected_fpr == pytest.approx(0.01, rel=1e-9)
    m = (ns >= plan.threshold).mean()
    n_b = int((ks < plan.threshold).sum())
    assert plan.model_fpr == pytest.approx(m) and plan.n_backup == n_b


def test_lbf_plan_is_the_exhaustive_optimum():
    ks, ns = scores(n_keys=300, n_negs=600)
    plan = optimize_lbf(ks, ns, 0.02)
    best = math.inf
    for tau in np.r_[np.unique(ks), np.inf]:
        m = (ns >= tau).mean()
        n_b = (ks < tau).sum()
        if m < 0.02 or (m <= 0.02 and n_b == 0):
            best = min(best, float(bloom_bits(n_b, (0.02 - m) / (1 - m)) if n_b else 0.0))
    assert plan.bits == pytest.approx(best)


def test_useless_model_plan_is_a_plain_bloom_filter():
    rng = np.random.default_rng(1)
    plan = optimize_lbf(rng.random(4000), rng.random(8000), 0.01)
    assert plan.bits >= 0.97 * float(bloom_bits(4000, 0.01))


# ------------------------------------------------------------- sandwiched
def test_sandwich_matches_mitzenmacher_eq2_when_interior():
    ks, ns = scores()
    plan = optimize_sandwich(ks, ns, 0.001)
    fp, fn = plan.model_fpr, 1 - plan.key_recall
    if plan.initial_fpr < 1:
        assert plan.backup_fpr == pytest.approx(fn * fp / ((1 - fp) * (1 - fn)), rel=1e-9)
    assert plan.expected_fpr == pytest.approx(0.001, rel=1e-6)


def test_sandwich_generalises_the_basic_lbf():
    for seed, target in itertools.product(range(3), (0.001, 0.01, 0.05)):
        ks, ns = scores(seed)
        assert optimize_sandwich(ks, ns, target).bits <= optimize_lbf(ks, ns, target).bits + 1e-6


# ------------------------------------------------------------- PLBF DP
def reference_dp(g, h, k):
    """Literal triple loop of the reference calc_DPKL (pure Python)."""
    n_seg = len(g)
    acc_g, acc_h = [0.0], [0.0]
    for a, b in zip(g, h):
        acc_g.append(acc_g[-1] + a)
        acc_h.append(acc_h[-1] + b)
    dp = [[-math.inf] * (k + 1) for _ in range(n_seg + 1)]
    pre = [[-1] * (k + 1) for _ in range(n_seg + 1)]
    dp[0][0] = 0.0
    for n in range(1, n_seg + 1):
        for q in range(1, k + 1):
            for i in range(1, n + 1):
                pos, neg = acc_g[n] - acc_g[i - 1], acc_h[n] - acc_h[i - 1]
                if neg == 0:
                    continue
                cand = dp[i - 1][q - 1] + (0 if pos == 0 else pos * math.log(pos / neg))
                if dp[n][q] < cand:
                    dp[n][q], pre[n][q] = cand, i - 1
    return np.array(dp), np.array(pre)


@pytest.mark.parametrize("seed", range(5))
def test_vectorised_dp_matches_the_reference_loop(seed):
    rng = np.random.default_rng(seed)
    counts_g, counts_h = rng.integers(0, 20, 14), rng.integers(0, 20, 14)
    counts_h[rng.integers(0, 14, 3)] = 0  # regions without negatives must be skipped
    g, h = counts_g / counts_g.sum(), counts_h / counts_h.sum()
    dp, pre = max_kl_dp(g, h, 4)
    ref_dp, ref_pre = reference_dp(g, h, 4)
    finite = np.isfinite(ref_dp)
    assert np.array_equal(np.isfinite(dp), finite)
    assert np.allclose(dp[finite], ref_dp[finite], rtol=1e-12, atol=1e-15)
    assert np.array_equal(pre, ref_pre)


def test_segment_counts_follow_bisect_left():
    counts = segment_counts(np.array([0.0, 0.1, 0.10000001, 0.5, 1.0]), 10)
    assert counts.tolist() == [2, 1, 0, 0, 1, 0, 0, 0, 0, 1]


def test_partition_objectives():
    ks, ns = scores()
    plan = optimize_partition(ks, ns, 200, 5, target_fpr=0.01)
    assert plan.expected_fpr == pytest.approx(0.01, rel=1e-6)
    assert plan.boundaries[0] == 0 and plan.boundaries[-1] == 1 and len(plan.region_fpr) == 5
    budget = optimize_partition(ks, ns, 200, 5, memory_bits=plan.bits)
    assert budget.expected_fpr == pytest.approx(0.01, rel=1e-3)
    with pytest.raises(ValueError):
        optimize_partition(ks, ns, 200, 5)


UPSTREAM = REPO / "third_party" / "FastPLBF" / "src"
SCORES = REPO / "experiments" / "phase0_fastplbf" / "url_scores.csv"


@pytest.mark.skipif(not (UPSTREAM.exists() and SCORES.exists()), reason="needs third_party/FastPLBF and Phase 0 scores")
@pytest.mark.parametrize("objective", ["fpr", "memory"])
def test_matches_the_authors_fast_plbf_exactly(objective):
    import pandas as pd

    sys.path.insert(0, str(UPSTREAM))
    from PLBFs.FastPLBF import FastPLBF
    from PLBFs.FastPLBF_M import FastPLBF_M

    d = pd.read_csv(SCORES, keep_default_na=False, na_filter=False)
    ks = d.loc[d.split == "key", "score"].astype(float).to_numpy()
    ns = d.loc[d.split == "train", "score"].astype(float).to_numpy()
    cls, target = (FastPLBF, 0.01) if objective == "fpr" else (FastPLBF_M, 500_000.0)

    class NoInsert(cls):
        def insert_keys(self, *args):
            pass

    ref = NoInsert(["x"] * len(ks), ks.tolist(), ns.tolist(), float(target), 200, 5)
    kw = {"target_fpr": target} if objective == "fpr" else {"memory_bits": target}
    ours = optimize_partition(ks, ns, 200, 5, smoothing=1, **kw)
    assert np.array_equal(np.array(ref.t), ours.boundaries)
    assert np.array_equal(np.array(ref.f[1:]), ours.region_fpr)
