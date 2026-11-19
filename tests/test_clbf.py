"""Tests for the cascaded learned Bloom filter and its optimizer."""

import math
from functools import lru_cache

import numpy as np
import pytest

pytest.importorskip("lightgbm")

from lbf.filters import BloomFilter, CascadedLBF  # noqa: E402
from lbf.filters.learned import Scores, blob_digest, freeze_model  # noqa: E402
from lbf.models import GBDTModel  # noqa: E402
from lbf.optimize.cascade import final_regions, optimize_cascade, water_fill  # noqa: E402
from tests.helpers import random_strings  # noqa: E402


@lru_cache(maxsize=None)
def dataset(hard: bool):
    """URL-like keys vs plainer negatives; `hard` makes half the keys look like negatives."""
    keys = ["http://" + s + ".com/" + s[:4] for s in random_strings(3000, 1)]
    if hard:
        keys = keys[:1500] + [s.replace(".", "") for s in random_strings(1500, 9)]
    negs = [s.replace(".", "") for s in random_strings(9000, 2)]
    model = GBDTModel(n_estimators=20, num_leaves=15).fit(keys, negs[:3000])
    return keys, negs[3000:6000], negs[6000:], model


def build(hard=True, **config):
    keys, tune, test, model = dataset(hard)
    f = CascadedLBF().build(keys, tune, {"model": model, "fpr": 0.01, "seed": 1, **config})
    return f, keys, test, model


@pytest.mark.parametrize("hard", [False, True])
@pytest.mark.parametrize("fmt", ["compact", "native"])
@pytest.mark.parametrize("lam", [1.0, 0.7, 0.3])
def test_zero_false_negatives_and_fpr_near_target(hard, fmt, lam):
    f, keys, test, _ = build(hard, model_format=fmt, lam=lam, tree_time=1e-6, bf_time=1e-6)
    assert f.contains_batch(keys).all()
    assert all(f.contains(k) for k in keys[:200])
    assert f.plan.expected_fpr <= 0.01 * (1 + 1e-6)
    observed = f.contains_batch(test).mean()
    assert observed < 0.02 + 4 * math.sqrt(0.01 / len(test))


def test_separable_data_does_not_accept_everything():
    """Regression: pseudo-counts must not drive every region to FPR 1 (reference water-fill issue)."""
    f, keys, test, _ = build(hard=False, model_format="compact")
    assert f.contains_batch(test).mean() < 0.02
    assert f.size_bytes() < BloomFilter().build(keys, config={"fpr": 0.01}).size_bytes()


def test_only_the_first_d_trees_are_stored():
    f, *_ , model = build(model_format="compact")
    if f.depth:
        assert f.model.num_trees == f.depth
        assert f.model_bytes == len(model.truncate(f.depth).to_bytes("compact"))


def test_round_trip_and_size():
    f, keys, test, _ = build(model_format="compact")
    blob = f.to_bytes()
    assert f.size_bytes() == len(blob)
    g = CascadedLBF.from_bytes(blob)
    assert g.to_bytes() == blob
    assert np.array_equal(g.contains_batch(keys + test), f.contains_batch(keys + test))


def test_precomputed_staged_scores_are_checked():
    keys, tune, _, model = dataset(True)
    frozen, blob = freeze_model(model, "compact")
    staged = Scores(blob_digest(blob), frozen.staged_raw_scores(keys), frozen.staged_raw_scores(tune))
    a = CascadedLBF().build(keys, tune, {"model": model, "fpr": 0.01, "model_format": "compact",
                                         "staged_scores": staged})
    b = CascadedLBF().build(keys, tune, {"model": model, "fpr": 0.01, "model_format": "compact"})
    assert a.to_bytes() == b.to_bytes()
    with pytest.raises(ValueError, match="different model"):
        CascadedLBF().build(keys, tune, {"model": model, "fpr": 0.01, "model_format": "native",
                                         "staged_scores": staged})


def test_falls_back_to_a_bloom_filter_when_the_model_is_too_big():
    f, keys, test, _ = build(hard=True, model_format="native")  # one native tree costs more than it saves
    if f.plan.kind == "bloom":
        assert f.depth == 0 and f.model is None and f.model_bytes == 0
        assert f.contains_batch(keys).all()
        assert CascadedLBF.from_bytes(f.to_bytes()).contains_batch(keys).all()


def test_needs_a_boosted_model():
    from lbf.models import HashStubModel

    keys = random_strings(100, 0)
    with pytest.raises(ValueError, match="staged"):
        CascadedLBF().build(keys, random_strings(100, 5), {"model": HashStubModel(), "fpr": 0.01})


# ------------------------------------------------------------- optimizer parts
def test_water_fill_hits_the_target_with_shares_above_one():
    g = np.array([1.0001, 2.5e-7, 2.5e-7])  # pseudo-counts push the sum above 1
    h = np.array([2.5e-7, 1.0, 2.5e-7])
    b, f = water_fill(np.zeros(0), np.zeros(0), g, h, 0.01)
    assert f[0] == 1.0 and f[1] < 1
    assert (h * f).sum() == pytest.approx(0.01, rel=1e-6)


def test_final_regions_split_keys_from_negatives():
    pos = np.r_[np.full(50, 1e-6), np.full(50, 0.02)]
    neg = np.r_[np.full(50, 0.02), np.full(50, 1e-6)]
    g, h, th = final_regions(pos / pos.sum(), neg / neg.sum(), np.arange(1, 100) / 100, 4)
    assert len(th) == 3 and np.all(np.diff(th) >= 0)
    assert g.sum() == pytest.approx(1) and h.sum() == pytest.approx(1)
    assert np.max(g / h) > 100  # some region is almost only keys


def test_memory_only_plan_never_exceeds_a_bloom_filter():
    keys, tune, _, model = dataset(True)
    frozen, _ = freeze_model(model, "compact")
    bits = 8.0 * np.diff(np.r_[0, frozen.prefix_sizes("compact")])
    plan = optimize_cascade(frozen.staged_raw_scores(keys), frozen.staged_raw_scores(tune), 0.01, bits)
    assert plan.objective <= 1.0 + 1e-9  # 1.0 = a plain Bloom filter's memory


def test_each_key_is_stored_on_one_terminal_path():
    """Coarse features make many keys tie with tuning negatives; ties must not be duplicated."""
    f, keys, _, _ = build(hard=True, model_format="compact")
    if f.depth > 1:
        terminal = sum(bf.n for bf in (*f.branches, *f.finals))
        assert terminal <= 1.01 * len(keys)


def test_a_branch_threshold_on_the_top_tied_score_does_not_duplicate_keys():
    """Regression (words data): the alpha = 0.1 branch threshold equalled the largest stage-1 score,
    shared by half the keys; with no gap above it, those keys were stored on both paths."""
    from lbf.optimize.cascade import CascadePlan

    keys, tune, _, model = dataset(True)
    full, _ = freeze_model(model, "compact")
    ks, ns = full.staged_raw_scores(keys, 2), full.staged_raw_scores(tune, 2)
    top = max(ks[:, 0].max(), ns[:, 0].max())
    ks[: len(keys) // 2, 0] = top  # half the keys tie at the top score
    plan = CascadePlan(depth=2, trunk_fpr=np.array([0.5, 1.0]), branch_fpr=np.array([0.01]),
                       final_fpr=np.array([0.01, 0.01]), branch_thresholds=np.array([top]),
                       final_thresholds=np.array([np.median(ks[:, 1])]), objective=0.0, bits=0.0,
                       expected_fpr=0.01, alpha=0.1, kind="cascade")
    f = CascadedLBF()
    f.model_format, f.plan = "compact", plan
    f._assemble(keys, ks, ns, full, seed=0)
    assert f.branches[0].n == 0  # nothing scores above the top score
    assert sum(bf.n for bf in f.finals) == len(keys)


# ------------------------------------------------- idea 1, round 2: fixed costs and ablations
@pytest.mark.parametrize("fmt", ["compact", "q8"])
@pytest.mark.parametrize("fpr", [0.002, 0.02])
def test_planned_memory_matches_the_built_filter(fmt, fpr):
    """The optimizer charges every stored filter's framing, so plan and filter agree to a few bytes
    (constant CLBF header, model name, and up to 1 byte of bit-array rounding per filter)."""
    f, keys, _, _ = build(hard=True, model_format=fmt, fpr=fpr)
    n_filters = len(f.trunks) + len(f.branches) + len(f.finals)
    gap = f.size_bytes() - f.plan.bits / 8
    assert 0 <= gap <= 64 + n_filters, (gap, f.plan.depth)


def test_reference_objective_ignores_fixed_costs():
    f_ref, _, _, _ = build(hard=True, model_format="q8", fixed_costs=False)
    f_new, _, _, _ = build(hard=True, model_format="q8")
    assert f_new.plan.bits > f_ref.plan.bits - 1e-9 or f_new.plan.depth != f_ref.plan.depth
    assert f_new.size_bytes() <= f_ref.size_bytes() * 1.01  # charging overhead never builds a worse filter


def test_ablation_switches():
    no_branch, keys, test, _ = build(hard=True, model_format="compact", branches=False)
    assert all(bf.n == 0 for bf in no_branch.branches)
    no_trunk, _, _, _ = build(hard=True, model_format="compact", trunks=False)
    assert np.all(no_trunk.plan.trunk_fpr >= 1)
    forced, _, _, _ = build(hard=True, model_format="compact", fixed_depth=12, allow_bloom=False)
    assert forced.depth == 12
    one_region, _, _, _ = build(hard=True, model_format="compact", regions=1)
    assert len(one_region.finals) <= 1
    for f in (no_branch, no_trunk, forced, one_region):
        assert f.contains_batch(keys).all() and f.contains_batch(test).mean() < 0.02
        assert CascadedLBF.from_bytes(f.to_bytes()).contains_batch(keys).all()


def test_trivial_filters_cost_one_byte():
    from lbf.filters.clbf import _pack_filter

    assert len(_pack_filter(BloomFilter.always_true(3))) == 1
    bf = BloomFilter().build(["a", "b"], config={"fpr": 0.01})
    assert len(_pack_filter(bf)) == 6 + len(bytes(bf._bits))
