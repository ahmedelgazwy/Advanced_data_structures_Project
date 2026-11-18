"""Property tests for the learned filter variants (basic LBF, sandwiched, PLBF, Ada-BF)."""

import json
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from lbf.filters import AdaptiveLBF, BloomFilter, LearnedBloomFilter, PartitionedLBF, SandwichedLBF, get_filter
from lbf.filters.learned import compute_scores, freeze_model, register_model
from lbf.models import HashStubModel
from lbf.models.base import Model
from lbf.utils.hashing import uniform_hash
from lbf.utils.serialization import check_header, pack_header
from tests.helpers import random_strings

VARIANTS = [LearnedBloomFilter, SandwichedLBF, PartitionedLBF, AdaptiveLBF]
PLBF_CONFIG = {"segments": 100, "regions": 5}


@register_model
class TableModel(Model):
    """Scores from a lookup table (hash-uniform for unknown strings).

    "compact" rounds scores to 2 decimals, like a lossy model format; `jitter`
    lowers single-query scores slightly, like batch-vs-single float drift.
    """

    name = "table_stub"
    MAGIC = b"LBFT"
    VERSION = 1

    def __init__(self, table=None, decimals=None, jitter=0.0):
        self.table = dict(table or {})
        self.decimals = decimals
        self.jitter = jitter

    def fit(self, keys, negatives):
        return self

    def score_batch(self, xs):
        xs = list(xs)
        base = uniform_hash(xs, 7) if xs else np.zeros(0)
        s = np.array([self.table.get(x, b) for x, b in zip(xs, base)], dtype=np.float64)
        return np.round(s, self.decimals) if self.decimals is not None else s

    def score(self, x):
        return float(max(0.0, self.score_batch([x])[0] - self.jitter))

    def to_bytes(self, fmt=None):
        decimals = 2 if fmt == "compact" else self.decimals
        state = {"table": self.table, "decimals": decimals, "jitter": self.jitter}
        return pack_header(self.MAGIC, self.VERSION) + json.dumps(state).encode()

    @classmethod
    def from_bytes(cls, blob):
        state = json.loads(blob[check_header(blob, cls.MAGIC, cls.VERSION):])
        return cls(state["table"], state["decimals"], state["jitter"])


def informative(n_keys=3000, n_tune=6000, n_test=30000, seed=0, **model_kw):
    """Keys score high (Beta(4,1)), negatives low (Beta(1,4))."""
    rng = np.random.default_rng(seed)
    keys = random_strings(n_keys, seed, "k:")
    tune = random_strings(n_tune, seed + 1, "t:")
    test = random_strings(n_test, seed + 2, "q:")
    table = {**dict(zip(keys, rng.beta(4, 1, n_keys))), **dict(zip(tune, rng.beta(1, 4, n_tune))),
             **dict(zip(test, rng.beta(1, 4, n_test)))}
    return keys, tune, test, TableModel(table, **model_kw)


def build(cls, keys, tune, model, fpr, **extra):
    config = {"model": model, "fpr": fpr, "seed": 3, **(PLBF_CONFIG if cls is PartitionedLBF else {}), **extra}
    return cls().build(keys, tune, config)


# ------------------------------------------------------- no false negatives
@pytest.mark.parametrize("cls", VARIANTS)
@pytest.mark.parametrize("fpr", [0.001, 0.01, 0.1])
def test_zero_false_negatives_batch_and_single(cls, fpr):
    keys, tune, _, model = informative(jitter=5e-7)
    f = build(cls, keys, tune, model, fpr)
    assert f.contains_batch(keys).all()
    assert all(f.contains(k) for k in keys)  # single path sees slightly lower scores (jitter)


@pytest.mark.parametrize("cls", VARIANTS)
def test_lossy_compact_format_still_has_no_false_negatives(cls):
    """Building must score with the restored compact model, not the original."""
    keys, tune, _, model = informative()
    f = build(cls, keys, tune, model, 0.01, model_format="compact")
    assert np.array_equal(f.model.score_batch(keys[:200]), np.round(model.score_batch(keys[:200]), 2))
    assert f.contains_batch(keys).all()
    restored = type(f).from_bytes(f.to_bytes())
    assert restored.contains_batch(keys).all()


@given(
    n=st.integers(1, 60),
    fpr=st.floats(0.001, 0.5),
    seed=st.integers(0, 10_000),
    variant=st.sampled_from(VARIANTS),
)
@settings(max_examples=60, deadline=None)
def test_zero_false_negatives_random_scores(n, fpr, seed, variant):
    rng = np.random.default_rng(seed)
    keys = random_strings(n, seed, "k:")
    tune = random_strings(50, seed, "t:")
    model = TableModel({**dict(zip(keys, rng.random(n))), **dict(zip(tune, rng.random(50)))})
    f = build(variant, keys, tune, model, fpr, **({"segments": 20, "regions": 3} if variant is PartitionedLBF else {}))
    assert f.contains_batch(keys).all()
    assert all(f.contains(k) for k in keys)


# ------------------------------------------------------- serialization
@pytest.mark.parametrize("cls", VARIANTS)
def test_serialization_round_trip(cls):
    keys, tune, test, model = informative(n_test=5000)
    f = build(cls, keys, tune, model, 0.01)
    blob = f.to_bytes()
    assert f.size_bytes() == len(blob)
    assert f.size_bytes() > f.model_bytes > 0
    g = cls.from_bytes(blob)
    assert g.to_bytes() == blob
    assert np.array_equal(g.contains_batch(keys + test), f.contains_batch(keys + test))


def test_registry_has_every_variant():
    for name, cls in [("lbf", LearnedBloomFilter), ("sandwiched", SandwichedLBF), ("plbf", PartitionedLBF),
                      ("adabf", AdaptiveLBF)]:
        assert get_filter(name) is cls


# ------------------------------------------------------- accuracy and memory
@pytest.mark.parametrize("cls", VARIANTS)
@pytest.mark.parametrize("fpr", [0.01, 0.05])
def test_fpr_on_fresh_negatives_is_near_target(cls, fpr):
    keys, tune, test, model = informative()
    f = build(cls, keys, tune, model, fpr)
    observed = f.contains_batch(test).mean()
    assert observed < 1.6 * fpr + 4 * math.sqrt(fpr / len(test))


@pytest.mark.parametrize("cls", VARIANTS)
def test_informative_model_saves_filter_memory(cls):
    """With a useful model, the filters alone need less than a classic Bloom filter."""
    keys, tune, _, model = informative()
    f = build(cls, keys, tune, model, 0.01)
    classic = BloomFilter().build(keys, config={"fpr": 0.01}).size_bytes()
    assert f.size_bytes() - f.model_bytes < 0.8 * classic


@pytest.mark.parametrize("cls", VARIANTS)
def test_no_signal_model_cannot_beat_a_bloom_filter(cls):
    keys = random_strings(3000, 5, "k:")
    tune = random_strings(6000, 6, "t:")
    f = build(cls, keys, tune, HashStubModel(seed=1), 0.01)
    classic = BloomFilter().build(keys, config={"fpr": 0.01}).size_bytes()
    assert f.size_bytes() >= 0.97 * classic


def test_sandwich_never_needs_more_memory_than_basic_lbf():
    keys, tune, _, model = informative()
    lbf = build(LearnedBloomFilter, keys, tune, model, 0.005)
    sw = build(SandwichedLBF, keys, tune, model, 0.005)
    assert sw.plan.bits <= lbf.plan.bits + 1e-6


def test_plbf_memory_budget_objective():
    keys, tune, test, model = informative()
    f = build(PartitionedLBF, keys, tune, model, None, backup_bits=20_000)
    assert abs(f.plan.bits - 20_000) < 1
    assert f.contains_batch(keys).all()
    backup = sum(bf.size_bytes() for bf in f.filters)
    assert backup < 20_000 / 8 + 64 * f.regions  # bits by formula + per-filter headers


# ------------------------------------------------------- precomputed scores
def test_precomputed_scores_must_match_the_model_bytes():
    keys, tune, _, model = informative(n_test=10)
    frozen, blob = freeze_model(model, "compact")
    scores = compute_scores(frozen, blob, keys, tune)
    a = build(LearnedBloomFilter, keys, tune, model, 0.01, model_format="compact", scores=scores)
    b = build(LearnedBloomFilter, keys, tune, model, 0.01, model_format="compact")
    assert a.to_bytes() == b.to_bytes()
    with pytest.raises(ValueError, match="different model"):
        build(LearnedBloomFilter, keys, tune, model, 0.01, model_format="native", scores=scores)


def test_learned_filters_need_a_model_and_tuning_negatives():
    keys, tune, _, model = informative(n_test=10)
    with pytest.raises(ValueError, match="model"):
        LearnedBloomFilter().build(keys, tune, {"fpr": 0.01})
    with pytest.raises(ValueError, match="negatives"):
        LearnedBloomFilter().build(keys, [], {"fpr": 0.01, "model": model})


# ------------------------------------------------------- tied scores
def test_separate_thresholds_keeps_every_partition():
    from lbf.filters.learned import separate_thresholds

    rng = np.random.default_rng(0)
    scores = np.round(rng.random(2000), 2)  # heavy ties, like coarse features
    u = np.unique(scores)
    # every score, including the extremes (no gap on one side), and points outside the range
    for t in np.r_[u, 0.333, u[0] - 1e-9, u[-1] + 1e-9, -5.0, 5.0]:
        left = separate_thresholds([t], scores, "left")[0]
        assert np.array_equal(scores <= t, scores <= left)
        right = separate_thresholds([t], scores, "right")[0]
        assert np.array_equal(scores >= t, scores >= right)
        for moved in (left, right):  # no score is left within the duplication margin
            assert np.abs(scores - moved).min() > 1e-6


def test_tied_scores_are_not_duplicated_into_the_backup():
    keys = random_strings(4000, 11, "k:")
    tune = random_strings(4000, 12, "t:")
    rng = np.random.default_rng(3)
    table = dict(zip(keys, np.r_[np.full(2000, 0.9), rng.random(2000)]))  # half the keys share one score
    table.update(zip(tune, np.r_[np.full(100, 0.9), rng.random(3900) * 0.5]))
    f = build(LearnedBloomFilter, keys, tune, TableModel(table), 0.05)
    assert f.backup.n == f.plan.n_backup
    assert f.contains_batch(keys).all()
