"""Idea 1: quantized GBDT encodings and the compression-aware cascade."""

from functools import lru_cache

import numpy as np
import pytest

pytest.importorskip("lightgbm")

from lbf.filters import CascadedLBF  # noqa: E402
from lbf.models import GBDTModel  # noqa: E402
from lbf.models.gbdt_quantized import round_down_f32  # noqa: E402
from tests.helpers import random_strings  # noqa: E402


@lru_cache(maxsize=None)
def data():
    keys = ["http://" + s + ".com/" + s[:4] for s in random_strings(1500, 1)]
    keys += [s.replace(".", "") for s in random_strings(1500, 9)]
    negs = [s.replace(".", "") for s in random_strings(9000, 2)]
    model = GBDTModel(n_estimators=24, num_leaves=15).fit(keys, negs[:3000])
    return keys, negs[3000:6000], negs[6000:], model


def test_rounding_thresholds_down_is_lossless_for_float32_inputs():
    rng = np.random.default_rng(0)
    t = rng.normal(size=2000) * 10.0 ** rng.integers(-3, 4, size=2000)
    t32 = round_down_f32(t).astype(np.float64)
    assert np.all(t32 <= t)
    v = np.r_[rng.normal(size=20000).astype(np.float32) * 100, t.astype(np.float32)].astype(np.float64)
    for ti, t3 in zip(t[:300], t32[:300]):
        assert np.array_equal(v <= ti, v <= t3)


@pytest.mark.parametrize("fmt, tolerance", [("q32", 1e-6), ("q16", 1e-3), ("q8", 0.05)])
def test_formats_are_smaller_and_close_and_stable(fmt, tolerance):
    keys, _, test, model = data()
    q = keys[:300] + test[:300]
    blob = model.to_bytes(fmt)
    restored = GBDTModel.from_bytes(blob)
    assert len(blob) < 0.6 * len(model.to_bytes("compact"))
    assert np.abs(restored.score_batch(q) - model.score_batch(q)).max() < tolerance
    assert restored.to_bytes(fmt) == blob  # re-encoding a decoded model is idempotent
    assert np.array_equal(restored.staged_raw_scores(q)[:, :5], restored.truncate(5).staged_raw_scores(q))
    assert model.prefix_sizes(fmt)[-1] == len(blob)


def test_q32_keeps_every_split_decision():
    """Thresholds are lossless, so q32 trees route every input to the same leaf."""
    keys, _, test, model = data()
    q = keys + test
    compact = GBDTModel.from_bytes(model.to_bytes("compact"))
    q32 = GBDTModel.from_bytes(model.to_bytes("q32"))
    assert np.abs(compact.staged_raw_scores(q) - q32.staged_raw_scores(q)).max() < 1e-5


def test_mixed_formats_round_trip():
    keys, _, test, model = data()
    fmts = ["q32", "q8", "q16", "q8", "q32"]
    mixed = model.with_tree_formats(fmts)
    blob = mixed.to_bytes("mixed")
    restored = GBDTModel.from_bytes(blob)
    q = keys[:200] + test[:200]
    assert restored._tree_formats == fmts and restored.to_bytes("mixed") == blob
    assert np.array_equal(restored.staged_raw_scores(q), mixed.staged_raw_scores(q))
    assert mixed.prefix_sizes("mixed")[-1] == len(blob)


def test_compression_aware_cascade():
    keys, tune, test, model = data()
    f = CascadedLBF().build(keys, tune, {"model": model, "fpr": 0.01, "model_format": "auto", "max_depth": 24})
    assert f.contains_batch(keys).all() and all(f.contains(k) for k in keys[:100])
    assert f.plan.expected_fpr <= 0.01 * (1 + 1e-6)
    assert f.contains_batch(test).mean() < 0.02
    best_uniform = min(v for k, v in f.format_report.items() if k.startswith("uniform"))
    assert f.plan.objective <= best_uniform + 1e-12
    assert CascadedLBF.from_bytes(f.to_bytes()).contains_batch(keys).all()


@pytest.mark.parametrize("fmt", ["q32", "q16", "q8", "mixed"])
def test_every_prefix_size_is_exact(fmt):
    """A CLBF stores a truncated model: its bytes must equal the planned prefix size."""
    _, _, _, model = data()
    m = model.with_tree_formats(["q8", "q32", "q16"] * 8) if fmt == "mixed" else GBDTModel.from_bytes(model.to_bytes(fmt))
    sizes = m.prefix_sizes(fmt)
    assert [len(m.truncate(d).to_bytes(fmt)) for d in range(1, m.num_trees + 1)] == sizes.tolist()


def test_url_formats_use_exact_integer_thresholds():
    """URL features are whole numbers: q16 makes the same decisions and scores as the `quantized`
    format (floored thresholds, float16 leaves), in fewer bytes."""
    keys, _, test, model = data()
    q = keys + test
    q16 = GBDTModel.from_bytes(model.to_bytes("q16"))
    ruben = GBDTModel.from_bytes(model.to_bytes("quantized"))
    assert np.array_equal(q16.staged_raw_scores(q), ruben.staged_raw_scores(q))
    assert len(model.to_bytes("q16")) < len(model.to_bytes("quantized"))


def test_fractional_features_keep_float_thresholds():
    from lbf.models import CharGBDTModel

    words = random_strings(1500, 21)
    others = [s[::-1] + "q" for s in random_strings(1500, 22)]
    model = CharGBDTModel(n_estimators=10, num_leaves=7).fit(words, others)
    compact = CharGBDTModel.from_bytes(model.to_bytes("compact"))
    q32 = CharGBDTModel.from_bytes(model.to_bytes("q32"))
    assert np.abs(compact.staged_raw_scores(words + others) - q32.staged_raw_scores(words + others)).max() < 1e-5
    assert q32.score(words[0]) == pytest.approx(float(q32.score_batch([words[0]])[0]), abs=1e-12)
    with pytest.raises(ValueError, match="integral"):
        model.to_bytes("quantized")
