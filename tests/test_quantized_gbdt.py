"""Quantized GBDT storage, prefix accounting and frozen-filter correctness."""

import struct
import numpy as np
import pytest

pytest.importorskip('lightgbm')

from lbf.models import GBDTModel
from lbf.models.gbdt import _SPLIT_DTYPE, _quant_dtype
from lbf.filters import LearnedBloomFilter, SandwichedLBF, PartitionedLBF, AdaptiveLBF, CascadedLBF


@pytest.fixture
def fitted():
    rng = np.random.default_rng(7)
    keys = [f'https://host{i}.com/login?id={int(rng.integers(10000))}' for i in range(300)]
    negs = [f'host{i}.com/news/{int(rng.integers(10000))}' for i in range(600)]
    model = GBDTModel(n_estimators=13, num_leaves=15).fit(keys, negs[:300])
    return model, keys, negs[300:]


def test_quantized_roundtrip_prefix_sizes_and_score_paths(fitted):
    model, keys, negs = fitted
    blob = model.to_bytes('quantized')
    restored = GBDTModel.from_bytes(blob)
    assert len(blob) < 0.6 * model.size_bytes('compact')
    assert restored.to_bytes() == blob and restored.size_bytes() == len(blob)
    queries = keys[:30] + negs[:30] + ['', 'http://[broken', 'https://é.com/１２٣']
    np.testing.assert_allclose(model.score_batch(queries), restored.score_batch(queries), rtol=0, atol=.003)
    np.testing.assert_allclose([restored.score(x) for x in queries], restored.score_batch(queries), rtol=0, atol=1e-12)
    np.testing.assert_allclose([list(restored.iter_raw_scores(x)) for x in queries],
                               restored.staged_raw_scores(queries), rtol=0, atol=1e-12)
    for fmt in ('compact', 'quantized'):
        assert restored.prefix_sizes(fmt).tolist() == [restored.truncate(d).size_bytes(fmt)
                                                       for d in range(1, restored.num_trees + 1)]
    assert model.prefix_sizes('quantized').tolist() == [model.truncate(d).size_bytes('quantized')
                                                       for d in range(1, model.num_trees + 1)]


@pytest.mark.parametrize('threshold,width', [(1e-35, 1), (255.5, 1), (256.5, 2),
                                            (65536.5, 4), (-.5, 8), (1e20, 8)])
def test_threshold_width_and_integral_decisions(threshold, width):
    m = GBDTModel()
    splits = np.array([(0, 0, threshold, -1, -2)], dtype=_SPLIT_DTYPE)
    m._trees = [(splits, np.array([.25, -.5]))]
    blob = m.to_bytes('quantized')
    assert blob[17] == width
    q = GBDTModel.from_bytes(blob)
    x = np.zeros((5, 20), dtype=np.float32)
    x[:, 0] = [0, 1, 255, 65536, 100000]
    np.testing.assert_array_equal(m.tree_raw_scores(x, 0), q.tree_raw_scores(x, 0))


def test_quantized_rejects_corruption(fitted):
    m, *_ = fitted
    blob = m.to_bytes('quantized')
    for bad in (blob[:8], blob[:15], blob[:-1], blob + b'x'):
        with pytest.raises(ValueError):
            GBDTModel.from_bytes(bad)
    bad = bytearray(blob)
    bad[17] = 3
    with pytest.raises(ValueError, match='width'):
        GBDTModel.from_bytes(bad)
    splits, leaves, tw, cw = struct.unpack_from('<IIBB', blob, 9)
    dtype = _quant_dtype(tw, cw)
    bad = bytearray(blob)
    struct.pack_into('<h' if cw == 2 else '<i', bad, 19 + dtype.fields['left'][1], 0)
    with pytest.raises(ValueError, match='cycle'):
        GBDTModel.from_bytes(bad)
    bad = bytearray(blob)
    struct.pack_into('<e', bad, 19 + splits * dtype.itemsize, float('nan'))
    with pytest.raises(ValueError, match='non-finite'):
        GBDTModel.from_bytes(bad)


@pytest.mark.parametrize('cls', [LearnedBloomFilter, SandwichedLBF, PartitionedLBF, AdaptiveLBF, CascadedLBF])
def test_every_filter_uses_the_restored_quantized_model(fitted, cls):
    model, keys, negs = fitted
    config = dict(model=model, model_format='quantized', fpr=.01, seed=2, segments=30, regions=2)
    f = cls().build(keys, negs, config)
    assert f.contains_batch(keys).all() and all(f.contains(x) for x in keys)
    g = cls.from_bytes(f.to_bytes())
    np.testing.assert_array_equal(g.contains_batch(keys + negs), f.contains_batch(keys + negs))
    assert g.to_bytes() == f.to_bytes()
    if f.model is not None:
        assert f.model._format == 'quantized'
