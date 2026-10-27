"""Compare lazy routes with the eager oracle and count actual model work."""

import numpy as np
import pytest

pytest.importorskip('lightgbm')

from lbf.filters import BloomFilter, CascadedLBF, SandwichedLBF
from lbf.filters.bloom import EMPTY
from lbf.models import GBDTModel


@pytest.fixture
def model():
    keys = [f'https://192.168.0.{i}/login?account={i}' for i in range(100)]
    negs = [f'example.com/news/article{i}' for i in range(100)]
    return GBDTModel(n_estimators=5, num_leaves=7).fit(keys, negs)


@pytest.mark.parametrize('route,expected', [('first_miss', 0), ('second_miss', 1),
                                          ('branch', 1), ('final', 3)])
def test_cascade_skips_unreached_trees_and_features(model, monkeypatch, route, expected):
    f = CascadedLBF()
    f.model = GBDTModel.from_bytes(model.truncate(3).to_bytes('compact'))
    f.depth = 3
    f.trunks = [BloomFilter.always_true() for _ in range(3)]
    f.branches = [BloomFilter.always_true() for _ in range(2)]
    f.finals = [BloomFilter.always_true()]
    f.branch_thresholds = np.full(2, np.inf)
    f.final_thresholds = np.zeros(0)
    if route.endswith('miss'):
        f.trunks[0 if route == 'first_miss' else 1] = BloomFilter(mode=EMPTY)
    if route == 'branch':
        f.branch_thresholds[0] = -np.inf
    queries = ['example.com/a', 'https://evil.com/login', '']
    oracle = f.contains_scored_batch(queries, f.model.staged_raw_scores(queries))
    calls = []
    original = f.model.iter_raw_scores
    def counted(x, d):
        for raw in original(x, d):
            calls.append(x)
            yield raw
    monkeypatch.setattr(f.model, 'iter_raw_scores', counted)
    np.testing.assert_array_equal([f.contains(x) for x in queries], oracle)
    assert len(calls) == expected * len(queries)
    calls.clear()
    features = []
    extract, tree = f.model.features_batch, f.model.tree_raw_scores
    def extract_counted(xs):
        features.append(len(xs))
        return extract(xs)
    def tree_counted(x, j):
        calls.append((j, len(x)))
        return tree(x, j)
    monkeypatch.setattr(f.model, 'features_batch', extract_counted)
    monkeypatch.setattr(f.model, 'tree_raw_scores', tree_counted)
    np.testing.assert_array_equal(f.contains_batch(queries), oracle)
    assert calls == [(i, len(queries)) for i in range(expected)]
    assert features == ([len(queries)] if expected else [])
    assert f.contains_batch([]).size == 0


def test_sandwich_does_not_score_initial_misses(model, monkeypatch):
    f = SandwichedLBF()
    f.model = model
    f.initial = BloomFilter().build(['member'], config={'fpr': 0.001})
    f.threshold = 0.5
    queries = ['member', 'outside', '']
    oracle = f.contains_scored_batch(queries, model.score_batch(queries))
    original = model.score_batch
    seen = []
    def checked(xs):
        assert all(f.initial.contains(x) for x in xs)
        seen.extend(xs)
        return original(xs)
    monkeypatch.setattr(model, 'score_batch', checked)
    np.testing.assert_array_equal(f.contains_batch(queries), oracle)
    assert seen == [x for x in queries if f.initial.contains(x)]
    def checked_one(x):
        assert f.initial.contains(x)
        return float(original([x])[0])
    monkeypatch.setattr(model, 'score', checked_one)
    np.testing.assert_array_equal([f.contains(x) for x in queries], oracle)
