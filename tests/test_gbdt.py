import numpy as np
import pytest

pytest.importorskip("lightgbm")

from lbf.models import GBDTModel
from lbf.models.features import url_features


@pytest.fixture
def training_urls():
    keys = [f"https://192.168.0.{i}/login?account={i}" for i in range(100)]
    negatives = [f"example.com/news/article{i}" for i in range(100)]
    return keys, negatives


def test_gbdt_scores_are_probabilities_and_scalar_matches_batch(training_urls):
    keys, negatives = training_urls
    model = GBDTModel(seed=7, n_estimators=10, num_leaves=7).fit(keys, negatives)
    scores = model.score_batch(keys + negatives)
    assert scores.dtype == np.float64 and scores.shape == (200,)
    assert np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all()
    assert scores[:100].mean() > scores[100:].mean()
    assert model.score(keys[0]) == scores[0]
    assert model.score(keys[0].encode()) == scores[0]
    assert model.score_batch([]).shape == (0,)


def test_gbdt_fixed_seed_is_deterministic(training_urls):
    keys, negatives = training_urls
    a = GBDTModel(seed=7, n_estimators=10, num_leaves=7).fit(keys, negatives)
    b = GBDTModel(seed=7, n_estimators=10, num_leaves=7).fit(keys, negatives)
    np.testing.assert_array_equal(a.score_batch(keys + negatives), b.score_batch(keys + negatives))
    assert a.to_bytes() == b.to_bytes()
    assert a.to_bytes("compact") == b.to_bytes("compact")


def test_gbdt_serialization_round_trip(training_urls):
    keys, negatives = training_urls
    model = GBDTModel(seed=7, n_estimators=10, num_leaves=7).fit(keys, negatives)
    blob = model.to_bytes()
    clone = GBDTModel.from_bytes(blob)
    assert model.size_bytes() == len(blob)
    np.testing.assert_array_equal(model.score_batch(keys + negatives), clone.score_batch(keys + negatives))
    with pytest.raises(ValueError):
        GBDTModel.from_bytes(b"XXXX" + blob[4:])


def test_gbdt_requires_fitting_and_two_training_classes():
    model = GBDTModel()
    with pytest.raises(ValueError, match="not fitted"):
        model.score("example.com")
    with pytest.raises(ValueError, match="not fitted"):
        model.to_bytes()
    with pytest.raises(ValueError, match="both keys and negatives"):
        model.fit(["example.com"], [])


def test_phase0_uses_the_shared_feature_extractor():
    from experiments.phase0_fastplbf.make_scores import url_features as phase0_features

    assert phase0_features is url_features


def test_gbdt_compact_round_trip_preserves_scores_and_counts_bytes(training_urls):
    keys, negatives = training_urls
    model = GBDTModel(seed=7, n_estimators=10, num_leaves=7).fit(keys, negatives)
    blob = model.to_bytes("compact")
    compact = GBDTModel.from_bytes(blob)
    queries = keys + negatives + ["", "http://[broken", "https://éxample.com/１２٣"]
    np.testing.assert_allclose(model.score_batch(queries), compact.score_batch(queries), rtol=0, atol=1e-12)
    assert compact.score(queries[0]) == compact.score_batch(queries[:1])[0]
    assert compact.score_batch([]).shape == (0,)
    assert compact.to_bytes() == blob
    assert compact.size_bytes() == model.size_bytes("compact") == len(blob)
    assert model.size_bytes("native") == len(model.to_bytes()) > len(blob)
    with pytest.raises(ValueError, match="no native"):
        compact.to_bytes("native")
    with pytest.raises(ValueError, match="unknown GBDT format"):
        model.to_bytes("other")


def test_gbdt_compact_supports_a_tree_without_splits():
    model = GBDTModel(seed=7).fit(["a"] * 30, ["b"] * 30)
    compact = GBDTModel.from_bytes(model.to_bytes("compact"))
    np.testing.assert_allclose(model.score_batch(["a", "b"]), compact.score_batch(["a", "b"]), rtol=0, atol=1e-12)


def test_gbdt_compact_rejects_truncation_and_cycles(training_urls):
    import struct

    keys, negatives = training_urls
    blob = GBDTModel(seed=7, n_estimators=10, num_leaves=7).fit(keys, negatives).to_bytes("compact")
    for corrupt in (blob[:5], blob[:-1], blob + b"extra"):
        with pytest.raises(ValueError):
            GBDTModel.from_bytes(corrupt)
    n_splits = struct.unpack_from("<I", blob, 9)[0]
    # First threshold and first leaf, after the first tree's split array.
    for offset in (17 + 2, 17 + n_splits * 18):
        for value in (float("nan"), float("inf")):
            corrupt = bytearray(blob)
            struct.pack_into("<d", corrupt, offset, value)
            with pytest.raises(ValueError, match="non-finite"):
                GBDTModel.from_bytes(corrupt)
    corrupt = bytearray(blob)
    # First split's left child, after magic/version, tree count, tree header and feature/flags/threshold.
    struct.pack_into("<i", corrupt, 5 + 4 + 8 + 10, 0)
    with pytest.raises(ValueError, match="cycle"):
        GBDTModel.from_bytes(corrupt)


def test_gbdt_prefix_matches_lightgbm_and_compact(training_urls):
    keys, negatives = training_urls
    model = GBDTModel(seed=7, n_estimators=10, num_leaves=7).fit(keys, negatives)
    compact = GBDTModel.from_bytes(model.to_bytes("compact"))
    queries = keys[:5] + negatives[:5]
    for d in (1, 3, model.num_trees):
        expected = model._booster.predict(url_features(queries), num_iteration=d, num_threads=1)
        np.testing.assert_array_equal(model.score_prefix_batch(queries, d), expected)
        np.testing.assert_allclose(compact.score_prefix_batch(queries, d), expected, rtol=0, atol=1e-12)
        assert model.score_prefix(queries[0], d) == expected[0]
    np.testing.assert_array_equal(model.score_prefix_batch(queries, model.num_trees), model.score_batch(queries))
    assert compact.num_trees == model.num_trees
    assert model.score_prefix_batch([], 1).shape == (0,)
    for invalid in (0, -1, model.num_trees + 1, 1.5, True):
        with pytest.raises(ValueError, match="prefix"):
            model.score_prefix_batch([], invalid)


@pytest.mark.parametrize("fmt", ["native", "compact"])
def test_scalar_and_lazy_scores_match_every_batch_prefix(training_urls, fmt):
    keys, negatives = training_urls
    fitted = GBDTModel(seed=7, n_estimators=13, num_leaves=7).fit(keys, negatives)
    model = GBDTModel.from_bytes(fitted.to_bytes(fmt))
    blob = model.to_bytes()
    queries = keys + negatives + ["", "http://[broken", "https://éxample.com/１２٣", b"bit.ly/a"]
    staged = model.staged_raw_scores(queries)
    np.testing.assert_allclose([list(model.iter_raw_scores(x)) for x in queries], staged, rtol=0, atol=1e-12)
    for d in range(1, model.num_trees + 1):
        np.testing.assert_allclose([model.score_prefix(x, d) for x in queries],
                                   model.score_prefix_batch(queries, d), rtol=0, atol=1e-12)
    assert model.to_bytes() == blob  # inference caches do not change the representation
    for invalid in (0, -1, model.num_trees + 1, 1.5, True):
        with pytest.raises(ValueError, match="prefix"):
            model.score_prefix("x", invalid)


def test_scalar_scoring_does_not_use_pandas(training_urls, monkeypatch):
    import lbf.models.gbdt as module

    model = GBDTModel(n_estimators=3).fit(*training_urls)
    def fail(*args, **kwargs):
        raise AssertionError("scalar scoring invoked the batch feature extractor")
    monkeypatch.setattr(module, "url_features", fail)
    assert np.isfinite(model.score("example.com"))
