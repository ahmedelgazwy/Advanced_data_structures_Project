import numpy as np
import pytest

pytest.importorskip("torch")

from lbf.models.characters import encode_characters, UNKNOWN, VOCAB_SIZE
from lbf.models.neural import CharacterCNN, CharacterGRU, TinyTransformer


def test_character_encoding_is_deterministic_and_preserves_case():
    tokens, lengths = encode_characters(["Aa é\n", b"abc", "", "abcdef"], 5)
    assert VOCAB_SIZE == 97
    np.testing.assert_array_equal(tokens, [[35, 67, 2, UNKNOWN, UNKNOWN], [67, 68, 69, 0, 0],
                                           [UNKNOWN, 0, 0, 0, 0], [67, 68, 69, 70, 71]])
    np.testing.assert_array_equal(lengths, [5, 3, 1, 5])
    np.testing.assert_array_equal(tokens, encode_characters(["Aa é\n", b"abc", "", "abcdef"], 5)[0])
    assert encode_characters([], 5)[0].shape == (0, 5)
    with pytest.raises(ValueError):
        encode_characters(["a"], 0)


@pytest.mark.parametrize("cls,config", [
    (CharacterCNN, dict(embedding_dim=4, channels=(5, 6))),
    (CharacterGRU, dict(embedding_dim=4, hidden_dim=5)),
    (TinyTransformer, dict(embedding_dim=8, heads=2, layers=2, feedforward_dim=12)),
])
def test_character_models_training_export_serialization_and_pruning(cls, config):
    import torch

    keys = [f"http://evil{i}/login" for i in range(8)]
    negatives = [f"nice{i}.com" for i in range(8)]
    queries = keys[:2] + negatives[:2] + ["", "é", b"abc", "abc" * 30]
    a = cls(seed=4, epochs=1, max_length=24, batch_size=8, **config).fit(keys, negatives)
    b = cls(seed=4, epochs=1, max_length=24, batch_size=8, **config).fit(keys, negatives)
    scores = a.score_batch(queries)
    np.testing.assert_array_equal(scores, b.score_batch(queries))
    assert a.to_bytes() == b.to_bytes()
    assert a.to_bytes("compact") == b.to_bytes("compact")
    assert scores.dtype == np.float64 and np.isfinite(scores).all()
    assert ((scores >= 0) & (scores <= 1)).all()
    np.testing.assert_allclose(scores, [a.score(x) for x in queries], rtol=0, atol=2e-7)
    assert a.score_batch([]).shape == (0,)
    # Check all three NumPy forward passes against the independent PyTorch network.
    network = a._network().eval()
    network.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in a._weights.items()})
    tokens, lengths = encode_characters(queries, 24)
    with torch.no_grad():
        expected = torch.sigmoid(network(torch.from_numpy(tokens), torch.from_numpy(lengths))).numpy()
    np.testing.assert_allclose(scores, expected, rtol=0, atol=3e-7)
    for fmt in ("native", "compact"):
        blob = a.to_bytes(fmt)
        restored = cls.from_bytes(blob)
        assert restored.size_bytes() == a.size_bytes(fmt) == len(blob)
        assert restored.to_bytes() == blob
        np.testing.assert_allclose(scores, restored.score_batch(queries), rtol=0, atol=0 if fmt == "native" else 0.01)
        for corrupt in (b"XXXX" + blob[4:], blob[:9], blob[:-30]):
            with pytest.raises(ValueError):
                cls.from_bytes(corrupt)
    original_size = a.size_bytes()
    original_compact_size = a.size_bytes("compact")
    a.prune(0.5)
    assert a.size_bytes() == original_size
    assert a.size_bytes("compact") == original_compact_size
    values = np.concatenate([v.ravel() for v in a._weights.values() if v.ndim >= 2])
    assert np.count_nonzero(values == 0) >= len(values) // 2
    np.testing.assert_array_equal(a.score_batch(queries), cls.from_bytes(a.to_bytes()).score_batch(queries))
    with pytest.raises(ValueError):
        a.prune(1.1)


def test_character_models_reject_unfitted_and_invalid_configuration():
    for cls in (CharacterCNN, CharacterGRU, TinyTransformer):
        model = cls()
        with pytest.raises(ValueError, match="not fitted"):
            model.score("a")
        with pytest.raises(ValueError, match="not fitted"):
            model.to_bytes()
        with pytest.raises(ValueError, match="both keys and negatives"):
            model.fit(["a"], [])
    with pytest.raises(ValueError):
        TinyTransformer(embedding_dim=33)
