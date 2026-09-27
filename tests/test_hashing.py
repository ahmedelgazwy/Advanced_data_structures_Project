import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from lbf.utils.hashing import hash_pair, hash_pairs, probe_positions, probe_positions_batch, uniform_hash

keys_strategy = st.lists(st.one_of(st.text(max_size=30), st.binary(max_size=30)), min_size=1, max_size=50)


@given(keys=keys_strategy, seed=st.integers(0, 2**64 - 1))
def test_scalar_and_batch_hashes_agree(keys, seed):
    h1, h2 = hash_pairs(keys, seed)
    for i, key in enumerate(keys):
        assert hash_pair(key, seed) == (int(h1[i]), int(h2[i]))


@given(
    keys=keys_strategy,
    seed=st.integers(0, 2**32),
    m=st.integers(1, 2**39),
    k=st.integers(1, 40),
)
@settings(max_examples=200)
def test_probe_positions_agree_and_stay_in_range(keys, seed, m, k):
    h1, h2 = hash_pairs(keys, seed)
    batch = probe_positions_batch(h1, h2, m, k)
    assert batch.shape == (len(keys), k)
    for i, key in enumerate(keys):
        scalar = probe_positions(*hash_pair(key, seed), m, k)
        assert scalar == [int(p) for p in batch[i]]
        assert all(0 <= p < m for p in scalar)


def test_probes_are_not_all_identical():
    h1, h2 = hash_pairs([f"key{i}" for i in range(1000)], seed=3)
    pos = probe_positions_batch(h1, h2, m=1000, k=5)
    assert (pos != pos[:, :1]).any(axis=1).all()


def test_seed_changes_hashes():
    assert hash_pair("abc", 0) != hash_pair("abc", 1)


def test_uniform_hash_is_uniform():
    u = uniform_hash([str(i) for i in range(50_000)], seed=0)
    assert u.min() >= 0 and u.max() < 1
    hist, _ = np.histogram(u, bins=10, range=(0, 1))
    assert (np.abs(hist - 5000) < 5 * np.sqrt(5000)).all()
