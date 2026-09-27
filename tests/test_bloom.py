import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from lbf.eval.metrics import false_negatives
from lbf.filters import BloomFilter, get_filter
from lbf.filters.bloom import ALL, EMPTY, optimal_params, theoretical_fpr
from tests.helpers import random_strings

key_sets = st.lists(st.one_of(st.text(max_size=40), st.binary(max_size=40)), max_size=300, unique=True)


# ---------------------------------------------------------- no false negatives
@given(keys=key_sets, fpr=st.floats(1e-5, 0.9), seed=st.integers(0, 2**64 - 1))
@settings(max_examples=150, deadline=None)
def test_zero_false_negatives_any_inserted_set(keys, fpr, seed):
    bf = BloomFilter().build(keys, config={"fpr": fpr, "seed": seed})
    assert all(bf.contains(k) for k in keys)
    assert bf.contains_batch(keys).all()


@given(keys=key_sets.filter(len), bits=st.floats(0.5, 30), seed=st.integers(0, 1000))
@settings(max_examples=100, deadline=None)
def test_zero_false_negatives_when_undersized(keys, bits, seed):
    """Even a badly undersized filter (high FPR) never loses a key."""
    bf = BloomFilter().build(keys, config={"bits_per_key": bits, "seed": seed})
    assert false_negatives(bf, keys) == 0


@given(keys=key_sets, queries=st.lists(st.text(max_size=40), max_size=100), seed=st.integers(0, 2**32))
@settings(max_examples=100, deadline=None)
def test_scalar_and_batch_queries_agree(keys, queries, seed):
    bf = BloomFilter().build(keys, config={"fpr": 0.2, "seed": seed})
    assert [bf.contains(q) for q in queries] == bf.contains_batch(queries).tolist()


def test_incremental_adds_equal_bulk_build():
    keys = random_strings(5000, 0)
    bulk = BloomFilter.for_fpr(len(keys), 0.01, seed=5)
    bulk.add_batch(keys)
    one_by_one = BloomFilter.for_fpr(len(keys), 0.01, seed=5)
    for k in keys:
        one_by_one.add(k)
    assert bulk == one_by_one


# ---------------------------------------------------------- FPR vs the formula
@pytest.mark.parametrize("target", [0.1, 0.02, 0.01, 0.001])
@pytest.mark.parametrize("seed", [0, 1])
def test_empirical_fpr_matches_formula(target, seed):
    n, n_queries = 20_000, 300_000
    keys = random_strings(n, seed, prefix="k:")
    queries = random_strings(n_queries, seed + 100, prefix="q:")  # disjoint from keys by prefix
    bf = BloomFilter().build(keys, config={"fpr": target, "seed": seed})

    expected = theoretical_fpr(bf.m, bf.k, n)
    assert expected == pytest.approx(target, rel=0.15)  # sizing hits the target up to k rounding
    observed = bf.contains_batch(queries).mean()
    sd = math.sqrt(expected * (1 - expected) / n_queries)
    assert abs(observed - expected) <= 5 * sd + 0.03 * expected


def test_bits_per_key_is_1_44_log2_inverse_fpr():
    for p in (0.1, 0.01, 0.001, 1e-4):
        m, k = optimal_params(100_000, p)
        assert m / 100_000 == pytest.approx(1.44 * math.log2(1 / p), rel=0.01)
        assert k == max(1, round(math.log2(1 / p)))


def test_fill_ratio_is_about_half_at_optimal_k():
    keys = random_strings(20_000, 3)
    bf = BloomFilter().build(keys, config={"fpr": 0.01})
    assert bf.fill_ratio() == pytest.approx(0.5, abs=0.03)


# ------------------------------------------------------------- serialization
@given(keys=key_sets, fpr=st.floats(1e-4, 1.5), seed=st.integers(0, 2**64 - 1))
@settings(max_examples=100, deadline=None)
def test_serialization_round_trip(keys, fpr, seed):
    bf = BloomFilter().build(keys, config={"fpr": fpr, "seed": seed})
    blob = bf.to_bytes()
    clone = BloomFilter.from_bytes(blob)
    assert clone == bf and clone.to_bytes() == blob
    assert clone.contains_batch(keys).all() or not keys
    assert bf.size_bytes() == len(blob) == 32 + (bf.m + 7) // 8


def test_size_is_bits_plus_constant_header():
    bf = BloomFilter().build(random_strings(10_000, 0), config={"fpr": 0.01})
    assert bf.size_bytes() - (bf.m + 7) // 8 == 32


def test_corrupt_blob_is_rejected():
    blob = BloomFilter().build(["a", "b"], config={"fpr": 0.1}).to_bytes()
    with pytest.raises(ValueError):
        BloomFilter.from_bytes(b"XXXX" + blob[4:])
    with pytest.raises(ValueError):
        BloomFilter.from_bytes(blob[:-1])


# ------------------------------------------------------------- determinism
def test_same_seed_same_bits_different_seed_different_bits():
    keys = random_strings(1000, 0)
    a = BloomFilter().build(keys, config={"fpr": 0.01, "seed": 1})
    b = BloomFilter().build(keys, config={"fpr": 0.01, "seed": 1})
    c = BloomFilter().build(keys, config={"fpr": 0.01, "seed": 2})
    assert a == b and a != c


# ------------------------------------------------------------ degenerate modes
def test_empty_filter_rejects_everything():
    bf = BloomFilter().build([], config={"fpr": 0.01})
    assert bf.mode == EMPTY and bf.size_bytes() == 32
    assert not bf.contains("anything") and not bf.contains_batch(["a", "b"]).any()
    with pytest.raises(ValueError):
        bf.add("x")


def test_fpr_one_filter_accepts_everything_with_no_bits():
    bf = BloomFilter().build(["a", "b"], config={"fpr": 1.0})
    assert bf.mode == ALL and bf.m == 0
    assert bf.contains("zzz") and bf.contains_batch(["q", "r"]).all()
    assert bf.expected_fpr() == 1.0


def test_explicit_bit_budget():
    keys = random_strings(1000, 0)
    bf = BloomFilter().build(keys, config={"m_bits": 8000, "seed": 1})
    assert bf.m == 8000 and bf.k == round(8 * math.log(2)) and bf.contains_batch(keys).all()
    assert BloomFilter().build(keys, config={"m_bits": 8000, "k": 3}).k == 3
    assert BloomFilter().build([], config={"m_bits": 8000}).mode == EMPTY
    assert BloomFilter().build(keys, config={"m_bits": 0}).mode == ALL


def test_build_rejects_two_sizing_options():
    with pytest.raises(ValueError):
        BloomFilter().build(["a"], config={"fpr": 0.1, "bits_per_key": 8})


def test_registry():
    assert get_filter("bloom") is BloomFilter
    with pytest.raises(KeyError):
        get_filter("nope")


def test_unicode_and_bytes_keys():
    keys = ["héllo", "日本語", "😀", b"\x00\xff", ""]
    bf = BloomFilter().build(keys, config={"fpr": 0.001})
    assert bf.contains_batch(keys).all()
    with pytest.raises(TypeError):
        bf.contains(123)  # type: ignore[arg-type]


def test_duplicate_inserts_are_harmless():
    bf = BloomFilter.for_fpr(10, 0.01)
    bf.add_batch(["x"] * 10)
    assert bf.contains("x") and bf.n == 10
    assert 1 <= round(bf.fill_ratio() * bf.m) <= bf.k  # one distinct key sets at most k bits
