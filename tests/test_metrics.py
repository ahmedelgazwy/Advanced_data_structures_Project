import numpy as np
import pytest

from lbf.eval.metrics import (
    batched_time_ns,
    false_negatives,
    false_positive_count,
    per_query_times_ns,
    serialized_size,
    summarize_query_times,
    timer_overhead_ns,
    wilson_interval,
)
from lbf.filters import BloomFilter
from lbf.models import HashStubModel
from tests.helpers import random_strings


def test_serialized_size_sums_components_and_skips_none():
    bf = BloomFilter().build(random_strings(1000, 0), config={"fpr": 0.01})
    model = HashStubModel(3)
    assert serialized_size(bf, model, None) == len(bf.to_bytes()) + len(model.to_bytes())


def test_false_negative_and_positive_counts():
    keys, others = random_strings(2000, 0, "k:"), random_strings(20_000, 1, "o:")
    bf = BloomFilter().build(keys, config={"fpr": 0.05})
    assert false_negatives(bf, keys) == 0
    fp = false_positive_count(bf, others)
    assert 0 < fp < 0.1 * len(others)


def test_wilson_interval_brackets_the_estimate():
    lo, hi = wilson_interval(10, 1000)
    assert lo < 0.01 < hi and 0 <= lo and hi <= 1
    assert wilson_interval(0, 100)[0] == 0.0
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_per_query_timing_returns_answers_in_order():
    bf = BloomFilter().build(["a", "b"], config={"fpr": 0.001})
    times, answers = per_query_times_ns(bf.contains, ["a", "zz", "b"], warmup=1)
    assert times.shape == (3,) and (times >= 0).all()
    assert answers.tolist()[0] is True and answers.tolist()[2] is True


def test_summary_uses_only_rejected_queries_for_reject_time():
    times = np.array([100, 200, 300, 400])
    answers = np.array([True, False, True, False])
    s = summarize_query_times(times, answers, overhead_ns=50)
    assert s["mean_query_ns"] == pytest.approx(200)
    assert s["mean_reject_ns"] == pytest.approx(250)
    assert np.isnan(summarize_query_times(times, np.ones(4, bool))["mean_reject_ns"])


def test_timer_overhead_and_batched_time_are_positive():
    assert 0 <= timer_overhead_ns(1000) < 10_000
    bf = BloomFilter().build(random_strings(100, 0), config={"fpr": 0.01})
    assert batched_time_ns(bf.contains_batch, random_strings(1000, 1)) > 0
