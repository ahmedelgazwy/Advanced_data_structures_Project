import numpy as np
import pandas as pd

from lbf.models.features import url_features, url_features_one


def test_url_features_match_phase0_values_and_are_deterministic():
    urls = [
        "https://www.Example.com/login?a=12&b=x#frag", "http://192.168.0.1:8080/a",
        "bit.ly/a", "http://[broken", "", "https://éxample.com/１２٣", "@?- =.#%+$!*,//",
    ]
    # Frozen output of the original Phase 0 extractor, including its feature order.
    columns = [
        "url_len", "count_at", "count_qmark", "count_dash", "count_eq", "count_dot",
        "count_hash", "count_pct", "count_plus", "count_dollar", "count_excl", "count_star",
        "count_comma", "count_dslash", "abnormal_url", "https", "digits", "letters",
        "Shortining_Service", "having_ip_address",
    ]
    expected = pd.DataFrame([
        [43, 0, 1, 0, 2, 2, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 2, 30, 0, 0],
        [25, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 12, 5, 0, 1],
        [8, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 1, 0],
        [14, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 10, 0, 0],
        [0] * 20,
        [23, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 3, 15, 0, 0],
        [15, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0],
    ], columns=columns, dtype=np.float32)
    pd.testing.assert_frame_equal(url_features(urls), expected)
    pd.testing.assert_frame_equal(url_features(urls), url_features(urls))


def test_url_features_empty_batch_keeps_schema():
    empty = url_features([])
    assert empty.shape == (0, 20)
    assert empty.columns.tolist() == url_features(["example.com"]).columns.tolist()
    assert (empty.dtypes == np.float32).all()


def test_scalar_features_match_batch_on_generated_and_unusual_urls():
    from hypothesis import given, settings, strategies as st

    @given(st.text(max_size=300))
    @settings(max_examples=150, deadline=None)
    def check(url):
        np.testing.assert_array_equal(url_features_one(url), url_features([url]).to_numpy()[0])

    check()
    for url in ["", "http://[broken", "https://éxample.com/１２٣", "/////", "HTTPS://a.COM?a=2", "bit.ly/a"]:
        row = url_features_one(url)
        assert row.dtype == np.float32 and row.shape == (20,)
        np.testing.assert_array_equal(row, url_features([url]).to_numpy()[0])
