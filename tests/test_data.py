import json

import pytest
from hypothesis import given
from hypothesis import strategies as st

from lbf.data import splits
from lbf.data.normalize import host_of, normalize_url, registrable_domain
from lbf.data.splits import TestSetAccessError, load_keys, load_negatives, load_shifted, test_set_access, verify


# ------------------------------------------------------------ normalization
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("HTTP://WWW.Example.COM/Path/Q?A=B/", "http://www.example.com/Path/Q?A=B"),
        ("example.com/", "example.com"),
        ("Example.com/Dir//", "example.com/Dir"),
        ("User:Pw@Host.COM:8080/X/", "User:Pw@host.com:8080/X"),
        ("  exa mple.com\n/", "example.com"),
        ("http://", "http://"),
        ("http:///", "http://"),
        ("///", ""),
    ],
)
def test_normalize_examples(raw, expected):
    assert normalize_url(raw) == expected


@given(st.text(max_size=60))
def test_normalize_is_idempotent(url):
    once = normalize_url(url)
    assert normalize_url(once) == once


@given(st.text(max_size=60))
def test_normalize_only_lowercases_the_host(text):
    path = "".join(ch for ch in text if not ch.isspace() and ch != "/") + "X"
    assert normalize_url("HTTP://Host.COM/" + path) == "http://host.com/" + path


def test_host_and_registrable_domain():
    assert host_of("http://user@News.BBC.co.uk:80/x") == "news.bbc.co.uk"
    assert registrable_domain("news.bbc.co.uk") == "bbc.co.uk"
    assert registrable_domain("192.168.0.1") == "192.168.0.1"
    assert host_of("http://[::1]:8080/a") == "[::1]"


# -------------------------------------------------------- split discipline
def test_train_and_val_load_freely(tiny_dataset):
    assert len(load_keys(tiny_dataset)) == 2000
    assert len(load_negatives(tiny_dataset, "train")) == 1800
    assert len(load_negatives(tiny_dataset, "val")) == 600


def test_test_split_and_shift_sets_are_guarded(tiny_dataset, tmp_path):
    with pytest.raises(TestSetAccessError):
        load_negatives(tiny_dataset, "test")
    with pytest.raises(TestSetAccessError):
        load_shifted(tiny_dataset, "other_source")
    log = tmp_path / "access.log"
    with test_set_access("unit test", log_path=log):
        assert len(load_negatives(tiny_dataset, "test")) == 600
        assert len(load_shifted(tiny_dataset, "other_source")) == 500
    assert "unit test" in log.read_text()
    with pytest.raises(TestSetAccessError):  # access ends with the block
        load_negatives(tiny_dataset, "test")


def test_verify_detects_tampering(tiny_dataset):
    path = splits.processed_dir(tiny_dataset) / "negatives_val.csv"
    with open(path, "a", encoding="utf-8") as fh:
        fh.write("tampered\n")
    with pytest.raises(AssertionError, match="checksum"):
        verify(tiny_dataset)


def test_verify_detects_overlap(tiny_dataset):
    # Leak a key into the train negatives and refresh the checksum so only the overlap check can fail.
    pdir = splits.processed_dir(tiny_dataset)
    key = load_keys(tiny_dataset)[0]
    with open(pdir / "negatives_train.csv", "a", encoding="utf-8") as fh:
        fh.write(key + "\n")
    manifest = json.loads((pdir / "manifest.json").read_text())
    manifest["files"][f"processed/{tiny_dataset}/negatives_train.csv"]["sha256"] = splits.sha256_file(
        pdir / "negatives_train.csv"
    )
    (pdir / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(AssertionError, match="share"):
        verify(tiny_dataset)


def test_literal_nan_like_keys_survive_round_trip(tmp_path, monkeypatch):
    import pandas as pd

    from lbf.data.store import write_dataset

    monkeypatch.setenv("LBF_DATA_DIR", str(tmp_path))
    odd = ["nan", "null", "NA", "none", "", "a,b", 'quo"te']
    odd = [k for k in odd if k]  # empty keys are dropped by the pipelines
    write_dataset(
        "odd",
        pd.DataFrame({"key": odd}),
        {s: pd.DataFrame({"key": [f"{s}{i}" for i in range(3)]}) for s in ("train", "val", "test")},
        {},
        params={},
        stats={},
    )
    assert load_keys("odd") == odd


# ------------------------------------------------------- real processed data
@pytest.mark.data
@pytest.mark.parametrize("dataset", ["url", "words"])
def test_processed_dataset_integrity(dataset):
    if not splits.is_available(dataset):
        pytest.skip(f"{dataset} not prepared (run python -m lbf.data.prepare {dataset})")
    counts = verify(dataset)
    assert counts["keys"] > 100_000 and counts["train"] > counts["val"] > 0
