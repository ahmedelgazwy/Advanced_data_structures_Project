"""Loading processed datasets, with the split discipline enforced in code.

Layout (one folder per dataset):

    data/processed/<dataset>/keys.csv               all keys (every one is inserted)
    data/processed/<dataset>/negatives_train.csv    classifier training
    data/processed/<dataset>/negatives_val.csv      threshold / partition tuning
    data/processed/<dataset>/negatives_test.csv     final FPR measurement only
    data/processed/<dataset>/manifest.json          checksums, parameters, statistics
    data/shifted/<dataset>/<name>.csv               distribution-shift test sets

Test negatives and shifted sets can only be read inside a
`test_set_access(reason)` block. Each entry into that block is appended to
results/test_access.log, so any use of the test set outside the final
benchmark leaves a trace.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("train", "val", "test")


class TestSetAccessError(PermissionError):
    """Raised when test or shifted data is read outside `test_set_access`."""

    __test__ = False  # not a pytest test class


def data_dir() -> Path:
    return Path(os.environ.get("LBF_DATA_DIR", REPO_ROOT / "data"))


def processed_dir(dataset: str) -> Path:
    return data_dir() / "processed" / dataset


def shifted_dir(dataset: str) -> Path:
    return data_dir() / "shifted" / dataset


_access_reasons: list[str] = []


@contextmanager
def test_set_access(reason: str, log_path: Path | None = None) -> Iterator[None]:
    """Allow reading test/shifted data for the duration of the block."""
    if not reason.strip():
        raise ValueError("a reason is required to open the test set")
    log_path = log_path or Path(os.environ.get("LBF_ACCESS_LOG", REPO_ROOT / "results" / "test_access.log"))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(f"{_dt.datetime.now().isoformat(timespec='seconds')}\tpid={os.getpid()}\t{reason}\n")
    _access_reasons.append(reason)
    try:
        yield
    finally:
        _access_reasons.pop()


test_set_access.__test__ = False  # not a pytest test function


def _require_test_access(what: str) -> None:
    if not _access_reasons:
        raise TestSetAccessError(
            f"{what} is held out for the final benchmark; read it inside "
            "`with test_set_access(reason): ...` (thresholds and partitions must be tuned on train/val only)"
        )


def read_key_column(path: Path, columns: tuple[str, ...] = ("key",)) -> pd.DataFrame:
    # na_filter=False keeps literal strings such as "nan" or "null" as keys.
    return pd.read_csv(path, usecols=list(columns), dtype=str, keep_default_na=False, na_filter=False)


def load_keys(dataset: str) -> list[str]:
    return read_key_column(processed_dir(dataset) / "keys.csv")["key"].tolist()


def load_negatives(dataset: str, split: str) -> list[str]:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    if split == "test":
        _require_test_access(f"{dataset}/negatives_test")
    return read_key_column(processed_dir(dataset) / f"negatives_{split}.csv")["key"].tolist()


def list_shifted(dataset: str) -> list[str]:
    folder = shifted_dir(dataset)
    return sorted(p.stem for p in folder.glob("*.csv")) if folder.exists() else []


def load_shifted(dataset: str, name: str) -> list[str]:
    _require_test_access(f"{dataset}/shifted/{name}")
    return read_key_column(shifted_dir(dataset) / f"{name}.csv")["key"].tolist()


def load_manifest(dataset: str) -> dict:
    return json.loads((processed_dir(dataset) / "manifest.json").read_text(encoding="utf-8"))


def is_available(dataset: str) -> bool:
    return (processed_dir(dataset) / "manifest.json").exists()


# ---------------------------------------------------------------- integrity
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify(dataset: str) -> dict[str, int]:
    """Check checksums and that keys, splits and shifted sets are pairwise disjoint.

    Reads files directly (no access log entry): it only returns counts, never
    the test data itself. Raises AssertionError on any violation.
    """
    manifest = load_manifest(dataset)
    root = data_dir()
    for rel, meta in manifest["files"].items():
        digest = sha256_file(root / rel)
        assert digest == meta["sha256"], f"{rel}: checksum mismatch (file changed after preparation)"

    keys = set(read_key_column(processed_dir(dataset) / "keys.csv")["key"])
    sets = {"keys": keys}
    for split in SPLITS:
        sets[split] = set(read_key_column(processed_dir(dataset) / f"negatives_{split}.csv")["key"])
    for name in list_shifted(dataset):
        sets[f"shifted/{name}"] = set(read_key_column(shifted_dir(dataset) / f"{name}.csv")["key"])

    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            overlap = len(sets[a] & sets[b])
            assert overlap == 0, f"{dataset}: {a} and {b} share {overlap} entries"
    return {name: len(s) for name, s in sets.items()}
