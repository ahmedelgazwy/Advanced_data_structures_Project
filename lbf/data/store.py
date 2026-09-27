"""Write a processed dataset (keys, negative splits, shifted sets) plus its manifest."""

from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from lbf.data.splits import SPLITS, data_dir, processed_dir, sha256_file, shifted_dir, verify


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Fixed line terminator so checksums match across operating systems.
    df.to_csv(path, index=False, lineterminator="\n", encoding="utf-8")


def write_dataset(
    dataset: str,
    keys: pd.DataFrame,
    negatives: Mapping[str, pd.DataFrame],
    shifted: Mapping[str, pd.DataFrame],
    params: Mapping[str, Any],
    stats: Mapping[str, Any],
) -> dict:
    """Write all files, record SHA-256 checksums, then run `verify`.

    Every frame must have a string column "key" first; extra columns (type,
    source, domain, ...) are kept for analysis.
    """
    if set(negatives) != set(SPLITS):
        raise ValueError(f"negatives must have exactly the splits {SPLITS}")
    for name, df in [("keys", keys), *negatives.items(), *shifted.items()]:
        if df.columns[0] != "key":
            raise ValueError(f"{name}: first column must be 'key'")

    pdir, sdir = processed_dir(dataset), shifted_dir(dataset)
    for folder in (pdir, sdir):
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("*.csv"):
            old.unlink()

    paths = {"keys": pdir / "keys.csv"}
    _write_csv(keys, paths["keys"])
    for split, df in negatives.items():
        paths[f"negatives_{split}"] = pdir / f"negatives_{split}.csv"
        _write_csv(df, paths[f"negatives_{split}"])
    for name, df in shifted.items():
        paths[f"shifted/{name}"] = sdir / f"{name}.csv"
        _write_csv(df, paths[f"shifted/{name}"])

    root = data_dir()
    frames = {"keys": keys, **{f"negatives_{s}": d for s, d in negatives.items()},
              **{f"shifted/{n}": d for n, d in shifted.items()}}
    manifest = {
        "dataset": dataset,
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "params": dict(params),
        "files": {
            path.relative_to(root).as_posix(): {"rows": int(len(frames[name])), "sha256": sha256_file(path)}
            for name, path in paths.items()
        },
        "stats": dict(stats),
    }
    (pdir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=_json_default), encoding="utf-8")
    verify(dataset)
    return manifest


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "item"):  # numpy scalars
        return obj.item()
    raise TypeError(f"not JSON serializable: {type(obj).__name__}")
