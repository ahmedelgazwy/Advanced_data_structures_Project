"""The authors' C++ CLBF pipeline results as one table (Phase 5 reproduction).

    bash scripts/authors_clbf_docker.sh     # writes results/authors_clbf/
    python -m lbf.eval.authors              # prints the table, writes results/authors_clbf.csv

Each row joins a `result.json` (test FPR on the authors' 10,000 held-out negatives, query time)
with the filter's `info.json` (`model_size_kb`: bytes of the saved filter file / 1000, which for
PLBF and CLBF includes the XGBoost model in its UBJSON format) and, for CLBF, its `config.json`
(`d`: trees kept by the cascade).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from lbf.data.splits import REPO_ROOT

ROOT = REPO_ROOT / "results" / "authors_clbf"


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def load(root: Path = ROOT) -> pd.DataFrame:
    rows = []
    for result_path in sorted((root / "results").rglob("result.json")):
        result = _read(result_path)
        model_dir = root / result["bf_model_folder_path"]
        info = _read(model_dir / "info.json")
        config = _read(model_dir / "config.json")
        ml_info = _read(root / info["trained_ml_folder_path"] / "info.json") if "trained_ml_folder_path" in info else {}
        rows.append({
            "variant": info["model_type"],
            "max_depth": ml_info.get("max_depth", 0),
            "xgboost_kb": ml_info.get("model_size_kb", 0.0),
            "target_fpr": float(info["F"]),
            "lam": float(info.get("lambda", 1.0)),
            "memory_kb": float(info["model_size_kb"]),
            "trees": config.get("d", np.nan),
            "fpr": float(result["fpr"]),
            "fp_count": int(result["false_positives"]),
            "false_negatives": int(result["false_negatives"]),
            "n_eval": int(result["query_neg_num"]),
            "query_ns": 1e6 * float(result["test_time_ms"]) / int(result["query_num"]),
            "build_ms": float(info.get("model_construct_time_ms", np.nan)),
        })
    if not rows:
        raise FileNotFoundError(f"no results under {root}; run scripts/authors_clbf_docker.sh")
    return pd.DataFrame(rows).sort_values(["variant", "max_depth", "lam", "target_fpr"], ignore_index=True)


def main() -> None:
    df = load()
    out = REPO_ROOT / "results" / "authors_clbf.csv"
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print(f"\nwrote {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
