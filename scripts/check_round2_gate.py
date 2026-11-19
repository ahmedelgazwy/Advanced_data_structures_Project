"""Gate for the round-2 final CLBF run, from DEVELOPMENT results only (never test data).

    python scripts/check_round2_gate.py url      # exit 0: run final_clbf_v2_url; exit 1: don't

Passes when, in results/idea1_round2_<dataset>_dev.csv:
1. no row has a false negative;
2. every non-ablation CLBF at lambda = 1 is built within 1% of its planned memory
   (the point of the fixed-cost fix);
3. `auto` is never more than 0.3% above the best single storage format at any target
   (it considers every single format as a candidate, so it should never lose).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ABLATION_KEYS = {"branches", "trunks", "regions", "fixed_depth", "allow_bloom", "fixed_costs"}


def main(dataset: str) -> int:
    path = Path(__file__).resolve().parents[1] / "results" / f"idea1_round2_{dataset}_dev.csv"
    d = pd.read_csv(path)
    params = d["params"].map(json.loads)
    plain = d[params.map(lambda p: not (ABLATION_KEYS & set(p)) and p.get("lam", 1.0) == 1.0)].copy()
    plain["planned"] = plain["details"].map(lambda s: json.loads(s)["planned_bits"] / 8)
    plain["gap"] = (plain["memory_bytes"] - plain["planned"]) / plain["memory_bytes"]
    failures = []
    if int(d["false_negatives"].sum()):
        failures.append("false negatives found")
    if plain["gap"].abs().max() > 0.01:
        failures.append(f"built vs planned memory differs by up to {plain['gap'].abs().max():.2%}")
    mem = plain.groupby(["target_fpr", "model_format"])["memory_bytes"].mean().unstack()
    best_single = mem.drop(columns=["auto"]).min(axis=1)
    worse = mem["auto"] > best_single * 1.003
    if worse.any():
        failures.append(f"auto above the best single format at targets {list(mem.index[worse])}")
    print(f"[gate {dataset}] mean memory (bytes) by target and format:\n{mem.round(0).to_string()}")
    print(f"[gate {dataset}] max |built - planned| / built = {plain['gap'].abs().max():.3%}")
    if failures:
        print(f"[gate {dataset}] FAILED: " + "; ".join(failures))
        return 1
    print(f"[gate {dataset}] passed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
