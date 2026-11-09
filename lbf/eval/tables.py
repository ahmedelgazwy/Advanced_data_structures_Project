"""Markdown tables for the report, from the benchmark CSVs.

    python -m lbf.eval.tables url          # development (held-out validation) tables
    python -m lbf.eval.tables url --final  # final benchmark: test frontier and distribution shift

Model choice per target is always by memory (known at build time), never by measured FPR.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from lbf.data.splits import REPO_ROOT

RESULTS = REPO_ROOT / "results"
NAMES = {"bloom": "Bloom filter", "lbf": "LBF", "sandwiched": "Sandwiched LBF", "plbf": "PLBF", "adabf": "Ada-BF",
         "clbf": "CLBF", "clbf_v2": "CLBF, revised optimizer"}


def _load(*names: str) -> pd.DataFrame:
    frames = [pd.read_csv(RESULTS / f"{n}.csv") for n in names if (RESULTS / f"{n}.csv").exists()]
    df = pd.concat(frames, ignore_index=True)
    df["lam"] = df["params"].map(lambda s: json.loads(s).get("lam", 1.0))
    df["model_config"] = df["model_config"].fillna("")
    df["model_format"] = df["model_format"].fillna("")
    df["trees"] = df["model_config"].map(lambda s: json.loads(s)["params"].get("n_estimators", 0) if s else 0)
    df["detail"] = df["details"].map(json.loads)
    return df


def best_per_target(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Per group and target: the configuration with the least mean memory, with its mean measured FPR."""
    g = df.groupby([*by, "model_config", "target_fpr"]).agg(
        kb=("memory_bytes", lambda x: x.mean() / 1000), fpr=("fpr", "mean"), fp=("fp_count", "sum"),
        n=("n_eval", "sum"), trees=("trees", "first"), fmt=("model_format", "first"), family=("model", "first"),
        depth=("detail", lambda d: np.mean([x.get("depth", np.nan) for x in d]))).reset_index()
    return g.loc[g.groupby([*by, "target_fpr"])["kb"].idxmin()]


def _cell(kb: float, fpr: float) -> str:
    return f"{kb:,.1f} ({fpr:.2%})"


def frontier_table(df: pd.DataFrame, eval_set: str, by: str = "variant", order=None) -> str:
    part = df[(df["eval_set"] == eval_set) & (df["lam"] == 1.0)]
    best = best_per_target(part, [by])
    targets = sorted(best["target_fpr"].unique())
    rows = order or list(dict.fromkeys(best[by]))
    lines = ["| | " + " | ".join(f"{t:.1%}" for t in targets) + " |", "|---" * (len(targets) + 1) + "|"]
    for r in rows:
        b = best[best[by] == r].set_index("target_fpr")
        if b.empty:
            continue
        cells = [_cell(b.loc[t, "kb"], b.loc[t, "fpr"]) if t in b.index else "" for t in targets]
        lines.append(f"| {NAMES.get(r, r)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _model_label(row: pd.Series) -> str:
    if not str(row["family"]).startswith("gbdt"):
        return f"{row['family']}, {row['fmt']}"
    if not np.isnan(row["depth"]):  # CLBF stores a depth-d prefix of its candidate model
        return f"d={row['depth']:.0f} of {int(row['trees'])} trees, {row['fmt']}"
    return f"{int(row['trees'])} trees, {row['fmt']}"


def bits_per_key_table(df: pd.DataFrame, eval_set: str) -> str:
    part = df[(df["eval_set"] == eval_set) & (df["lam"] == 1.0)]
    best = best_per_target(part, ["variant"])
    n_keys = int(part["n_keys"].iloc[0])
    targets = sorted(best["target_fpr"].unique())
    lines = ["| | " + " | ".join(f"{t:.1%}" for t in targets) + " |", "|---" * (len(targets) + 1) + "|"]
    for v in [v for v in NAMES if v in set(best["variant"])]:
        b = best[best["variant"] == v].set_index("target_fpr")
        lines.append(f"| {NAMES[v]} | " + " | ".join(f"{8000 * b.loc[t, 'kb'] / n_keys:.2f}" for t in targets) + " |")
    return "\n".join(lines)


def chosen_models_table(df: pd.DataFrame, eval_set: str) -> str:
    part = df[(df["eval_set"] == eval_set) & (df["lam"] == 1.0) & (df["variant"] != "bloom")]
    best = best_per_target(part, ["variant"])
    targets = sorted(best["target_fpr"].unique())
    lines = ["| | " + " | ".join(f"{t:.1%}" for t in targets) + " |", "|---" * (len(targets) + 1) + "|"]
    for v in [v for v in NAMES if v in set(best["variant"])]:
        b = best[best["variant"] == v].set_index("target_fpr")
        lines.append(f"| {NAMES.get(v, v)} | " + " | ".join(_model_label(b.loc[t]) for t in targets) + " |")
    return "\n".join(lines)


def idea1_table(dataset: str) -> str:
    """CLBF memory per model format at each target (held-out validation, lambda = 1)."""
    df = _load(f"clbf_{dataset}_dev", f"idea1_{dataset}_dev")
    part = df[(df["variant"] == "clbf") & (df["eval_set"] == "val_holdout") & (df["lam"] == 1.0)]
    g = part.groupby(["model_format", "target_fpr"]).agg(
        kb=("memory_bytes", lambda x: x.mean() / 1000), fpr=("fpr", "mean"),
        trees=("detail", lambda d: np.mean([x["depth"] for x in d])),
        chosen=("detail", lambda d: ", ".join(sorted({x.get("model_format") or "" for x in d})))).reset_index()
    targets = sorted(g["target_fpr"].unique())
    lines = ["| CLBF model format | " + " | ".join(f"{t:.1%}" for t in targets) + " |",
             "|---" * (len(targets) + 1) + "|"]
    for fmt in ["native", "compact", "q32", "q16", "q8", "auto"]:
        b = g[g["model_format"] == fmt].set_index("target_fpr")
        if b.empty:
            continue
        cells = [f"{_cell(b.loc[t, 'kb'], b.loc[t, 'fpr'])}, d={b.loc[t, 'trees']:.0f}" for t in targets]
        lines.append(f"| {fmt} | " + " | ".join(cells) + " |")
    auto = part[part["model_format"] == "auto"]
    if not auto.empty:
        picks = auto.groupby("target_fpr")["detail"].agg(
            lambda d: "; ".join(sorted({x.get("model_format") if x.get("model_format") != "mixed"
                                        else "mixed " + "/".join(x.get("tree_formats", [])) for x in d})))
        lines.append("")
        lines.append("Formats chosen by `auto`: " + ", ".join(f"{t:.1%}: {p}" for t, p in picks.items()))
    return "\n".join(lines)


def single_model_format_table(dataset: str, variant: str = "plbf") -> str:
    df = _load(f"lbf_{dataset}_dev", f"idea1_{dataset}_dev")
    part = df[(df["variant"] == variant) & (df["eval_set"] == "val_holdout") & df["trees"].isin([13, 56])]
    return frontier_table(part, "val_holdout", by="model_format",
                          order=["native", "compact", "q32", "q16", "q8"])


def shift_table(df: pd.DataFrame, target: float = 0.01) -> str:
    """Measured FPR (and ratio to the test FPR) on every eval set, for each variant's chosen model at `target`."""
    lam1 = df[df["lam"] == 1.0]
    chosen = best_per_target(lam1[lam1["eval_set"] == "test"], ["variant"])
    chosen = chosen[np.isclose(chosen["target_fpr"].astype(float), target)][["variant", "model_config"]]
    at = lam1[np.isclose(lam1["target_fpr"].astype(float), target)].merge(chosen, on=["variant", "model_config"])
    g = at.groupby(["variant", "eval_set"])[["fp_count", "n_eval"]].sum()
    g["fpr"] = g["fp_count"] / g["n_eval"]
    sets = sorted({s for _, s in g.index}, key=lambda s: (s != "test", s))
    lines = ["| | " + " | ".join(sets) + " |", "|---" * (len(sets) + 1) + "|"]
    for v in [v for v in NAMES if v in {x for x, _ in g.index}]:
        test = g.loc[(v, "test"), "fpr"]
        cells = []
        for s in sets:
            f = g.loc[(v, s), "fpr"]
            cells.append(f"{f:.2%}" if s == "test" else f"{f:.2%} ({f / test:.1f}x)" if test else f"{f:.2%}")
        lines.append(f"| {NAMES[v]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ------------------------------------------------------------------ idea 1, round 2
ABLATIONS = [  # (label, params that identify the run); "full" is the plain q8 CLBF
    ("full CLBF (q8)", {}),
    ("no branch exits", {"branches": False}),
    ("no trunk filters", {"trunks": False}),
    ("one final region", {"regions": 1}),
    ("forced depth 1", {"fixed_depth": 1}),
    ("forced depth 280 (whole model)", {"fixed_depth": 280}),
    ("reference objective (no fixed costs)", {"fixed_costs": False}),
]
_ABLATION_KEYS = {"branches", "trunks", "regions", "fixed_depth", "allow_bloom", "fixed_costs"}


def _ablation_label(params: dict) -> str | None:
    keys = _ABLATION_KEYS & set(params)
    for label, match in ABLATIONS:
        if set(match) == keys - {"allow_bloom"} and all(params.get(k) == v for k, v in match.items()):
            return label
    return None


def _clbf_rows(name: str, eval_set: str) -> pd.DataFrame:
    df = _load(name)
    df = df[(df["variant"] == "clbf") & (df["eval_set"] == eval_set)].copy()
    params = df["params"].map(json.loads)
    df["ablation"] = params.map(_ablation_label)
    df["planned"] = df["detail"].map(lambda x: x.get("planned_bits", np.nan) / 8)
    df["depth"] = df["detail"].map(lambda x: x.get("depth", np.nan))
    df["trees_per_negative"] = df["detail"].map(lambda x: x.get("expected_trees", np.nan))
    return df


def round2_format_table(dataset: str, name: str, eval_set: str) -> str:
    """CLBF per storage format at lambda = 1: KB (measured FPR), depth, and built-vs-planned gap."""
    df = _clbf_rows(name, eval_set)
    plain = df[(df["lam"] == 1.0) & (df["params"].map(lambda s: not (_ABLATION_KEYS & set(json.loads(s)))))]
    g = plain.groupby(["model_format", "target_fpr"]).agg(
        kb=("memory_bytes", lambda x: x.mean() / 1000), fpr=("fpr", "mean"), depth=("depth", "mean"),
        gap=("memory_bytes", "mean"), planned=("planned", "mean")).reset_index()
    g["gap"] = (g["gap"] - g["planned"]) / g["gap"]
    targets = sorted(g["target_fpr"].unique())
    lines = ["| CLBF model format | " + " | ".join(f"{t:.1%}" for t in targets) + " |",
             "|---" * (len(targets) + 1) + "|"]
    for fmt in ["native", "compact", "quantized", "q32", "q16", "q8", "auto"]:
        b = g[g["model_format"] == fmt].set_index("target_fpr")
        if b.empty:
            continue
        cells = [f"{_cell(b.loc[t, 'kb'], b.loc[t, 'fpr'])}, d={b.loc[t, 'depth']:.0f}, {b.loc[t, 'gap']:+.1%} vs plan"
                 for t in targets]
        lines.append(f"| {fmt} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def round2_ablation_table(dataset: str) -> str:
    """Ablation on the q8 CLBF (development data): KB and change vs the full CLBF."""
    df = _clbf_rows(f"idea1_round2_{dataset}_dev", "val_holdout")
    df = df[(df["lam"] == 1.0) & (df["model_format"] == "q8") & df["ablation"].notna()]
    g = df.groupby(["ablation", "target_fpr"]).agg(kb=("memory_bytes", lambda x: x.mean() / 1000),
                                                   depth=("depth", "mean")).reset_index()
    full = g[g["ablation"] == "full CLBF (q8)"].set_index("target_fpr")["kb"]
    targets = sorted(g["target_fpr"].unique())
    lines = ["| Variant (q8 trees) | " + " | ".join(f"{t:.1%}" for t in targets) + " |",
             "|---" * (len(targets) + 1) + "|"]
    for label, _ in ABLATIONS:
        b = g[g["ablation"] == label].set_index("target_fpr")
        if b.empty:
            continue
        cells = [f"{b.loc[t, 'kb']:,.1f} ({b.loc[t, 'kb'] / full.loc[t] - 1:+.1%}), d={b.loc[t, 'depth']:.0f}"
                 if t in b.index else "" for t in targets]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def round2_lambda_table(name: str, eval_set: str) -> str:
    """lambda sweep at 0.1%: memory vs trees evaluated per negative query."""
    df = _clbf_rows(name, eval_set)
    df = df[np.isclose(df["target_fpr"].astype(float), 0.001) & df["params"].map(
        lambda s: not (_ABLATION_KEYS & set(json.loads(s))))]
    g = df.groupby(["model_format", "lam"]).agg(kb=("memory_bytes", lambda x: x.mean() / 1000),
                                                trees=("trees_per_negative", "mean"), depth=("depth", "mean"),
                                                reject_ns=("mean_reject_ns", "mean")).reset_index()
    lines = ["| Format | lambda | KB | trees per negative | depth | mean reject (ns) |", "|---|---|---|---|---|---|"]
    for _, r in g.sort_values(["model_format", "lam"]).iterrows():
        lines.append(f"| {r['model_format']} | {r['lam']:g} | {r['kb']:,.1f} | {r['trees']:.2f} | {r['depth']:.0f} | "
                     f"{r['reject_ns']:,.0f} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=["url", "words"])
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--round2", action="store_true", help="idea 1, round 2 (revised CLBF optimizer)")
    args = parser.parse_args()
    d = args.dataset
    if args.round2:
        dev = f"idea1_round2_{d}_dev"
        print("## Round 2, development: CLBF by storage format\n\n" + round2_format_table(d, dev, "val_holdout"))
        if (RESULTS / f"idea1_{d}_dev.csv").exists():
            print("\n## Round 1 (reference objective), development, for comparison\n\n" + idea1_table(d))
        print("\n## Round 2, development: ablation\n\n" + round2_ablation_table(d))
        print("\n## Round 2, development: lambda sweep at 0.1%\n\n" + round2_lambda_table(dev, "val_holdout"))
        final = f"final_clbf_v2_{d}"
        if (RESULTS / f"{final}.csv").exists():
            print("\n## Round 2, test: CLBF by storage format\n\n" + round2_format_table(d, final, "test"))
            print("\n## Round 2, test: lambda sweep at 0.1%\n\n" + round2_lambda_table(final, "test"))
            both = _load(f"final_{d}", final)
            both = both[both["model"].str.startswith("gbdt") | (both["variant"] == "bloom")]
            both.loc[both["experiment"] == final, "variant"] = "clbf_v2"
            print("\n## Test frontier, GBDT only, with the revised CLBF\n\n"
                  + frontier_table(both, "test", order=[*NAMES, "clbf_v2"]))
        return
    if args.final:
        df = _load(f"final_{d}")
        print("## Test frontier: KB (measured FPR)\n\n" + frontier_table(df, "test", order=list(NAMES)))
        print("\n## Chosen models\n\n" + chosen_models_table(df, "test"))
        gbdt = df[df["model"].str.startswith("gbdt") | (df["variant"] == "bloom")]
        print("\n## Test frontier, GBDT models only (like for like with CLBF): KB (measured FPR)\n\n"
              + frontier_table(gbdt, "test", order=list(NAMES)))
        print("\n## Bits per key at each target (all models)\n\n" + bits_per_key_table(df, "test"))
        for t in (0.001, 0.01):
            print(f"\n## FPR under shift at target {t:.1%} (ratio to test)\n\n" + shift_table(df, t))
        return
    df = _load(f"lbf_{d}_dev", f"clbf_{d}_dev")
    for fmt in ["compact", "native"]:
        part = df[(df["model_format"] == fmt) | (df["variant"] == "bloom")]
        print(f"## Dev frontier, {fmt} models: KB (measured FPR)\n\n"
              + frontier_table(part, "val_holdout", order=list(NAMES)) + "\n")
    print("## Chosen models (compact)\n\n" + chosen_models_table(df[df["model_format"] == "compact"], "val_holdout"))
    if (RESULTS / f"idea1_{d}_dev.csv").exists():
        print("\n## Idea 1: CLBF by model format\n\n" + idea1_table(d))
        print("\n## Idea 1: PLBF (13/56 trees) by model format\n\n" + single_model_format_table(d))
        print("\n## Idea 1: Ada-BF (13/56 trees) by model format\n\n" + single_model_format_table(d, "adabf"))


if __name__ == "__main__":
    main()
