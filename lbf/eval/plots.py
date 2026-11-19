"""Figures for the report.

    python -m lbf.eval.plots          # writes report/figures/*.png from results/ and the data manifests

Style: light surface, hairline solid grid, 2px lines, 8px markers with a
surface ring, categorical colors assigned in a fixed order (validated for
colour-vision deficiency), text in ink colours rather than series colours.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lbf.data.splits import REPO_ROOT, load_manifest  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
FIG_DIR = REPO_ROOT / "report" / "figures"
DATASET_LABEL = {"url": "Malicious URLs", "words": "English words"}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.edgecolor": AXIS,
            "axes.linewidth": 1,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 1,
            "grid.linestyle": "-",
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelcolor": INK_2,
            "ytick.labelcolor": INK_2,
            "lines.linewidth": 2,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
            "lines.markersize": 8,
            "legend.frameon": False,
            "legend.labelcolor": INK_2,
        }
    )


def _marker(color: str) -> dict:
    """Series-coloured 8px marker with a 2px surface ring."""
    return {"marker": "o", "markersize": 8, "markerfacecolor": color, "markeredgecolor": SURFACE, "markeredgewidth": 2}


def _save(fig: plt.Figure, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def _fmt_pct(x: float, _pos=None) -> str:
    return f"{x * 100:g}%"


def bloom_frontier(results: dict[str, Path]) -> Path:
    """Memory vs measured test FPR of the classic filter, with the 1.44·log2(1/ε) bound."""
    apply_style()
    fig, axes = plt.subplots(1, len(results), figsize=(5.2 * len(results), 3.8), squeeze=False)
    for ax, (dataset, path) in zip(axes[0], results.items()):
        df = pd.read_csv(path)
        df = df[df["eval_set"] == "test"]
        g = df.groupby("target_fpr").agg(
            fpr=("fpr", "mean"), fpr_sd=("fpr", "std"), mem=("memory_bytes", "mean"), n=("n_keys", "first")
        )
        g["kb"] = g["mem"] / 1000
        n_keys = int(g["n"].iloc[0])
        eps = np.geomspace(g["fpr"].min() * 0.8, g["fpr"].max() * 1.25, 100)
        ax.plot(eps, n_keys * 1.44 * np.log2(1 / eps) / 8 / 1000, color=MUTED, linewidth=4, alpha=0.5,
                label="Bound: 1.44·log2(1/ε) bits per key")
        ax.errorbar(g["fpr"], g["kb"], xerr=g["fpr_sd"], fmt="none", ecolor=SERIES[0], elinewidth=1)
        ax.plot(g["fpr"], g["kb"], color=SERIES[0], label="Measured, mean of 5 seeds", **_marker(SERIES[0]))
        for fpr, kb in zip(g["fpr"], g["kb"]):
            ax.annotate(f"{kb:,.0f} KB", (fpr, kb), textcoords="offset points", xytext=(7, 5), fontsize=8, color=INK_2)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_fmt_pct))
        ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
        ax.set_xlabel("False-positive rate on test negatives (log scale)")
        ax.set_ylabel("Total memory (KB, serialized)")
        ax.set_ylim(0, g["kb"].max() * 1.15)
        ax.set_title(f"{dataset}: {n_keys:,} keys")
        ax.legend(loc="upper right", fontsize=8)
    fig.suptitle("Classic Bloom filter: the memory–FPR frontier every learned filter must beat",
                 x=0.01, ha="left", fontsize=12, fontweight="semibold", color=INK)
    fig.tight_layout()
    return _save(fig, "phase1_bloom_frontier.png")


def bloom_shift_invariance(path: Path, dataset_label: str) -> Path:
    """Measured / target FPR per evaluation set, pooled over seeds with a 95% Wilson interval."""
    from lbf.eval.metrics import wilson_interval

    apply_style()
    df = pd.read_csv(path)
    g = df.groupby(["eval_set", "target_fpr"])[["fp_count", "n_eval"]].sum().reset_index()
    ci = [wilson_interval(int(fp), int(n)) for fp, n in zip(g["fp_count"], g["n_eval"])]
    g["ratio"] = g["fp_count"] / g["n_eval"] / g["target_fpr"]
    g["lo"] = g["ratio"] - np.array([c[0] for c in ci]) / g["target_fpr"]
    g["hi"] = np.array([c[1] for c in ci]) / g["target_fpr"] - g["ratio"]
    sets = sorted(g["eval_set"].unique(), key=lambda s: (s != "test", s))
    fig, ax = plt.subplots(figsize=(6.8, 3.5))
    targets = sorted(g["target_fpr"].unique())
    x = np.arange(len(targets))
    width = min(0.8 / len(sets), 0.2)
    for i, s in enumerate(sets):
        part = g[g["eval_set"] == s].set_index("target_fpr").loc[targets]
        xs = x + (i - (len(sets) - 1) / 2) * width
        ax.bar(xs, part["ratio"], width=width - 0.02, color=SERIES[i], label=s.replace("shift:", "shift: "))
        ax.errorbar(xs, part["ratio"], yerr=[part["lo"], part["hi"]], fmt="none", ecolor=INK_2, elinewidth=1)
    ax.axhline(1.0, color=INK_2, linewidth=1)
    ax.set_xticks(x, [_fmt_pct(t) for t in targets])
    ax.set_xlabel("Target FPR")
    ax.set_ylabel("Measured FPR / target")
    ax.set_ylim(0.7, 1.3)
    ax.legend(ncol=2, fontsize=8, loc="upper left")
    ax.set_title(f"{dataset_label}: classic Bloom filter FPR on test vs shifted negatives\n"
                 "(5 seeds pooled; bars = 95% Wilson interval)", fontsize=10)
    fig.tight_layout()
    return _save(fig, f"phase1_bloom_shift_{Path(path).stem}.png")


def url_artifacts(dataset: str = "url") -> Path:
    """Share of URLs with a scheme / https / www host, per set: the label-correlated artifacts."""
    apply_style()
    stats = load_manifest(dataset)["stats"]
    sets = [
        ("Keys (malicious)", stats["profile_keys"]),
        ("Negatives (benign)", stats["profile_negatives"]),
        ("Shift: unseen domains", stats["profile_shift_unseen_domains"]),
        ("Shift: top sites (Tranco)", stats["profile_shift_top_sites"]),
        ("Shift: PhiUSIIL 2024", stats["profile_shift_phiusiil_2024"]),
    ]
    features = [("frac_with_scheme", "Has a scheme (http:// …)"), ("frac_www_host", "Host starts with www."),
                ("frac_https", "Uses https://")]
    fig, axes = plt.subplots(1, len(features), figsize=(12, 3.2), sharey=True)
    y = np.arange(len(sets))[::-1]
    for ax, (feat, label) in zip(axes, features):
        vals = [s[feat] for _, s in sets]
        ax.barh(y, vals, height=0.55, color=SERIES[0])
        for yi, v in zip(y, vals):
            ax.text(v + 0.02, yi, f"{v:.0%}", va="center", fontsize=8, color=INK_2)
        ax.set_xlim(0, 1.15)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.grid(axis="y", visible=False)
        ax.set_title(label, fontsize=10)
    axes[0].set_yticks(y, [name for name, _ in sets])
    fig.suptitle("URL dataset: surface features that differ between keys, negatives and shift sets",
                 x=0.01, ha="left", fontsize=12, fontweight="semibold", color=INK)
    fig.tight_layout()
    return _save(fig, "phase2_url_artifacts.png")


def model_quality(path: Path) -> Path:
    """Classifier validation quality and latency per serialized byte (Phase 3 pilot)."""
    apply_style()
    df = pd.read_csv(path)
    df = df[(df["threshold"] == 0.5) & (df["pruning_fraction"] == 0)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for i, family in enumerate(df["family"].unique()):
        for fmt, linestyle in [("native", "-"), ("compact", "--")]:
            part = df[(df["family"] == family) & (df["format"] == fmt)].sort_values("serialized_bytes")
            kb = part["serialized_bytes"] / 1000
            quality = (part["key_recall"] + 1 - part["validation_classifier_fpr"]) / 2
            values = [quality, part["validation_classifier_fpr"], part["batch_query_ns"] / 1000]
            for ax, ys in zip(axes, values):
                ax.plot(kb, ys, color=SERIES[i], linestyle=linestyle,
                        label=f"{family}: {fmt}", **_marker(SERIES[i]))
    labels = ["Balanced accuracy at score ≥ 0.5", "Validation classifier FPR at score ≥ 0.5",
              "Batched NumPy / LightGBM latency (µs/query)"]
    for ax, label in zip(axes, labels):
        ax.set_xscale("log")
        ax.set_xlabel("Serialized model KB (log scale)")
        ax.set_ylabel(label)
    axes[0].set_ylim(0.4, 1)
    axes[0].legend(fontsize=7, ncol=2)
    fig.suptitle("Phase 3 CPU pilot: train/validation only, seed 0; three neural epochs",
                 x=0.01, ha="left", fontsize=12, fontweight="semibold")
    fig.tight_layout()
    return _save(fig, "phase3_model_quality.png")


VARIANT_STYLE = {  # fixed colour + marker per variant (identity never depends on rank)
    "lbf": (SERIES[0], "o", "Basic LBF"),
    "sandwiched": (SERIES[1], "s", "Sandwiched LBF"),
    "plbf": (SERIES[2], "D", "PLBF"),
    "adabf": (SERIES[3], "^", "Ada-BF"),
    "clbf": (SERIES[4], "v", "CLBF"),
}


FORMAT_STYLE = {  # model storage formats (idea 1), fixed colour + marker each
    "native": (SERIES[1], "s", "native model"),
    "compact": (SERIES[0], "o", "compact model"),
    "q32": (SERIES[2], "D", "q32 model"),
    "q16": (SERIES[3], "^", "q16 model"),
    "q8": (SERIES[4], "v", "q8 model"),
    "auto": (SERIES[6], "P", "per-tree formats (idea 1)"),
}


def _learned_results(paths: list[Path], eval_set: str = "val_holdout") -> pd.DataFrame:
    import json

    df = pd.concat([pd.read_csv(p) for p in paths if p.exists()], ignore_index=True)
    df = df[df["eval_set"] == eval_set].copy()
    params = df["params"].map(json.loads)
    df["lam"] = params.map(lambda p: p.get("lam", 1.0))
    df["trees"] = df["model_config"].fillna("").map(
        lambda s: json.loads(s)["params"]["n_estimators"] if s else 0)
    return df[df["lam"] == 1.0]


def learned_frontier(paths: list[Path], dataset: str = "url") -> Path:
    """Memory vs measured FPR per variant, compact vs native models (best model size per target)."""
    apply_style()
    df = _learned_results(paths)
    mean = df.groupby(["variant", "model_format", "trees", "target_fpr"], dropna=False).agg(
        kb=("memory_bytes", lambda x: x.mean() / 1000), fpr=("fpr", "mean")).reset_index()
    bloom = mean[mean["variant"] == "bloom"].sort_values("target_fpr")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, fmt in zip(axes, ["compact", "native"]):
        ax.plot(bloom["fpr"], bloom["kb"], color=MUTED, linewidth=2, label="Classic Bloom filter",
                marker="o", markersize=6, markerfacecolor=MUTED, markeredgecolor=SURFACE, markeredgewidth=2)
        part = mean[mean["model_format"] == fmt]
        for variant, (color, marker, label) in VARIANT_STYLE.items():
            v = part[part["variant"] == variant]
            if v.empty:
                continue
            best = v.loc[v.groupby("target_fpr")["kb"].idxmin()].sort_values("target_fpr")
            ax.plot(best["fpr"], best["kb"], color=color, label=label,
                    **{**_marker(color), "marker": marker})
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_fmt_pct))
        ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
        ax.set_xlabel("Measured FPR on held-out validation negatives (log scale)")
        ax.set_title(f"{fmt.capitalize()} model format")
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Total memory, model + filters (KB)")
    axes[1].legend(fontsize=8, loc="upper right")
    fig.suptitle(f"{DATASET_LABEL[dataset]}: learned filters vs the classic Bloom filter "
                 "(GBDT, best size per target, 3 seeds)", x=0.01, ha="left", fontsize=12, fontweight="semibold")
    fig.tight_layout()
    return _save(fig, f"phase4_{dataset}_frontier.png")


def model_format_effect(paths: list[Path], target: float = 0.01, dataset: str = "url") -> Path:
    """Memory at one target FPR vs model size, compact vs native, one panel per variant."""
    apply_style()
    df = _learned_results(paths)
    df = df[np.isclose(df["target_fpr"].astype(float), target)]
    bloom_kb = df[df["variant"] == "bloom"]["memory_bytes"].mean() / 1000
    variants = [v for v in VARIANT_STYLE if v in set(df["variant"]) and v != "clbf"]  # clbf picks its own depth
    fig, axes = plt.subplots(1, len(variants), figsize=(3.3 * len(variants), 3.6), sharey=True, squeeze=False)
    for ax, variant in zip(axes[0], variants):
        v = df[df["variant"] == variant]
        for fmt in ["compact", "native"]:
            color, marker, _ = FORMAT_STYLE[fmt]
            g = v[v["model_format"] == fmt].groupby("trees")["memory_bytes"].mean().sort_index() / 1000
            ax.plot(g.index, g.values, color=color, label=fmt, **{**_marker(color), "marker": marker})
        ax.axhline(bloom_kb, color=MUTED, linewidth=1.5)
        ax.text(2, bloom_kb * 1.03, f"classic BF {bloom_kb:,.0f} KB", fontsize=7.5, color=INK_2)
        ax.set_xscale("log")
        ax.set_xticks([2, 13, 56, 280], ["2", "13", "56", "280"])
        ax.set_xlabel("GBDT trees")
        ax.set_title(VARIANT_STYLE[variant][2], fontsize=10)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(  # label 200, 300, 500 between decades
            lambda y, _p: f"{y:,.0f}" if f"{y:.0e}"[0] in "235" else ""))
    axes[0][0].set_ylabel(f"Total memory at {target:.0%} target FPR (KB, log)")
    axes[0][0].legend(fontsize=8, loc="upper left")
    fig.suptitle(f"{DATASET_LABEL[dataset]}: the model's storage format decides whether a learned filter beats "
                 "the classic one", x=0.01, ha="left", fontsize=12, fontweight="semibold")
    fig.tight_layout()
    return _save(fig, f"phase4_{dataset}_model_format.png")


def clbf_tradeoff(path: Path, target: float = 0.001, dataset: str = "url",
                  formats: tuple[str, ...] = ("compact", "native"), eval_set: str = "val_holdout",
                  name: str | None = None) -> Path:
    """CLBF lambda sweep: memory vs expected trees evaluated per negative query (reject cost)."""
    import json

    from lbf.eval.tables import _ABLATION_KEYS

    apply_style()
    df = pd.read_csv(path)
    df = df[(df["eval_set"] == eval_set) & np.isclose(df["target_fpr"].astype(float), target)].copy()
    df = df[df["params"].map(lambda s: not (_ABLATION_KEYS & set(json.loads(s))))]  # ablation runs are separate
    df["lam"] = df["params"].map(lambda s: json.loads(s).get("lam", 1.0))
    df["trees"] = df["details"].map(lambda s: json.loads(s).get("expected_trees", np.nan))
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    for i, fmt in enumerate(formats):  # labels above the first series' points, below the second's
        part = df[df["model_format"] == fmt].groupby("lam").agg(kb=("memory_bytes", lambda x: x.mean() / 1000),
                                                                trees=("trees", "mean")).reset_index()
        part = part.sort_values("trees")
        color, marker, fmt_label = FORMAT_STYLE[fmt]
        single = len(part) == 1  # one λ only: name it in the legend instead of labelling the point
        label = f"CLBF, {fmt_label}" + (f" (λ = {part['lam'].iloc[0]:g})" if single else "")
        ax.plot(part["trees"], part["kb"], color=color, label=label, **{**_marker(color), "marker": marker})
        if single:
            continue
        # λ values that give the same plan share one label
        part["key"] = list(zip(part["trees"].round(3), part["kb"].round(1)))
        for (x, y), grp in part.groupby("key", sort=False):
            label = "λ=" + ", ".join(f"{v:g}" for v in sorted(grp["lam"]))
            ax.annotate(label, (x, y), textcoords="offset points", xytext=(6, -12 if i % 2 else 6),
                        fontsize=7.5, color=INK_2)
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xlim(-0.01, max(20, 1.5 * df["trees"].max()))
    ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:g}"))
    ax.set_xlabel("Expected trees evaluated per negative query (reject cost, symlog scale)")
    ax.set_ylabel(f"Total memory at {target:.1%} target FPR (KB)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    kb_max = df.groupby(["model_format", "lam"])["memory_bytes"].mean().max() / 1000
    ax.set_ylim(0, kb_max * 1.15)  # headroom so the top point's label clears the frame
    ax.legend(fontsize=8, loc="lower left")
    ax.set_title(f"{DATASET_LABEL[dataset]} CLBF: trading memory for faster rejection (λ sweep, 280-tree GBDT)")
    fig.tight_layout()
    if name is None:
        name = "phase4_clbf_lambda.png" if dataset == "url" else f"clbf_lambda_{dataset}.png"
        if tuple(formats) != ("compact", "native"):  # e.g. the idea-1 sweep must not overwrite the Phase 4 figure
            name = f"clbf_lambda_{dataset}_{'_'.join(formats)}.png"
    return _save(fig, name)


ABLATION_ORDER = ["one final region", "forced depth 280 (whole model)", "forced depth 1", "no branch exits",
                  "no trunk filters", "reference objective (no fixed costs)"]


def round2_ablation(paths: dict[str, Path], targets: tuple[float, ...] = (0.001, 0.01, 0.05)) -> Path:
    """Idea 1, round 2: extra memory of each CLBF ablation vs the full CLBF (q8 trees, development data)."""
    import json

    from lbf.eval.tables import _ablation_label

    apply_style()
    fig, axes = plt.subplots(1, len(paths), figsize=(6.2 * len(paths), 4.0), sharey=True, squeeze=False)
    for ax, (dataset, path) in zip(axes[0], paths.items()):
        df = pd.read_csv(path)
        params = df["params"].map(json.loads)
        df = df[(df["model_format"] == "q8") & (params.map(lambda p: p.get("lam", 1.0)) == 1.0)].copy()
        df["ablation"] = params.map(_ablation_label)
        kb = df.groupby(["ablation", "target_fpr"])["memory_bytes"].mean().unstack()
        extra = (kb.div(kb.loc["full CLBF (q8)"], axis=1) - 1) * 100
        rows = [r for r in ABLATION_ORDER if r in extra.index]
        y = np.arange(len(rows))
        height = 0.8 / len(targets)
        flat = extra.loc[rows, list(targets)].abs().max(axis=1) < 0.05  # no effect at any target
        for i, t in enumerate(targets):
            vals = extra.loc[rows, t].to_numpy()
            ys = y + (i - (len(targets) - 1) / 2) * height
            ax.barh(ys, vals, height=height - 0.03, color=SERIES[i], label=f"{t:.1%} target")
            for yy, v, none in zip(ys, vals, flat):
                if not none:
                    ax.annotate(f"{v:+.1f}%", (max(v, 0), yy), xytext=(3, 0), textcoords="offset points",
                                va="center", fontsize=7, color=INK_2)
        for yy, none in zip(y, flat):
            if none:
                ax.annotate("no change at any target", (0, yy), xytext=(5, 0), textcoords="offset points",
                            va="center", fontsize=7.5, color=INK_2)
        ax.axvline(0, color=INK_2, linewidth=1)
        ax.set_yticks(y, rows, fontsize=8.5)
        ax.set_xlim(-2, max(15.0, float(np.nanmax(extra.loc[rows, list(targets)].to_numpy())) * 1.18))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p: f"{v:g}%"))
        ax.set_xlabel("Extra total memory vs the full CLBF")
        ax.set_title(DATASET_LABEL[dataset], fontsize=10)
        ax.grid(axis="y", visible=False)
    axes[0][0].invert_yaxis()  # once: the panels share their y axis
    axes[0][0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Which CLBF components save memory? Ablation with q8 trees (validation, 3 seeds, λ = 1)",
                 x=0.01, ha="left", fontsize=12, fontweight="semibold")
    fig.tight_layout()
    return _save(fig, "round2_clbf_ablation.png")


def _best_per_target(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Per group and target, the model configuration with the least mean memory (known at build time)."""
    mean = df.groupby([*by, "model_config", "target_fpr"], dropna=False).agg(
        memory_bytes=("memory_bytes", "mean"), fpr=("fpr", "mean")).reset_index()
    return mean.loc[mean.groupby([*by, "target_fpr"], dropna=False)["memory_bytes"].idxmin()]


def idea1_formats(dev_paths: list[Path], idea1_path: Path, dataset: str = "url") -> Path:
    """Idea 1: memory of each model storage format relative to the compact format, CLBF and PLBF."""
    apply_style()
    df = _learned_results([*dev_paths, idea1_path])
    panels = [("clbf", "CLBF, 280-tree GBDT (the cascade keeps a prefix)", None),
              ("plbf", "PLBF, best of the 13- and 56-tree GBDTs", {13, 56})]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, (variant, title, trees) in zip(axes, panels):
        part = df[df["variant"] == variant]
        if trees:
            part = part[part["trees"].isin(trees)]
        best = _best_per_target(part, ["model_format"]).set_index(["model_format", "target_fpr"])["memory_bytes"]
        if "compact" not in best.index.get_level_values(0):
            continue
        base = best.loc["compact"]
        for fmt, (color, marker, label) in FORMAT_STYLE.items():
            if fmt == "compact" or fmt not in best.index.get_level_values(0):
                continue
            ratio = (best.loc[fmt] / base).dropna().sort_index()
            ax.plot(ratio.index.astype(float), ratio.values, color=color, label=label,
                    **{**_marker(color), "marker": marker})
        ax.axhline(1.0, color=MUTED, linewidth=1.5)
        ax.text(0.0011, 1.01, "compact model (Phase 4)", fontsize=7.5, color=INK_2, va="bottom")
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_fmt_pct))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _p: f"{y:.0%}"))
        ax.set_xlabel("Target FPR (log scale)")
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("Total memory relative to the compact format")
    axes[0].legend(fontsize=8, loc="upper right")
    fig.suptitle(f"{DATASET_LABEL[dataset]}, idea 1: storing trees in fewer bytes (held-out validation, 3 seeds)",
                 x=0.01, ha="left", fontsize=12, fontweight="semibold")
    fig.tight_layout()
    return _save(fig, f"idea1_{dataset}_formats.png")


def final_frontier(path: Path, dataset: str = "url", gbdt_only: bool = False) -> Path:
    """Final benchmark: memory vs test FPR (left) and measured / target FPR under shift at 1% (right).

    Each variant's model size and format per target is the one with the least memory, which is
    known at build time, so the selection never looks at test FPR. `gbdt_only` restricts every
    variant to GBDT models, the only family CLBF can use: the like-for-like comparison.
    """
    from lbf.eval.metrics import wilson_interval

    apply_style()
    df = pd.read_csv(path)
    df["lam"] = df["params"].map(lambda s: json.loads(s).get("lam", 1.0))
    df = df[df["lam"] == 1.0]
    if gbdt_only:
        df = df[df["model"].str.startswith("gbdt") | (df["variant"] == "bloom")]
    test = df[df["eval_set"] == "test"]
    chosen = _best_per_target(test, ["variant"])
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
    styles = {"bloom": (MUTED, "o", "Classic Bloom filter"), **VARIANT_STYLE}
    for variant, (color, marker, label) in styles.items():
        v = chosen[chosen["variant"] == variant].sort_values("target_fpr")
        if not v.empty:
            ax.plot(v["fpr"], v["memory_bytes"] / 1000, color=color, label=label, **{**_marker(color), "marker": marker})
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_fmt_pct))
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Measured FPR on the test negatives (log scale)")
    ax.set_ylabel("Total memory, model + filters (KB)")
    ax.set_title("Test set: memory vs FPR (smallest configuration per target, 5 seeds)", fontsize=10)
    ax.legend(fontsize=8, loc="upper right")

    target = 0.01
    keep = chosen[np.isclose(chosen["target_fpr"].astype(float), target)][["variant", "model_config"]]
    at = df[np.isclose(df["target_fpr"].astype(float), target)]
    at = at.assign(model_config=at["model_config"].fillna("")).merge(
        keep.assign(model_config=keep["model_config"].fillna("")), on=["variant", "model_config"])
    g = at.groupby(["variant", "eval_set"])[["fp_count", "n_eval"]].sum().reset_index()
    sets = sorted(g["eval_set"].unique(), key=lambda s: (s != "test", s))
    variants = [v for v in styles if v in set(g["variant"])]
    width = min(0.8 / len(sets), 0.22)
    for i, s in enumerate(sets):
        part = g[g["eval_set"] == s].set_index("variant").reindex(variants)
        ratio = part["fp_count"] / part["n_eval"] / target
        ci = [wilson_interval(int(fp), int(n)) for fp, n in zip(part["fp_count"], part["n_eval"])]
        lo = ratio - np.array([c[0] for c in ci]) / target
        hi = np.array([c[1] for c in ci]) / target - ratio
        xs = np.arange(len(variants)) + (i - (len(sets) - 1) / 2) * width
        ax2.bar(xs, ratio, width=width - 0.02, color=SERIES[i], label=s.replace("shift:", "shift: "))
        ax2.errorbar(xs, ratio, yerr=[lo, hi], fmt="none", ecolor=INK_2, elinewidth=1)
    ax2.axhline(1.0, color=INK_2, linewidth=1)
    ax2.set_yscale("log")
    ax2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _p: f"{y:g}x"))
    ax2.set_xticks(np.arange(len(variants)), [styles[v][2].replace(" filter", "") for v in variants], fontsize=8)
    ax2.set_ylabel(f"Measured FPR / target ({target:.0%} target, log)")
    ax2.set_title("Distribution shift: same filters, other negatives (95% Wilson intervals)", fontsize=10)
    ax2.legend(fontsize=8, loc="upper left")
    fig.suptitle(f"{DATASET_LABEL[dataset]}: final benchmark" + (", GBDT models only (like for like with CLBF)"
                                                                   if gbdt_only else ""),
                 x=0.01, ha="left", fontsize=12, fontweight="semibold")
    fig.tight_layout()
    return _save(fig, f"final_{dataset}{'_gbdt' if gbdt_only else ''}.png")


AUTHORS_URL_KEYS = 223_088  # keys in the authors' URL split (every non-benign URL; config.json "n")


def authors_comparison(ours: list[Path], authors: Path) -> Path:
    """Bits per key vs measured FPR: the authors' C++ pipeline next to ours (URL data)."""
    apply_style()
    a = pd.read_csv(authors)
    a = a[a["lam"] == 1.0]
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ref = {"bloom": (MUTED, "o"), "plbf": VARIANT_STYLE["plbf"][:2], "clbf": VARIANT_STYLE["clbf"][:2]}
    names = {"bloom": "Bloom filter", "plbf": "PLBF", "clbf": "CLBF"}
    for variant, (color, marker) in ref.items():
        part = a[a["variant"] == variant]
        best = part.loc[part.groupby("target_fpr")["memory_kb"].idxmin()].sort_values("target_fpr")
        ax.plot(best["fpr"].clip(lower=1e-4), 8000 * best["memory_kb"] / AUTHORS_URL_KEYS, color=color,
                linestyle="--", linewidth=1.5, label=f"authors' {names[variant]}", marker=marker, markersize=7,
                markerfacecolor=SURFACE, markeredgecolor=color, markeredgewidth=1.5)
    df = _learned_results(ours)
    for variant, (color, marker) in ref.items():
        part = df[df["variant"] == variant]
        if variant != "bloom":  # the authors store XGBoost in its own (UBJSON) format: compare with native
            part = part[part["model_format"] == "native"]
        best = _best_per_target(part, ["variant"]).sort_values("target_fpr")
        ax.plot(best["fpr"], 8 * best["memory_bytes"] / part["n_keys"].iloc[0], color=color,
                label=f"our {names[variant]}" + (", native model" if variant != "bloom" else ""),
                **{**_marker(color), "marker": marker})
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_fmt_pct))
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Measured FPR (log; authors: their 10,000 test negatives, ours: held-out validation)")
    ax.set_ylabel("Bits per key (model + filters)")
    ax.set_title("Malicious URLs: the authors' C++ pipeline vs our implementation (best model per target)")
    ax.legend(fontsize=7.5, ncol=2)
    fig.tight_layout()
    return _save(fig, "phase5_authors_comparison.png")


def main() -> None:
    res = REPO_ROOT / "results"
    results = {name: res / f"bloom_{key}.csv" for key, name in [("url", "Malicious URLs"), ("words", "English words")]}
    results = {k: v for k, v in results.items() if v.exists()}
    made = []
    model_results = res / "models_url.csv"
    if model_results.exists():
        made.append(model_quality(model_results))
    if results:
        made.append(bloom_frontier(results))
        made.extend(bloom_shift_invariance(p, label) for label, p in results.items())
    for dataset in DATASET_LABEL:
        learned = [res / f"lbf_{dataset}_dev.csv", res / f"clbf_{dataset}_dev.csv"]
        if learned[0].exists():
            made.append(learned_frontier(learned, dataset))
            made.append(model_format_effect(learned, dataset=dataset))
        if learned[1].exists():
            made.append(clbf_tradeoff(learned[1], dataset=dataset))
        idea1 = res / f"idea1_{dataset}_dev.csv"
        if idea1.exists():
            made.append(idea1_formats(learned, idea1, dataset))
            made.append(clbf_tradeoff(idea1, dataset=dataset, formats=("q8", "auto")))
        v2 = res / f"final_clbf_v2_{dataset}.csv"
        if v2.exists():
            made.append(clbf_tradeoff(v2, dataset=dataset, formats=("auto", "compact"), eval_set="test",
                                      name=f"round2_clbf_lambda_{dataset}.png"))
        final = res / f"final_{dataset}.csv"
        if final.exists():
            made.append(final_frontier(final, dataset))
            if not pd.read_csv(final, usecols=["model"])["model"].str.match("gbdt|none").all():
                made.append(final_frontier(final, dataset, gbdt_only=True))  # like for like with CLBF
    ablations = {d: res / f"idea1_round2_{d}_dev.csv" for d in DATASET_LABEL}
    if all(p.exists() for p in ablations.values()):
        made.append(round2_ablation(ablations))
    authors = res / "authors_clbf.csv"
    if authors.exists() and (res / "lbf_url_dev.csv").exists():
        made.append(authors_comparison([res / "lbf_url_dev.csv", res / "clbf_url_dev.csv"], authors))
    try:
        made.append(url_artifacts())
    except FileNotFoundError:
        pass
    for path in made:
        print(path.relative_to(REPO_ROOT))


if __name__ == "__main__":
    main()
