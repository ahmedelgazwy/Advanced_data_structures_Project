"""Figures for the report.

    python -m lbf.eval.plots          # writes report/figures/*.png from results/ and the data manifests

Style: light surface, hairline solid grid, 2px lines, 8px markers with a
surface ring, categorical colors assigned in a fixed order (validated for
colour-vision deficiency), text in ink colours rather than series colours.
"""

from __future__ import annotations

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


def main() -> None:
    results = {name: REPO_ROOT / "results" / f"bloom_{key}.csv" for key, name in [("url", "Malicious URLs"), ("words", "English words")]}
    results = {k: v for k, v in results.items() if v.exists()}
    made = []
    model_results = REPO_ROOT / "results" / "models_url.csv"
    if model_results.exists():
        made.append(model_quality(model_results))
    if results:
        made.append(bloom_frontier(results))
        made.extend(bloom_shift_invariance(p, label) for label, p in results.items())
    try:
        made.append(url_artifacts())
    except FileNotFoundError:
        pass
    for path in made:
        print(path.relative_to(REPO_ROOT))


if __name__ == "__main__":
    main()
