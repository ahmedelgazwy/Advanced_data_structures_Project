"""Reproduce Fast PLBF (Sato & Matsui, NeurIPS 2023) Figure 12(a) with the authors' code.

Paper, Sec. 5.3: "Figure 12 shows the construction time and false positive rate
with various N while the memory usage of the backup Bloom filters is fixed at
500 Kb and k is fixed at 5."

Protocol (checked against the paper text, see docs/paper_protocols.md):
Malicious URLs, LightGBM scores from make_scores.py (all keys + 80% of benign
URLs train the model and build the PLBFs; FPR on the remaining 20%),
M = 500,000 bits (the repo's M is in bits), k = 5, N doubling from 8.

PLBF_M / FastPLBF_M / FastPLBFpp_M are imported unmodified from
third_party/FastPLBF (pinned commit, see scripts/fetch_third_party.sh);
subclasses only add timers around their three construction steps.

    python experiments/phase0_fastplbf/reproduce_fig12.py --ns 8,16,32 --plbf-max-n 1024
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "third_party" / "FastPLBF" / "src"))

from PLBFs.FastPLBF_M import FastPLBF_M  # noqa: E402
from PLBFs.FastPLBFpp_M import FastPLBFpp_M  # noqa: E402
from PLBFs.PLBF_M import PLBF_M  # noqa: E402

FIELDS = [
    "method", "N", "k", "M_bits", "total_s", "segments_s", "find_t_f_s", "insert_s", "fpr", "fp", "n_test",
    "false_negatives", "backup_bits_formula", "t", "f",
]


def timed(cls):
    """Same construction as `cls`, with per-step timers."""

    class Timed(cls):
        def divide_into_segments(self, *args):
            t0 = time.perf_counter()
            out = super().divide_into_segments(*args)
            self.segments_s = time.perf_counter() - t0
            return out

        def find_best_t_and_f(self, *args):
            t0 = time.perf_counter()
            super().find_best_t_and_f(*args)
            self.find_t_f_s = time.perf_counter() - t0

        def insert_keys(self, *args):
            t0 = time.perf_counter()
            super().insert_keys(*args)
            self.insert_s = time.perf_counter() - t0

    Timed.__name__ = cls.__name__
    return Timed


METHODS = {"PLBF": timed(PLBF_M), "Fast PLBF": timed(FastPLBF_M), "Fast PLBF++": timed(FastPLBFpp_M)}


def load_scores(path: Path):
    df = pd.read_csv(path, dtype={"key": str, "split": str}, keep_default_na=False, na_filter=False)
    part = {s: df[df["split"] == s] for s in ("key", "train", "test")}
    return (
        part["key"]["key"].tolist(), part["key"]["score"].astype(float).tolist(),
        part["train"]["score"].astype(float).tolist(),
        part["test"]["key"].tolist(), part["test"]["score"].astype(float).tolist(),
    )


def run(args) -> Path:
    keys, key_scores, train_scores, test_keys, test_scores = load_scores(Path(args.scores))
    out = Path(args.out)
    done = set()
    if out.exists() and not args.overwrite:
        prev = pd.read_csv(out)
        done = set(zip(prev["method"], prev["N"]))
    else:
        with open(out, "w", newline="") as fh:
            csv.DictWriter(fh, FIELDS).writeheader()

    for n_seg in args.ns:
        for name, cls in METHODS.items():
            if name == "PLBF" and n_seg > args.plbf_max_n:
                continue
            if (name, n_seg) in done:
                continue
            t0 = time.perf_counter()
            plbf = cls(keys, key_scores, train_scores, float(args.m_bits), n_seg, args.k)
            total = time.perf_counter() - t0
            fn = sum(not plbf.contains(key, s) for key, s in zip(keys, key_scores))
            fp = sum(plbf.contains(key, s) for key, s in zip(test_keys, test_scores))
            row = {
                "method": name, "N": n_seg, "k": args.k, "M_bits": args.m_bits, "total_s": total,
                "segments_s": plbf.segments_s, "find_t_f_s": plbf.find_t_f_s, "insert_s": plbf.insert_s,
                "fpr": fp / len(test_keys), "fp": fp, "n_test": len(test_keys), "false_negatives": fn,
                "backup_bits_formula": plbf.memory_usage_of_backup_bf,
                "t": json.dumps(plbf.t), "f": json.dumps(plbf.f[1:]),
            }
            with open(out, "a", newline="") as fh:
                csv.DictWriter(fh, FIELDS).writerow(row)
            print(f"{name:12s} N={n_seg:5d}  total {total:8.2f}s  (find t,f {plbf.find_t_f_s:8.2f}s)  "
                  f"FPR {fp / len(test_keys):.5f}  FN {fn}", flush=True)
    return out


def plot(results: Path, fig_path: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    from lbf.eval.plots import INK_2, SERIES, _marker, apply_style

    apply_style()
    df = pd.read_csv(results)
    fig, (ax_fpr, ax_time) = plt.subplots(1, 2, figsize=(11, 3.9))
    # The three FPR curves coincide wherever the methods ran, so they are layered to stay visible:
    # Fast PLBF as a wide translucent band, Fast PLBF++ as the main line, PLBF as small diamonds on top.
    fpr_style = {
        "Fast PLBF": dict(linewidth=7, alpha=0.4, zorder=1, marker=None),
        "Fast PLBF++": dict(zorder=2),
        "PLBF": dict(linestyle="none", marker="D", markersize=5, markeredgewidth=0, zorder=3),
    }
    for i, name in enumerate(METHODS):
        part = df[df["method"] == name].sort_values("N")
        if part.empty:
            continue
        style = dict(color=SERIES[i], label=name, **_marker(SERIES[i]))
        ax_fpr.plot(part["N"], part["fpr"], **{**style, **fpr_style[name]})
        ax_time.plot(part["N"], part["total_s"], **style)
    ablation = results.with_name("phase0_fastplbf_smoothing_ablation.csv")
    if ablation.exists():  # written by smoothing_ablation.py
        raw = pd.read_csv(ablation)
        raw = raw[raw["counting"].str.startswith("paper-era")].sort_values("N")
        ax_fpr.plot(raw["N"], raw["fpr"], color=SERIES[3], label="Fast PLBF++, paper-era counting (no add-one)",
                    **{k: v for k, v in _marker(SERIES[3]).items() if k != "marker"}, marker="s")
    for ax in (ax_fpr, ax_time):
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Number of segments N (log scale)")
        ax.legend(fontsize=8)
    ax_fpr.set_ylabel("False-positive rate on test negatives")
    ax_fpr.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2%}"))
    ax_fpr.set_title("Test FPR vs N (500 Kb backup, k = 5): the three methods coincide")
    ax_time.set_yscale("log")
    ax_time.set_ylabel("Construction time [s] (log scale)")
    ax_time.set_title("Construction time vs N")
    fig.suptitle("Reproduction of Fast PLBF (NeurIPS 2023) Fig. 12(a), Malicious URLs, authors' code",
                 x=0.01, ha="left", fontsize=12, fontweight="semibold")
    fig.text(0.01, -0.03, "Our LightGBM on the 20 PLBF/CLBF lexical features; train = keys + 80% benign, "
             "test = 20% benign (62,197). Python 3.11, single thread.", fontsize=8, color=INK_2)
    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=160, bbox_inches="tight")
    print(fig_path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores", default=str(HERE / "url_scores.csv"))
    parser.add_argument("--out", default=str(REPO / "results" / "phase0_fastplbf_fig12.csv"))
    parser.add_argument("--ns", default="8,16,32,64,128,256,512,1024,2048,4096,8192",
                        type=lambda s: [int(x) for x in s.split(",")])
    parser.add_argument("--plbf-max-n", type=int, default=1024, help="PLBF is O(N^3 k); the paper stops near N=1000")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--m-bits", type=float, default=500_000.0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args(argv)
    results = Path(args.out) if args.plot_only else run(args)
    plot(results, REPO / "report" / "figures" / "phase0_fastplbf_fig12a.png")


if __name__ == "__main__":
    main()
