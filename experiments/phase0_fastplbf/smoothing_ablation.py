"""Why does test FPR rise at large N in our Fig. 12(a) reproduction?

Hypothesis: the post-paper upstream commit 11d1fba ("fix counting method",
2025-06-25) adds one pseudo-count to every score segment. With N = 8192
segments that is 8,192 fake negatives spread uniformly over [0, 1], which
swamps the few real negatives in high-score segments and distorts the h
estimate the optimizer relies on. The paper-era code (78a76f3) used raw counts.

This script rebuilds fast PLBF++ (identical to PLBF on these scores) with both
counting rules and reports test FPR and the chosen region boundaries.

    python experiments/phase0_fastplbf/smoothing_ablation.py
"""

from __future__ import annotations

import bisect
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from reproduce_fig12 import REPO, load_scores  # noqa: E402  (also puts third_party/FastPLBF/src on sys.path)

from PLBFs.FastPLBFpp_M import FastPLBFpp_M  # noqa: E402
from PLBFs.utils.prList import prList  # noqa: E402


class PaperEraPrList(prList):
    """Segment probabilities exactly as in the paper-era commit 78a76f3: raw counts, no smoothing."""

    def __init__(self, scores, thre_list):
        self.thre_list = thre_list
        self.N = len(thre_list) - 1
        counts = [0] * (self.N + 1)
        for s in scores:
            counts[max(1, bisect.bisect_left(thre_list, s))] += 1
        self.pr = [0.0] * (self.N + 1)
        self.accPr = [0.0] * (self.N + 1)
        for i in range(1, self.N + 1):
            self.pr[i] = counts[i] / len(scores)
            self.accPr[i] = self.accPr[i - 1] + self.pr[i]


class PaperEraFastPLBFpp(FastPLBFpp_M):
    def divide_into_segments(self, pos_scores, neg_scores):
        thre = [i / self.N for i in range(self.N + 1)]
        self.empty_neg_segments = sum(
            1 for c in _counts(neg_scores, thre)[1:] if c == 0
        )
        return thre, PaperEraPrList(pos_scores, thre), PaperEraPrList(neg_scores, thre)


def _counts(scores, thre):
    counts = [0] * len(thre)
    for s in scores:
        counts[max(1, bisect.bisect_left(thre, s))] += 1
    return counts


def main() -> None:
    keys, key_scores, train_scores, test_keys, test_scores = load_scores(HERE / "url_scores.csv")
    out = REPO / "results" / "phase0_fastplbf_smoothing_ablation.csv"
    fields = ["counting", "N", "fpr", "fp", "false_negatives", "empty_neg_segments", "t", "f"]
    with open(out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fields)
        writer.writeheader()
        for n_seg in (256, 1024, 2048, 4096, 8192):
            empty = sum(1 for c in _counts(train_scores, [i / n_seg for i in range(n_seg + 1)])[1:] if c == 0)
            for counting, cls in (("head (add-one)", FastPLBFpp_M), ("paper-era (raw)", PaperEraFastPLBFpp)):
                plbf = cls(keys, key_scores, train_scores, 500_000.0, n_seg, 5)
                fn = sum(not plbf.contains(k, s) for k, s in zip(keys, key_scores))
                fp = sum(plbf.contains(k, s) for k, s in zip(test_keys, test_scores))
                row = {"counting": counting, "N": n_seg, "fpr": fp / len(test_keys), "fp": fp, "false_negatives": fn,
                       "empty_neg_segments": empty, "t": [round(x, 4) for x in plbf.t],
                       "f": [f"{x:.3g}" for x in plbf.f[1:]]}
                writer.writerow(row)
                fh.flush()
                print(f"N={n_seg:5d}  {counting:16s} FPR {row['fpr']:.4%}  FN {fn}  "
                      f"segments with no training negative: {empty}  t={row['t']}", flush=True)
    print(out)


if __name__ == "__main__":
    main()
