# Phase 0: reproducing Fast PLBF Figure 12(a)

Target: Sato & Matsui, *Fast Partitioned Learned Bloom Filter* (NeurIPS 2023), Fig. 12(a).
It plots test FPR and construction time against the number of segments N, on Malicious URLs,
"while the memory usage of the backup Bloom filters is fixed at 500 Kb and k is fixed at 5".

## Protocol

| | Paper (Sec. 5) | This reproduction |
|---|---|---|
| Keys | 223,088 malicious URLs | 211,577 (the same file, deduplicated after normalization; see `docs/data.md`) |
| Training set | all keys + 342,482 (80%) benign | all keys + 248,788 (80% of our train+val benign pool) |
| Test set | remaining 20% of benign | 62,197 (remaining 20%); our guarded `negatives_test` is **not** used |
| Model | LightGBM, 20 lexical features, 312 Kb, hyperparameters not stated | LightGBM (100 trees, 31 leaves, lr 0.1) on the 20 lexical features of the CLBF/PLBF preprocessing code |
| PLBF input | training-set scores (no validation split) | the same |
| Backup memory | 500 Kb | `M = 500000` bits (the repo's unit) |
| k / N | 5 / doubling steps ≈8 … ≈8×10³ (read from the plot) | 5 / 8, 16, …, 8192; PLBF up to 1024, like the paper |
| Code | authors' | authors' classes `PLBF_M`, `FastPLBF_M`, `FastPLBFpp_M` imported **unmodified** from `third_party/FastPLBF` (commit a4c6fa1); subclasses only add timers |

Known differences:
- The current upstream commit adds add-one smoothing to segment counts, which the paper-era code
  did not have.
- Our model and features are not byte-identical to the paper's.
- Our hardware differs.

The claims being reproduced are relative ones:
1. PLBF and fast PLBF build identical structures.
2. Fast PLBF++ matches them (or nearly).
3. Construction cost grows as N³k, N²k and Nk·log N respectively.

## Run

```bash
bash scripts/fetch_third_party.sh
python experiments/phase0_fastplbf/make_scores.py        # ~1 min -> url_scores.csv (key,label,score,split)
python experiments/phase0_fastplbf/reproduce_fig12.py    # ~45 min (PLBF at N=1024 dominates); resumable
python experiments/phase0_fastplbf/smoothing_ablation.py   # ~2 min: paper-era vs current counting
python experiments/phase0_fastplbf/reproduce_fig12.py --plot-only
```

Outputs:
- `results/phase0_fastplbf_fig12.csv`: one row per (method, N), with the total, segment, t/f
  search and key-insertion times, test FPR, false negatives, and the chosen t and f.
- `results/phase0_fastplbf_smoothing_ablation.csv`: the counting ablation.
- `report/figures/phase0_fastplbf_fig12a.png`.

## Results

Full table and the comparison with the paper: `docs/phase0-2_report.md` §3.

- **Identical structures.** PLBF, fast PLBF and fast PLBF++ chose identical (t, f) at every N
  where they all ran. Fast PLBF and fast PLBF++ are also identical up to N = 8,192.
- **Correctness.** Zero false negatives in all 30 builds.
- **Scaling.** Search time grows as N^2.99 (PLBF), N^1.98 (fast PLBF) and N^1.01
  (fast PLBF++). At N = 1,024 that is 1,578 s vs 4.7 s vs 0.20 s.
- **The gap vs the paper.** Test FPR rises at N ≥ 4,096 (1.80%, 1.96%). The cause is the
  post-paper add-one smoothing: with the paper-era raw counts, FPR stays at 1.50–1.52%.
