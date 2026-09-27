# Learned Bloom Filters: Advanced Data Structures Project

[![tests](https://github.com/ahmedelgazwy/Advanced_data_structures_Project/actions/workflows/tests.yml/badge.svg)](https://github.com/ahmedelgazwy/Advanced_data_structures_Project/actions/workflows/tests.yml)

A **Bloom filter** answers "is *x* in the set?" using very little memory. It never misses a
member, and wrongly says "yes" for a small, tunable fraction ε of non-members (false
positives). The cost is about 1.44·log2(1/ε) bits per key.

A **learned Bloom filter (LBF)** puts a classifier in front of it. Queries the model scores as
"in set" are answered directly. Everything else goes to a smaller backup filter that stores only
the keys the model missed, so false negatives stay impossible. When the data has structure (for
example, malicious URLs look different from benign ones), model + filters can take less memory
than the classic filter.

This repository is a course project that:

1. implements the LBF family in Python:
   - classic BF
   - basic LBF
   - sandwiched LBF
   - Ada-BF
   - PLBF / fast PLBF
   - cascaded LBF (CLBF)
2. reproduces the state of the art (PLBF and CLBF);
3. tests new ideas against CLBF.

It measures memory as **real serialized bytes**, FPR on held-out negatives, query and reject
time, and robustness when the query distribution shifts.

## Status

| Phase | Scope | State |
|---|---|---|
| 0 | Setup, reading, upstream baselines | ✅ Done: paper protocols documented; Fast PLBF Fig. 12(a) reproduced with the authors' code |
| 1 | Classic Bloom filter + measurement | ✅ Done: filter, metrics, benchmark runner, property tests |
| 2 | Data pipeline | ✅ Done: URL dataset + 3 shift sets, words dataset + 1 shift set, guarded test split |
| 3 | Classifiers (GBDT, char CNN/GRU, tiny transformer, compression) | ⏭ Next |
| 4 | LBF variants (basic, sandwiched, Ada-BF, PLBF, CLBF) | ⏭ Next |
| 5 | Reproduction + main benchmark grid | Planned |
| 6 | Novel contributions (compression-aware optimization, shift robustness) | Planned |
| 7 | Analysis and write-up | Planned |

Detailed results and next steps: **[docs/phase0-2_report.md](docs/phase0-2_report.md)**.

## Results so far

**Classic Bloom filter: the frontier every learned filter must beat.** For 211,577 malicious-URL
keys, memory sits exactly on the theoretical bound. The measured FPR matches the target on the
test split and on every shift set (5 seeds).

| Target FPR | 0.1% | 0.5% | 1% | 2% | 5% |
|---|---|---|---|---|---|
| Memory (serialized) | 380 KB | 292 KB | 254 KB | 215 KB | 165 KB |
| Bits per key | 14.38 | 11.03 | 9.59 | 8.14 | 6.24 |
| Measured test FPR | 0.095% | 0.494% | 1.004% | 1.965% | 4.991% |

![Classic Bloom filter memory vs FPR](report/figures/phase1_bloom_frontier.png)

**Fast PLBF (NeurIPS 2023) Fig. 12(a), reproduced with the authors' unmodified code.**
- PLBF, fast PLBF and fast PLBF++ chose identical partitions at every N, with zero false
  negatives in 30 builds.
- The parameter search scales as N^2.99, N^1.98 and N^1.01. At N = 1,024 that is 1,578 s vs
  4.7 s vs 0.2 s.
- Our FPR rises at very large N (N ≥ 4,096) and the paper's does not. This traces to a
  post-paper change in the upstream counting code; with the paper-era counting it disappears.

![Fast PLBF reproduction](report/figures/phase0_fastplbf_fig12a.png)

**Data.**
- 211,577 unique malicious URLs (keys) and 427,381 benign URLs, split 60/20/20 after holding
  out 10% of benign domains.
- Shift sets: unseen domains, Tranco top sites, and 2024 legitimate URLs (PhiUSIIL).
- Second dataset: 370,105 English words vs generated non-words.
- Most malicious URLs carry a scheme (`http://`) and most benign ones don't, a shortcut that the
  shift sets are designed to expose. See [docs/data.md](docs/data.md).

## Decisions

- **Splits:** 60/20/20 after a 10% domain holdout. Paper protocols are used only inside
  reproduction scripts.
- **Keys:** deduplicated after normalization (211,577 vs the papers' 223,088 raw rows).
- **URL format:** the scheme and `www.` are kept (not normalized away).
- **Second dataset:** English words vs generated non-words.
- **Model size is an experiment.** Each model is measured in its library's native format *and*
  in a compact format we control, and the memory–FPR curves are compared.

## Quick start

```bash
# Python >= 3.10. Tip: keep the virtual environment outside cloud-synced folders (OneDrive, Dropbox).
python -m venv ~/.venvs/learned-bloom
source ~/.venvs/learned-bloom/bin/activate        # Windows: ~/.venvs/learned-bloom/Scripts/activate
pip install -e ".[dev,models,baselines]"

bash scripts/fetch_third_party.sh                 # upstream FastPLBF + CascadedLBF at pinned commits
python -m lbf.data.prepare all                    # download + build both datasets (~1 min)
pytest -q                                         # 61 tests; dataset tests skip if data is absent
```

Benchmarks and figures:

```bash
python -m lbf.eval.benchmark experiments/configs/smoke_synthetic.yaml --overwrite   # no data needed
python -m lbf.eval.benchmark experiments/configs/bloom_url.yaml --overwrite         # classic BF on URLs
python -m lbf.eval.plots                                                            # report/figures/*.png

python experiments/phase0_fastplbf/make_scores.py        # Phase 0 reproduction (~45 min in total)
python experiments/phase0_fastplbf/reproduce_fig12.py
python experiments/phase0_fastplbf/smoothing_ablation.py
```

## Repository layout

```
├── lbf/                    the library
│   ├── filters/            base interface, classic Bloom filter (LBF variants: Phase 4)
│   ├── models/             base interface + no-signal stub (classifiers: Phase 3)
│   ├── optimize/           threshold / partition / cascade optimizers (Phase 4)
│   ├── eval/               metrics, benchmark runner, plots
│   ├── data/               download, normalization, dataset builders, guarded split loaders
│   └── utils/              hashing (XXH3-128 double hashing), serialization framing
├── experiments/
│   ├── configs/            one YAML per benchmark
│   └── phase0_fastplbf/    Fast PLBF Fig. 12(a) reproduction
├── tests/                  pytest + Hypothesis property tests
├── docs/                   phase report, data decisions, paper protocols
├── results/                benchmark CSVs
├── report/figures/         generated figures
├── scripts/                fetch_third_party.sh
└── data/, third_party/     generated locally, not committed
```

## Interfaces

| Component | Methods | Rule |
|---|---|---|
| Filter (`lbf/filters/base.py`) | `build(keys, negatives, config)`, `contains(x)`, `contains_batch(xs)`, `to_bytes()`, `size_bytes()` | `size_bytes() == len(to_bytes())`. Zero false negatives on the key set; the benchmark runner refuses any filter that violates this |
| Model (`lbf/models/base.py`) | `fit(keys, negatives)`, `score(x)`, `score_batch(xs)`, `to_bytes()`, `size_bytes()`, `latency_ns(queries, batched)` | Size measured after serialization, never estimated from parameter counts |
| Benchmark row (`lbf/eval/benchmark.py`) | `memory_bytes`, `fpr` (+95% CI), `false_negatives`, `mean_query_ns`, `p99_query_ns`, `mean_reject_ns`, `batch_query_ns`, `build_s`, … | One row per (variant, model, parameters, seed, evaluation set) |

## Conventions

- **Experiments** are config-driven (YAML), with seeds fixed per config. Results are appended as
  CSV under `results/`.
- **Tuning** (thresholds, partitions, cascades) uses train/val negatives only. Test negatives and
  shift sets can only be read inside `lbf.data.splits.test_set_access(reason)`, and each access
  is logged.
- **Hashing:** every filter uses the same hash, one XXH3-128 per key with Kirsch–Mitzenmacher
  double hashing.
- **CI** runs the test suite on Python 3.10–3.12 for every push.

## Team

Two-person project, with roles following the project plan:
- Person A: data and models.
- Person B: filters and optimization.
- Both: evaluation and writing.

## Data and third-party code

- **Datasets are not redistributed.** `python -m lbf.data.prepare` downloads them from their
  sources and records SHA-256 checksums:
  - [Kaggle Malicious URLs](https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset)
  - [Tranco top-1M](https://tranco-list.eu/)
  - [PhiUSIIL](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) (CC BY 4.0)
  - [dwyl/english-words](https://github.com/dwyl/english-words) (Unlicense)
- **Upstream code** is fetched at pinned commits by `scripts/fetch_third_party.sh` and is not
  committed:
  - [atsukisato/FastPLBF](https://github.com/atsukisato/FastPLBF) (MIT)
  - [atsukisato/CascadedLBF](https://github.com/atsukisato/CascadedLBF) (Apache-2.0)
- The URL feature extraction in `experiments/phase0_fastplbf/make_scores.py` is adapted from
  CascadedLBF's `url_preprocess.py`.

## References

- Kraska et al., *The Case for Learned Index Structures*, SIGMOD 2018.
- Mitzenmacher, *A Model for Learned Bloom Filters and Optimizing by Sandwiching*, NeurIPS 2018.
- Dai & Shrivastava, *Adaptive Learned Bloom Filter (Ada-BF)*, NeurIPS 2020.
- Vaidya, Knorr, Mitzenmacher & Kraska, *Partitioned Learned Bloom Filters*, ICLR 2021.
- Sato & Matsui, *Fast Partitioned Learned Bloom Filter*, NeurIPS 2023.
- Sato & Matsui, *Cascaded Learned Bloom Filter for Optimizing Model–Filter Size Balance and Fast
  Rejection*, arXiv:2502.03696.

Evaluation protocols of each paper, with citations: [docs/paper_protocols.md](docs/paper_protocols.md).
