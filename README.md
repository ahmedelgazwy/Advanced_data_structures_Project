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
| 3 | Classifiers (GBDT, char CNN/GRU, tiny transformer, compression) | ✅ Done (Person A): GBDT, character CNN/GRU and tiny transformer, full-data training, native/compact/quantized storage |
| 4 | LBF variants (basic, sandwiched, Ada-BF, PLBF, CLBF) | ✅ Done (Person B): all five variants with zero-false-negative property tests; PLBF matches the authors' Fast PLBF exactly; CLBF ported from the authors' C++ (see [docs/filters.md](docs/filters.md)) |
| 5 | Reproduction + main benchmark grid | ✅ Done: authors' CLBF C++ reproduced (ours 1–12% fewer bits/key); final test benchmark on URLs and words, 5 seeds, all shift sets (see [docs/phase5_report.md](docs/phase5_report.md)) |
| 6 | Novel contributions (compression-aware optimization, shift robustness) | Compression-aware CLBF ✅ done: quantized tree formats, compact framing and an exact cost model make CLBF the smallest GBDT filter on URLs (146.6 KB at 0.1%); per-tree formats never helped; ablation shows final regions and depth choice drive CLBF's saving. Prefix augmentation ✅ done: randomizing `http(s)://` and `www.` on benign training URLs cuts PLBF's PhiUSIIL FPR from 100% to 0.2% at 1%, for about 2× memory (still 26% below Bloom); see [docs/phase6_results.md](docs/phase6_results.md) |
| 7 | Analysis and write-up | ✅ Done: final report [report/final.pdf](report/final.pdf) (14 pages, complexity analysis and guarantees included) and slides [report/slides.pdf](report/slides.pdf) |

**Final report: [report/final.pdf](report/final.pdf). Slides: [report/slides.pdf](report/slides.pdf).** Phase reports: [docs/phase0-2_report.md](docs/phase0-2_report.md), [docs/phase4_report.md](docs/phase4_report.md), [docs/phase5_report.md](docs/phase5_report.md), [docs/phase6_results.md](docs/phase6_results.md).

## Results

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

**Learned filters (Phase 4).** On the same keys, every learned variant beats the classic filter
by 37–72% at equal FPR, with zero false negatives (development protocol, GBDT models). CLBF is
best (164 KB at 0.1%, 91 KB at 1%), and PLBF and Ada-BF are within 2–4% of it. Storing the model
in its native format instead of the compact one can erase the gain entirely. Details:
[docs/phase4_report.md](docs/phase4_report.md).

![Learned filters vs the classic Bloom filter](report/figures/phase4_url_frontier.png)

**Final benchmark (Phase 5, test split, 5 seeds, zero false negatives).**
- **Malicious URLs:** learned filters use 71–84% less memory than the classic filter at equal
  FPR. PLBF and Ada-BF with a small neural model are smallest: 109 KB at 0.1% and 56 KB at 1%
  (2.13 bits/key), against 380 KB and 254 KB for the Bloom filter. With GBDT models, CLBF,
  PLBF and Ada-BF are within about 3% of one another (CLBF 84.5 KB at 1%).
- **Robustness:** on 2024 legitimate URLs written `https://www.…` (PhiUSIIL), every learned
  filter accepts every query, while the Bloom filter stays on target.
- **Compression-aware CLBF:** letting CLBF choose its tree format saves 2–8% against compact storage; with compact filter framing and an exact cost model CLBF becomes the smallest GBDT-based filter on URLs, by 0.7–2.7%.
- **Prefix augmentation (shift robustness):** randomizing the scheme and `www.` on benign training URLs removes the shortcut. At 1%, augmented PLBF's FPR on 2024 legitimate URLs (PhiUSIIL) drops from 100% to 0.2%, using 187.8 KB against 92.8 KB unaugmented and 253.5 KB for a Bloom filter. On top sites PLBF and Ada-BF still reach 1.9–2.6× their test FPR.
- **English words:** learned filters save only 11–26% with GBDT and up to 20% with a GRU (AUC at most 0.875): the models are weak on this data.

Details: [docs/phase5_report.md](docs/phase5_report.md).

![Final URL benchmark](report/figures/final_url.png)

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
pytest -q                                         # dataset tests skip if data is absent
```

Benchmarks and figures:

```bash
python -m lbf.eval.benchmark experiments/configs/smoke_synthetic.yaml --overwrite   # no data needed
python -m lbf.eval.benchmark experiments/configs/bloom_url.yaml --overwrite         # classic BF on URLs
python -m lbf.eval.benchmark experiments/configs/lbf_url_dev.yaml --overwrite      # lbf/sandwiched/plbf/adabf, GBDT native vs compact
python -m lbf.eval.benchmark experiments/configs/clbf_url_dev.yaml --overwrite     # clbf: FPR sweep + lambda sweep
python -m lbf.eval.plots                                                            # report/figures/*.png

python experiments/phase0_fastplbf/make_scores.py        # Phase 0 reproduction (~45 min in total)
python experiments/phase0_fastplbf/reproduce_fig12.py
python experiments/phase0_fastplbf/smoothing_ablation.py
```

## Demo

An interactive Streamlit app shows the project live:
- **Check a URL:** type any URL and see each filter's answer, the model score, how the answer was reached (score
  region, CLBF stage path, trees evaluated) and the query time.
- **Memory vs false positives:** memory of every filter, model vs filter bytes, at each target rate.
- **Distribution shift:** the `https://www.` failure, and the fix from prefix-augmented training.
- **Compression-aware CLBF:** the cascade plan, the tree storage formats, and the memory-vs-speed trade-off.

```bash
pip install -e ".[demo]"
python -m lbf.demo.build        # once, about 5 minutes: builds the demo filters into demo/artifacts/
streamlit run demo/app.py       # opens http://localhost:8501
```

The prebuilt filters are committed in `demo/artifacts/`, so the app also runs without the dataset. Answers are
then only checked against ground truth for the bundled example URLs. The demo uses validation data only.

## Repository layout

```
├── lbf/                    the library
│   ├── filters/            classic Bloom filter + learned variants: lbf, sandwiched, plbf, adabf, clbf
│   ├── models/             stub, URL features, GBDT and small character models
│   ├── optimize/           threshold (LBF, sandwich), partition (fast PLBF DP), cascade (CLBF DP)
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

The first GBDT baseline is `lbf.models.GBDTModel` (requires the existing `[models]` extra).
It uses the same 20 URL features as Phase 0, with 100 trees, 31 leaves, learning rate 0.1,
and a configurable seed (default 0). Fit it on `load_keys("url")` and
`load_negatives("url", "train")`; evaluate with `score_batch` on validation negatives.
`to_bytes()` wraps the native LightGBM text model in the library's versioned header.
`to_bytes("compact")` exports binary trees; `size_bytes(fmt)` measures either actual blob.
`from_bytes()` detects the format and restores scoring. Compact models use NumPy traversal
and default to compact serialization; they do not retain a native LightGBM dump.
Thresholds and leaf values remain float64 to preserve scores, with no quantization.

The fixed-seed URL size comparison uses 2 / 13 / 56 / 280 trees, each with 31 leaves and
learning rate 0.1, targeting about 10 / 50 / 200 / 1000 KB of native serialized bytes.
`results/gbdt_url_sizes.csv` records both formats, key recall and validation-negative FPR at
thresholds 0.5 / 0.9 / 0.99, fit time (including features), and scoring latency (including
features). These are classifier measurements on all keys and validation negatives, not
learned-filter FPRs. Models are fitted only on keys and training negatives.
`score_prefix(x, d)` and `score_prefix_batch(xs, d)` use the first `d` boosting trees,
including LightGBM's initial bias, and return probabilities. `1 <= d <= num_trees`;
the full prefix equals ordinary scoring. Both serialized formats support prefixes.

`CharacterCNN`, `CharacterGRU` and `TinyTransformer` implement the same model interface.
They train on CPU with PyTorch and score with exported NumPy weights. For example:

```python
from lbf.models import CharacterGRU
model = CharacterGRU(seed=0, embedding_dim=32, hidden_dim=16, epochs=3)
model.fit(training_keys, training_negatives)
scores = model.score_batch(validation_negatives)
restored = CharacterGRU.from_bytes(model.to_bytes("compact"))
```

All share printable ASCII (case preserved), padding ID 0 and unknown ID 1. Non-ASCII
characters map to unknown; empty strings get one unknown token. Inputs are right-padded
and truncated to their first 128 characters by default (93.84% of URL keys + train
negatives fit). Native serialization is a versioned PyTorch `state_dict` plus configuration.
Compact serialization is uncompressed NumPy arrays: matrix weights use symmetric
per-tensor INT8 scales, biases and normalization vectors remain float32. Restoration
dequantizes weights for NumPy inference; serialized size is not runtime RAM usage and
INT8 storage does not imply integer arithmetic or a speedup. `size_bytes(fmt)` counts
the complete blob. `prune(fraction)` zeros the smallest matrix weights in place; the
dense formats do not shrink.

The reproducible, modest Phase 3 comparison is:

```bash
python -m lbf.eval.model_benchmark experiments/configs/models_url.yaml --overwrite
```

`results/models_url.csv` compares all four families on identical seed-0 samples:
2,048 training keys + 2,048 training negatives; 4,096 separately sampled keys +
4,096 validation negatives. Neural training uses three epochs. Both training-key
and sampled set-key recall are reported, with classifier FPR at 0.5/0.9/0.99 and
latency including encoding. The key evaluation sample can overlap training keys;
this is a model integration pilot, not a final generalization benchmark. It does not
replace the existing full-data GBDT results. The YAML defines four size regimes per
family, and 50%/80% pruning diagnostics on each 50 KB neural variant. Width-32
Transformers cannot meet 10 KB in these representations; their closest sensible
configuration is reported rather than forced into that budget.
`results/gbdt_url_prefix.csv` records prefix agreement diagnostics;
`report/figures/phase3_model_quality.png` compares validation quality per byte.
Optional distillation is deferred; no test or shift queries are used for this pilot.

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
- **Ruben Ispiryan (Person A): data and models.** Dataset and model work in Phases 2–3, the
  GBDT and neural models, compact and quantized model storage, full-data training, lazy
  queries, the Milestone 1 analysis, prefix augmentation and the neural words model.
- **Ahmed Elgazwy (Person B): filters and optimization.** Project setup, the initial data
  pipeline, the Fast PLBF reproduction, the filter library and optimizers (including the CLBF
  port and the water-fill fix), the benchmark harness and protocol, the authors' CLBF
  reproduction, the final benchmark, compression-aware CLBF and the demo app.
- **Both:** evaluation, the report, the slides and the presentation.

## AI assistance

We used Anthropic's Claude, through Claude Code, as a programming and writing assistant. We
reviewed, tested and take responsibility for all code and text; every result comes from code
in this repository and is checked by its tests. Commits written with its help are marked
`Co-Authored-By: Claude`. Details are in Section 13 of the [final report](report/final.pdf).

## License

Our code is released under the [MIT License](LICENSE). Third-party code and datasets keep their
own licenses, listed below.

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
