# Learned filter variants (Phase 4)

All variants live in `lbf/filters/`. They are registered by name in `lbf.filters.REGISTRY`, so
any config can select them with `variant: <name>`. Every one implements the `Filter` interface
(`build`, `contains`, `contains_batch`, `to_bytes`, `size_bytes`). `size_bytes()` counts the
serialized model as well as every Bloom filter.

| Name | Class | Structure | Optimizer |
|---|---|---|---|
| `bloom` | `BloomFilter` | classic filter | sizing formula |
| `lbf` | `LearnedBloomFilter` | model → backup filter (Kraska et al. 2018) | `optimize/threshold.py: optimize_lbf` |
| `sandwiched` | `SandwichedLBF` | initial filter → model → backup filter (Mitzenmacher 2018) | `optimize_sandwich` (Eq. 2) |
| `plbf` | `PartitionedLBF` | k score regions, one backup filter each (Vaidya et al. 2021) | `optimize/partition.py` (fast PLBF DP) |
| `adabf` | `AdaptiveLBF` | one shared bit array, hash count chosen by score group (Dai & Shrivastava 2020) | grid over (K_max, c) |
| `clbf` | `CascadedLBF` | trunk/branch filters per boosting tree + final regions (Sato & Matsui) | `optimize/cascade.py` |

## How to build one

```python
from lbf.filters import PartitionedLBF
from lbf.models import GBDTModel
from lbf.data.splits import load_keys, load_negatives

keys = load_keys("url")
model = GBDTModel(n_estimators=56).fit(keys, load_negatives("url", "train"))
plbf = PartitionedLBF().build(
    keys,
    load_negatives("url", "val"),   # tuning negatives: thresholds and partitions come from these
    {"model": model, "model_format": "compact", "fpr": 0.01, "segments": 1000, "regions": 5},
)
plbf.size_bytes()                    # model + all backup filters, in real bytes
plbf.contains("http://example.com")
```

Common config keys:
- `model`: a fitted model.
- `model_format`: `native` or `compact` (default: the model's own format).
- `fpr`: the target FPR.
- `seed`: the hash seed.
- `scores` / `staged_scores`: precomputed scores, used by the benchmark.
- `score_margin`: default `1e-6`.

Variant-specific keys:
- **PLBF:** `segments` (N, default 1000); `regions` (k, default 5); `smoothing` (default 0);
  or `backup_bits` instead of `fpr`, for the Fast PLBF paper's memory-budget objective.
- **Ada-BF:** `k_max` and `c` grids.
- **CLBF:** `lam` (λ; 1 = minimise memory only), `mu`, `regions` (8), `segments` (100).

## Correctness rules (why the filters never return a false negative)

1. **The filter scores with exactly the model it stores.**
   - `build` serializes the model in `model_format` and restores it.
   - It uses only the restored copy, both when choosing thresholds and inserting keys, and when
     answering queries.
   - This matters because compact formats can change scores. Ruben's INT8 GRU moves scores by
     up to 0.557. A filter built with the original model would lose keys whose score drops
     below a threshold after compression.
   - `tests/test_learned_filters.py` checks this with a lossy test model.
2. **Boundaries are covered.** A key whose score lies within `score_margin` of any decision
   boundary is stored on both sides of it. That covers the threshold τ, PLBF region edges,
   Ada-BF group edges, and CLBF branch thresholds and region edges. This absorbs tiny
   differences between batched and single-query scoring. It is tested with a model whose
   single-query scores are deliberately lower by 5e-7.
   - **Thresholds are first moved off tied scores** (`separate_thresholds`). Models on coarse
     features give thousands of URLs exactly the same score, and optimizers pick thresholds at
     sample scores. Without this step, every tied key counts as "near the boundary".
   - Each threshold is moved to the middle of the gap between the distinct scores around it.
     The split of the build data is unchanged, so the plan still holds.
   - Before this fix, a multi-stage CLBF copied the same ~30k tied keys into six branch
     filters, and used 3× its planned memory (`test_each_key_is_stored_on_one_terminal_path`,
     `test_tied_scores_are_not_duplicated_into_the_backup`).
3. **Precomputed scores are verified.** `scores` / `staged_scores` carry the SHA-256 of the
   serialized model that produced them. A mismatch, for example scores from the native model
   passed to a compact filter, raises an error instead of building a broken filter.
4. **The benchmark refuses broken filters.** It checks every key with the batched path, plus
   200 keys through the live single-query path. A single false negative raises
   `FalseNegativeError`.

## Fidelity to the reference implementations

- **PLBF / fast PLBF.** The NumPy port matches the authors' `FastPLBF` and `FastPLBF_M`
  exactly: identical thresholds and identical region FPRs (difference 0.0) at N = 50 / 200 /
  1000 and for both objectives. It is about 20× faster (0.13 s vs 2.5 s at N = 1000).
  `test_matches_the_authors_fast_plbf_exactly` re-checks this whenever `third_party/` and the
  Phase 0 scores are present.
  - **Deviation:** `smoothing` defaults to 0 (the paper-era raw counts). The upstream +1 rule
    distorts sparse segments at large N (Phase 0 finding). `smoothing=1` reproduces upstream
    HEAD.
- **Sandwiched LBF.** Implements Eq. (2), b₂* = F_n·F_p / ((1−F_p)(1−F_n)), directly. The
  paper's worked example ("≈ 6 bits") is inconsistent with its own equation (see
  `docs/paper_protocols.md`).
- **Ada-BF.** Uses the paper's group rule (p_j/p_{j+1} = c, K_j = K_max − (j−1)) and its
  analytic FPR. Bits are the minimum reaching the target, found by bisection.
- **CLBF.** A line-by-line port of `find_optimal_parameters`:
  - branch candidates α ∈ {0.1, 0.01, 0.001, 1e-4, 0, off};
  - per-stage statistics with the 1e-3 pseudo-counts;
  - the k = 8 / N = 100 final-region DP;
  - the (stage × trunk-FPR) DP with P = 20 levels of 0.5^j;
  - the PLBF and Bloom fallbacks.

  Three deliberate differences:
  1. **Water-filling normalisation.** The reference normalises by `1 − G_sat`. Its
     pseudo-counts make key shares sum to slightly more than 1, so when one region holds
     essentially all keys, `1 − G_sat ≤ 0` and every region is set to FPR 1: a plan that
     accepts everything, with expected FPR 1. We normalise by the key share of the regions
     still in play. That is identical when the shares sum to 1. We also reject any plan whose
     expected FPR exceeds the target (`test_separable_data_does_not_accept_everything`).
  2. **The PLBF special case** uses the same final-region machinery (N = 100, k = 8) at the
     chosen depth, instead of the authors' separate PLBF optimizer.
  3. **Python CLBF computes all d trees of a query in one pass.** The reject-time savings of
     early exit are modelled in the optimizer, but not realised in measured Python reject
     times. A lazy tree-by-tree path needs fast single-query features (Person A's item).

## Model requirements

- Every learned variant works with any `lbf.models.Model`.
- CLBF additionally needs per-tree scores. `GBDTModel` provides:
  - `staged_raw_scores(xs, d)`: the raw score after each tree;
  - `truncate(d)`: the first d trees as a model;
  - `prefix_sizes(fmt)`: the real serialized bytes of every prefix, so CLBF counts exactly the
    trees it keeps.

## Idea 1: compression-aware CLBF (`model_format: auto`)

A CLBF pays for every tree it keeps, so the bytes per tree are part of the optimisation, not
a fixed overhead. Idea 1 makes the storage format of each tree a decision variable.

**Quantized tree formats** (`lbf/models/gbdt_quantized.py`), usable by every learned filter
(`format: q32 | q16 | q8`). Each split stores feature, flags, threshold and two child indices
(int8, or int16 in trees over 127 splits); each tree stores its split count as uint16.

| Format | Threshold | Leaves | URL, 56 trees | Words, 56 trees | Max raw-score change (URL / words) |
|---|---|---|---|---|---|
| native (LightGBM text) | text | text | 199,979 B | 203,692 B | 0 |
| compact (Ruben, Phase 3) | float64 | float64 | 44,585 B | 44,585 B | 0 |
| `quantized` (Ruben, Oct 27) | floored integer, per tree | float16 | 15,801 B | not allowed | 9e-4 |
| q32 | integer (URL) / float32 (words) | float32 | 15,467 B | 20,507 B | 1e-7 / 6e-8 |
| q16 | integer (URL) / float32 (words) | float16 | 11,995 B | 17,035 B | 9e-4 / 5e-4 |
| q8 | integer (URL) / float32 (words) | int8 + one float32 scale per tree | 10,483 B | 15,523 B | 4e-2 / 1e-2 |

- **Thresholds are lossless.**
  - When every feature is a whole number (`GBDTModel.INTEGRAL_FEATURES`, the 20 URL counts),
    thresholds are stored as floor(t) in 1, 2 or 4 unsigned bytes: for an integer v,
    v ≤ t ⇔ v ≤ floor(t). This is Ruben's `quantized` idea; q16 therefore gives exactly the
    same scores as `quantized`, in 24% fewer bytes (tighter child and tree headers).
  - Otherwise (the words model's frequencies and ratios) thresholds are rounded **down** to
    float32: for float32 v, v ≤ t ⇔ v ≤ t32 when t32 is the largest float32 not above t.
    `quantized` would floor these and change split decisions, so `CharGBDTModel` refuses it.
  - Either way no split decision changes; only the leaves lose precision
    (`test_q32_keeps_every_split_decision`, `test_url_formats_use_exact_integer_thresholds`).
- **Exact prefix sizes.** Field widths depend on the trees encoded, and a CLBF stores a
  truncated model, so `prefix_sizes` computes every prefix with that prefix's own widths
  (`test_every_prefix_size_is_exact`).
- **Zero false negatives still hold.** Filters freeze the model in its stored format and score
  only with that copy (rule 1 above). Quantization changes the scores, and the filter is built
  on the changed scores.
- **Mixed format (`LBQM`).** Each tree carries a 1-byte format code, so tree i can use q32 and
  tree j q8.

**The `auto` mode** (`CascadedLBF._build_auto`) compares:
1. a CLBF planned on each single format (exact per-tree scores and per-tree bytes);
2. the best `mixed_candidates` (default 2) per-stage format plans from
   `optimize_cascade_formats`. This DP extends the CLBF stage DP with a format choice per
   stage, using each format's own per-tree statistics. Each mixed plan is then re-planned
   exactly on the real mixed model (`evaluate_structure`), because a mixed model's scores
   differ slightly from every uniform model's;
3. the plain Bloom filter.

It keeps the plan with the lowest objective (memory, or memory + λ·reject time). `max_depth`
(default 100) caps the trees considered. `describe()` reports `tree_formats` and every
candidate's objective (`format_report`).

**Round 2: fixed costs and compact framing** (Nov 8, after the Phase 5 final run).
- **The problem.** The reference objective sizes every filter by n·ln(1/f)/ln²2 alone. Every
  stored filter also had a 32-byte Bloom-filter header plus a 4-byte length prefix,
  including the accept-all trunks a cascade stores at every stage. With cheap q8 trees the
  optimizer chose deep cascades (up to 59 stages, 125 filters), which were built up to 4.7%
  over plan.
- **Compact framing.** The CLBF now stores its internal filters itself:
  - one mode byte for an accept-all or empty filter, and mode + k + m (6 bytes) plus the bit
    array otherwise;
  - hash seeds derived from one stored base seed;
  - serialization version 2.
- **The optimizer charges fixed costs.** `FixedCosts(filter=6, trivial=1, threshold=8)` is
  added inside the DP and to the plan's bits, so planned memory equals the built filter's to
  within the constant CLBF header (`test_planned_memory_matches_the_built_filter`).
  `fixed_costs: false` reproduces the reference objective.
- **Ablation switches** (config keys, default on), for the component ablation:
  - `branches: false` drops branch exits;
  - `trunks: false` sets every trunk FPR to 1;
  - `regions: 1` uses one final filter;
  - `fixed_depth: d` forces the depth, with `allow_bloom: false` so the plan can't fall back
    to a plain Bloom filter.
- **Configs:** `experiments/configs/idea1_round2_*_dev.yaml` (formats, λ sweep, ablation) and
  the gated `final_clbf_v2_*.yaml`, run by `scripts/run_round2.sh`. Tables:
  `python -m lbf.eval.tables url --round2`.

## Running the benchmarks

```bash
python -m lbf.eval.benchmark experiments/configs/lbf_url_dev.yaml --overwrite    # bloom, lbf, sandwiched, plbf, adabf
python -m lbf.eval.benchmark experiments/configs/clbf_url_dev.yaml --overwrite   # clbf: FPR sweep + lambda sweep
python -m lbf.eval.benchmark experiments/configs/idea1_url_dev.yaml --overwrite  # idea 1: q32/q16/q8 and auto
python -m lbf.eval.benchmark experiments/configs/final_url.yaml --overwrite      # final: test split + shift sets
python -m lbf.eval.plots
python -m lbf.eval.tables url [--final]                                          # markdown tables
```

Replace `url` with `words` for the second dataset.

- **How the dev configs split the data.** They tune on a fixed half of the validation
  negatives and measure FPR on the other half (`eval_set = val_holdout`). The test split stays
  closed until the final benchmark (`eval.split: test`).
- **Caching.** Fitted models and their scores are cached under `data/cache/`. The cache key
  includes a hash of `lbf/models/*.py`, so editing a model refits it.
