# Phases 0–2: results and next steps

27 Sep 2026. Covers plan Phases 0 (setup and reading), 1 (classic filter and measurement) and 2
(data pipeline). The plan schedules these for weeks 1–3; they are done in week 1.

## Summary

- **Everything in Phases 0–2 is implemented and tested.** Phase 2 finished with 61 pytest tests, including
  Hypothesis property tests for zero false negatives, FPR against the formula, serialization,
  normalization idempotency and split discipline.
- **Classic Bloom filter baseline, 211,577 malicious-URL keys.** It needs **380 KB at 0.1% FPR,
  254 KB at 1% and 165 KB at 5%**. That is exactly the 1.44·log2(1/ε) bits/key bound. Measured
  FPR matches theory on the test split and on all three shift sets. Every learned filter has to
  beat this frontier.
- **Data.**
  - 211,577 unique keys and 427,381 benign negatives, split 60/20/20 after holding out 10% of
    benign domains.
  - Three shift sets: unseen domains, Tranco top sites, and PhiUSIIL 2024.
  - A second dataset: 370k English words against generated non-words.
- **A label-leaking artifact.** 67% of keys but only 8% of negatives carry a URL scheme (and 49%
  vs 3% have a `www.` host). Learned filters will look strong in-distribution, and are predicted
  to fail on the `phiusiil_2024` shift set, which is 100% `https://www.…`.
- **Fast PLBF Fig. 12(a) reproduced with the authors' code.**
  - PLBF, fast PLBF and fast PLBF++ build identical structures at every N.
  - Search time scales as N^2.99, N^1.98 and N^1.01.
  - At N = 1,024 the fast variants optimize 333× and about 7,900× faster.
  - One gap vs the paper (FPR rising at N ≥ 4,096) traces to a post-paper upstream smoothing
    change (§3).
- **Biggest risk for Phases 3–4: how models are serialized.** LightGBM's native text dump of a
  100-tree, 31-leaf model is **353 KB**, larger than the whole classic filter at 1% FPR (254 KB).
  Phase 3 therefore measures every model in both its native and a compact format, and compares
  the resulting curves (§6, decision 5).

## 1. Plan checklist

| Plan item | Status | Where |
|---|---|---|
| P0 Read the 5 papers; note memory accounting, FPR targets, splits | done (7 papers; key facts re-checked verbatim in the PDFs) | `docs/paper_protocols.md` |
| P0 Clone FastPLBF, run its examples, reproduce one figure | done: the CLI examples run unmodified; the upstream self-test passes 6/6 at N = 100; Fig. 12(a) reproduced | `scripts/fetch_third_party.sh`, `experiments/phase0_fastplbf/` |
| P0 Repo skeleton, environment, pytest, CI | done: package `lbf`, `pyproject.toml`, GitHub Actions (Py 3.10–3.12) | `README.md`, `.github/workflows/tests.yml` |
| P0 (B) Check for CLBF code | done: github.com/atsukisato/CascadedLBF is the first author's C++ implementation of arXiv v2 (not Python); pinned | `docs/paper_protocols.md` §6c |
| P1 Classic BF: real bit array, xxhash, double hashing | done: XXH3-128 → Kirsch–Mitzenmacher; EMPTY/ALL modes for backup filters | `lbf/filters/bloom.py`, `lbf/utils/hashing.py` |
| P1 Property tests: zero FN; FPR vs formula | done | `tests/test_bloom.py`, `tests/test_hashing.py` |
| P1 `metrics.py`: memory = serialized bytes | done: `size_bytes() == len(to_bytes())`, also for models | `lbf/eval/metrics.py`, `lbf/models/base.py` |
| P1 Benchmark runner: (filter, config) → CSV row | done: YAML → rows; refuses any filter with a false negative | `lbf/eval/benchmark.py`, `experiments/configs/` |
| P2 URL dataset; keys = malicious, negatives = benign | done | `lbf/data/url.py` |
| P2 Train/val/test split enforced in code | done: test and shift sets open only inside `test_set_access(reason)`, and each opening is logged | `lbf/data/splits.py` |
| P2 Deduplicate and normalize; document | done | `lbf/data/normalize.py`, `docs/data.md` |
| P2 Distribution-shift test sets | done: unseen domains, top sites, a different year and source | `data/shifted/url/` |
| P2 Second dataset | done: English words vs generated non-words, plus a harder shift set | `lbf/data/words.py` |

## 2. Phase 1 results: classic Bloom filter

The filter is a real bit array probed by one XXH3-128 hash per key, split into
(h1, h2) for double hashing. It is sized with m = ⌈n·ln(1/p)/ln²2⌉ and k = round(m/n·ln 2).
Memory is the length of the serialized blob: a 32-byte header plus the bits. Figures:
`report/figures/phase1_bloom_frontier.png` and `phase1_bloom_shift_bloom_{url,words}.png`.

**Malicious URLs (n = 211,577), test split, mean of 5 seeds:**

| Target FPR | Memory | Bits/key | k | Measured FPR (± sd) | Single query | p99 | Batched | Build |
|---|---|---|---|---|---|---|---|---|
| 0.1% | 380.3 KB | 14.38 | 10 | 0.095% ± 0.007% | 1.75 µs | 3.6 µs | 0.61 µs | 0.11 s |
| 0.5% | 291.7 KB | 11.03 | 8 | 0.494% ± 0.023% | 1.98 µs | 4.5 µs | 0.68 µs | 0.14 s |
| 1% | 253.5 KB | 9.59 | 7 | 1.004% ± 0.033% | 2.19 µs | 5.3 µs | 0.64 µs | 0.13 s |
| 2% | 215.4 KB | 8.14 | 6 | 1.965% ± 0.030% | 2.25 µs | 7.3 µs | 0.55 µs | 0.13 s |
| 5% | 164.9 KB | 6.24 | 4 | 4.991% ± 0.084% | 2.55 µs | 6.7 µs | 0.81 µs | 0.15 s |

**English words (n = 370,105):** the same bits per key, so 665 / 510 / 443 / 377 / 288 KB at
0.1 / 0.5 / 1 / 2 / 5%. Measured FPR is within 3.5% of the target everywhere.

Findings:

1. **Memory sits on the bound.** At 1%, the filter uses 9.586 bits/key against
   ln(100)/ln²2 = 9.585. The header costs 0.001 bits/key.
2. **FPR is distribution-free.** Measured FPR divided by target, pooled over 5 seeds, is
   0.931–1.035 on test and on every shift set (unseen domains, top sites, PhiUSIIL, markov4).
   All 30 pooled 95% Wilson intervals contain the target. This is what a hash-based filter must
   do, and it also confirms the shift sets contain no keys. Learned filters will be judged
   against this flat line.
3. **Python timings are noisy.**
   - About 2.1 µs per single query and 0.6 µs per query batched.
   - p99 is 2–3× the mean.
   - Reject time ≈ query time, because over 99% of negatives are rejected at the first zero bit.
   - Single-query means drift by ±20% between runs, with no trend in k. Phase 5 timing needs an
     idle machine, repeats, and medians.

## 3. Phase 0 results: Fast PLBF Fig. 12(a) reproduction

**Setup.** The paper's own description of Fig. 12 is "construction time and false positive rate
with various N while the memory usage of the backup Bloom filters is fixed at 500 Kb and k is
fixed at 5".
- `PLBF_M`, `FastPLBF_M` and `FastPLBFpp_M` are imported **unmodified** from the pinned upstream
  repo. Subclasses only add timers.
- Scores come from LightGBM on the papers' 20 lexical URL features. It is trained on all keys plus
  80% of benign URLs (the paper's protocol); FPR is measured on the other 20% (62,197).
- M = 500,000 bits. N doubles from 8 to 8,192, and PLBF stops at 1,024 as in the paper.
- Figure: `report/figures/phase0_fastplbf_fig12a.png`. Raw rows:
  `results/phase0_fastplbf_fig12.csv`. Details: `experiments/phase0_fastplbf/README.md`.

| N | Test FPR (all three) | PLBF search | Fast PLBF search | Fast PLBF++ search | PLBF total | Fast PLBF total | Fast PLBF++ total |
|---|---|---|---|---|---|---|---|
| 8 | 1.640% | 0.001 s | 0.001 s | 0.001 s | 3.5 s | 4.2 s | 6.4 s |
| 16 | 1.548% | 0.006 s | 0.002 s | 0.001 s | 5.7 s | 5.0 s | 4.5 s |
| 32 | 1.531% | 0.045 s | 0.005 s | 0.005 s | 7.0 s | 4.3 s | 5.4 s |
| 64 | 1.582% | 0.37 s | 0.032 s | 0.009 s | 6.3 s | 6.3 s | 5.6 s |
| 128 | 1.524% | 3.2 s | 0.072 s | 0.016 s | 9.2 s | 5.0 s | 4.7 s |
| 256 | 1.580% | 25.8 s | 0.26 s | 0.041 s | 31.9 s | 6.2 s | 4.9 s |
| 512 | 1.587% | 216 s | 1.2 s | 0.10 s | 223 s | 7.2 s | 5.6 s |
| 1,024 | 1.577% | **1,578 s** | **4.7 s** | **0.20 s** | 1,584 s | 10.5 s | 6.3 s |
| 2,048 | 1.574% | – | 18.6 s | 0.46 s | – | 24.5 s | 7.3 s |
| 4,096 | 1.799% | – | 75.4 s | 0.86 s | – | 81.5 s | 7.1 s |
| 8,192 | 1.955% | – | 236 s | 0.90 s | – | 240 s | 3.7 s |

"Search" is the upstream `find_best_t_and_f`, the DP whose complexity the paper improves.
"Total" adds score segmentation and inserting the 211,577 keys into the upstream pure-Python
Bloom filters (3–7 s for every method).

Findings:

1. **The structures are identical, as claimed.** At every N where PLBF ran (8–1,024), fast PLBF
   *and* fast PLBF++ chose exactly PLBF's thresholds t and region FPRs f. Fast PLBF and
   fast PLBF++ also agree with each other at every N up to 8,192, so test FPRs match to
   the last digit. Zero false negatives in all 30 builds. The paper reports fast PLBF++ within
   1.0019× of PLBF on URLs; on our scores it was exact.
2. **Complexity is confirmed empirically.** Fitted slopes of search time vs N (for N ≥ 128) are:
   - PLBF: **N^2.99**
   - fast PLBF: **N^1.98**
   - fast PLBF++: **N^1.01**

   These match O(N³k), O(N²k) and O(Nk·log N + Nk²).
3. **Speed-ups at N = 1,024.** The search is **333×** faster (fast PLBF) and **≈7,900×** faster
   (fast PLBF++). Total construction is 151× and 253× faster. At N = 8,192, fast PLBF searches in
   236 s and fast PLBF++ in 0.9 s.
4. **Compared with the paper.**
   - **Test FPR:** 1.52–1.64% for N ≤ 2,048, essentially flat from N = 16 on. Differences of
     ±0.05% are about one standard deviation on 62k negatives. The paper's plot shows
     ≈1.39–1.47%, falling slowly with N. (The rise at N ≥ 4,096 is item 5.)
   - **Why our FPR is slightly higher:** a different model and features, deduplicated keys, and
     the upstream smoothing change.
   - **Absolute times:** our PLBF search (≈1,470 s scaled to N = 1,000) is ≈7× slower than the
     paper's ≈200 s. Our fast PLBF search (4.7 s) is ≈2.5× slower than the paper's "<2 seconds".
     Our fast PLBF++ search (0.2 s) is under that bound. The paper does not state its hardware.
   - **Our speed-up ratios are larger than the paper's 50.8× / 63.1×** (total, N = 1,000),
     because the O(N³) term dominates more on our machine.
   - **Upstream DP code:** it is unchanged since the paper-era commit, apart from imports and
     count smoothing.
5. **The one gap, found and explained: FPR rises at N ≥ 4,096.**
   - **Cause.** Upstream commit 11d1fba (2025-06-25, after the paper) adds one pseudo-count to
     every score segment. At N = 8,192, 3,190 segments contain no training negative. The
     pseudo-counts dominate there, and the top region boundary moves from 0.847 to 0.915.
   - **Control.** Rebuilding with the paper-era raw counts
     (`experiments/phase0_fastplbf/smoothing_ablation.py`, the yellow line in the figure) keeps
     FPR flat: 1.50% at N = 4,096 and 1.52% at N = 8,192.

     | N | Segments with no training negative | FPR, upstream HEAD (add-one) | FPR, paper-era counting |
     |---|---|---|---|
     | 256 | 1 | 1.581% | 1.518% |
     | 1,024 | 36 | 1.577% | 1.606% |
     | 2,048 | 219 | 1.574% | 1.609% |
     | 4,096 | 946 | **1.799%** | 1.502% |
     | 8,192 | 3,190 | **1.955%** | 1.523% |

   - **For our own PLBF port (Phase 4):** use raw counts with a small Laplace/Jeffreys prior
     scaled to the sample size, not a fixed +1 per segment, and test FPR against N.

## 4. Phase 2 results: data

Full details and rationale are in `docs/data.md`.

| | URL dataset | Words dataset |
|---|---|---|
| Raw | 651,191 rows (428,103 benign, 96,457 defacement, 94,111 phishing, 32,520 malware) | 370,105 words |
| Cleaning | whitespace removed, scheme and host lowercased, trailing slashes stripped; 12,233 duplicate rows merged; 8 label conflicts resolved as keys | lowercase alphabetic |
| Keys | **211,577** (95,308 defacement, 92,624 phishing, 23,644 malware, 1 both) | **370,105** |
| Negatives train / val / test | 233,239 / 77,746 / 77,746 | 240,000 / 80,000 / 80,000 (uniform + order-2 Markov) |
| Shift sets | `unseen_domains` 38,650 (10,503 held-out domains); `top_sites` 99,016 (Tranco top-100k); `phiusiil_2024` 134,850 (2024 legit homepages) | `markov4` 100,000 (order-4 Markov non-words) |

Findings:

1. **Surface artifacts separate the classes.** 66.7% of keys have a scheme vs 8.3% of
   negatives, and 48.8% vs 3.1% have a `www.` host. Every raw defacement URL has a scheme. The
   `phiusiil_2024` set (100% `https://www.`) is the stress test for this
   (`report/figures/phase2_url_artifacts.png`).
2. **Our splits give usable FPR resolution.** 77,746 test negatives mean about 78 false
   positives at 0.1% FPR (±11%). CLBF's 10,000 test queries mean about 10 (±32%).
3. **Deduplication changes the key count vs the papers** (211,577 vs 223,088). This matters when
   comparing absolute memory with published numbers: expect about 5% less memory at equal
   bits per key.

## 5. Phase 0 findings from the reading that change how we work

Full notes with citations: `docs/paper_protocols.md`.

1. **The CLBF code is C++, not Python, and it follows arXiv v2 (Aug 2026).**
   - It uses XGBoost max_depth 4 with 100 rounds, a 90/10 train/calibration split, and 10,000
     test non-keys.
   - It measures model size as the serialized XGBoost file (from the code; the paper does not
     say).
   - The "ICLR 2025" venue in our plan could not be verified (OpenReview returned 403). Cite it
     as arXiv 2502.03696 unless it is confirmed.
2. **The papers disagree on memory accounting.**
   - PLBF: pickle size plus theoretical c = 1 filters.
   - Fast PLBF: LightGBM plus formula-sized backups, and its ablations exclude the model.
   - CLBF: serialized XGBoost plus formula-sized filters.
   - Our rule (serialized bytes of everything, real bit arrays) is stricter than all of them. So
     "reproduce the curves" in Phase 5 needs a formula-based column next to the real-bytes one,
     to separate protocol gaps from implementation gaps.
3. **Splits differ.**
   - PLBF: 40/60.
   - Fast PLBF: 80/20, no validation set, and its repo's default is 30/70.
   - CLBF v2: 90/10 plus 10k test.
   - The Fast PLBF repo also gained count smoothing after the paper.
4. **The sandwiching paper's worked example is inconsistent with its own Eq. (2).** The equation
   gives b₂* ≈ 4.78 bits/key where the text says "≈ 6". Implement Eq. (2) directly.
5. **Timing is not comparable across languages.** CLBF reports reject time in ns from C++. Ours
   is measured in Python. Compare methods within our library, and treat any C++ comparison
   separately.

## 6. Decisions (confirmed 27 Sep 2026)

1. **Split protocol: confirmed.** We use 60/20/20 after a 10% domain holdout for all main
   results. Paper-specific protocols appear only inside reproduction scripts (as done for Fast
   PLBF). CLBF's 10k test set was rejected as too coarse at 0.1% FPR.
2. **Deduplicated keys (211,577): confirmed.** Deduplication is correct for a set data
   structure. We report the difference from the papers' 223,088 raw rows.
3. **Keep the scheme and `www.` in the keys: confirmed.** A scheme-stripped variant stays
   available as a cheap ablation for idea 3 (shift robustness).
4. **Second dataset, words vs generated non-words: confirmed.** EMBER (1.6 GB, needs the
   `ember` + LIEF toolchain) is only worth adding later if we want a second
   paper-comparable dataset.
5. **Model size is now an experiment, not a fixed choice.** Every model is serialized two ways
   and both sizes are recorded:
   - its library's **native** format (LightGBM text dump, XGBoost UBJSON, PyTorch
     `state_dict`), and
   - a **compact** format we control (binary tree export, or int8/float16 NumPy arrays).

   The memory–FPR curves are then reported for both. This measures how much of the learned
   filter's advantage depends on the model format. It also feeds idea 1 (compression-aware
   optimization) directly.

## 7. Next steps

**Now → week-3 milestone ("first memory-vs-FPR curve")**

Phase 3 update: the Phase 0-feature `GBDTModel`, native serialization and compact binary
tree export are implemented. Fixed-seed 2 / 13 / 56 / 280-tree models (31 leaves, lr 0.1)
cover the approximate native-size budgets below; results are in `results/gbdt_url_sizes.csv`.
The compact format retains float64 thresholds and leaves rather than quantizing them;
feature IDs, child indices and prediction data replace the native text metadata.
The comparison uses only keys, training negatives and validation negatives. Native and
compact per-tree prefix probabilities are now available (first d trees, including the
initial bias; d ranges from 1 to the fitted tree count). The shared learned-filter
frontiers still depend on Person B's filter implementation.

Person A model-track update: char CNN, one-layer char GRU and tiny Transformer are
implemented with CPU PyTorch training and NumPy inference. Shared encoding preserves
printable ASCII case, maps other characters to unknown, and truncates at 128 characters.
Native `state_dict` and compact weight-only INT8 NumPy serialization both count actual
blob bytes. Compact restoration dequantizes to float32, so storage savings are not
integer-kernel speedups or a claim about runtime RAM. A width-32 Transformer exceeds
the 10 KB regime; the closest sensible model is retained.

`experiments/configs/models_url.yaml` defines the reproducible seed-0 CPU pilot:
2,048 keys + 2,048 training negatives, three neural epochs, and evaluation on separately
sampled 4,096 set keys + 4,096 validation negatives. Key samples may overlap training;
training-key recall is also recorded. `results/models_url.csv` and
`report/figures/phase3_model_quality.png` compare classifier quality, storage and latency;
`results/gbdt_url_prefix.csv` contains prefix diagnostics. These pilot results supplement
the full-data GBDT table, without replacing it or using test/shift negatives. The user's
model-phase scope also requested magnitude pruning: 50% and 80% on each 50 KB neural
model. Both current formats remain dense, so zeros save no bytes. Distillation was not
part of this document's original task list and remains explicitly optional/deferred.
Training these families to convergence and multiple-seed estimates remain later
evaluation work; this pilot does not establish a learned-filter winner.
At score 0.5, the pilot's compact 2-tree GBDT achieves 82.76% sampled set-key recall
with 11.43% validation classifier FPR in 1,601 bytes. The largest CNN achieves about
87.8% recall with 7.6% FPR; wider models do not consistently improve this short run.
INT8 aggregate metrics change little, but GRU worst-case score changes reach 0.557;
calibration must use the exact restored representation. Dense pruning reduces quality
without reducing bytes, and is not selected as an improvement. See the CSV for all
thresholds and both formats; these are classifier results, not learned-filter FPRs.

- **A: `lbf/models/features.py` and `gbdt.py`.**
  - Features: the plan's handcrafted set (length, entropy, digit ratio, dots, IP, TLD,
    suspicious tokens), plus the 20 paper features already in
    `experiments/phase0_fastplbf/make_scores.py`.
  - **Two serializers per model (decision 5).**
    - **Native:** the library's own dump.
    - **Compact:** a binary tree export. For example, per node: feature id (uint8), threshold
      (float32 or a uint16 bin), child index, and an int8 or float16 leaf value.
    - `size_bytes(fmt)` returns either, and benchmark rows record both.
  - Size variants at about 10 / 50 / 200 / 1000 KB, chosen by trees × leaves.
  - Also expose per-tree prefix scores, `score_prefix(x, d)`. CLBF treats each boosting round
    as a cascade stage, so this interface decision affects both people.
- **B: `lbf/filters/lbf.py` (basic LBF) and `lbf/optimize/threshold.py`.**
  - A τ sweep on **val** negatives, with backup = our `BloomFilter`, and memory = model +
    backup bytes.
  - Property tests: zero false negatives with any model, and a `HashStubModel`-driven LBF never
    beats a plain BF.
- **Both:** add `lbf` to the benchmark registry and run the GBDT sizes × τ on the URL val
  split, once with native and once with compact model bytes. Those are the first two
  frontiers, plotted against the §2 baseline.

**Weeks 4–7 (plan Phases 3–4)**

- **B, PLBF:** port the Fast PLBF DP into `lbf/optimize/partition.py` using NumPy.
  - The upstream pure-Python PLBF needs 25.8 s at N = 256, versus 0.26 s for fast PLBF.
  - Support both objectives (target F, and budget M).
  - Use real `BloomFilter` backups.
  - Validate it by getting identical t and f to the upstream code on the Phase 0 score file.
- **B, sandwiched and Ada-BF:** sandwiched LBF via Mitzenmacher Eq. (2); Ada-BF with the (g, c)
  search.
- **B, CLBF:** port `src/clbf/find_optimal_parameters.h` (≈1,150 lines of C++) on top of the
  PLBF DP.
  - Start by week 5, as the plan says.
  - Get reference numbers by running the authors' Docker pipeline (WSL2) on the URL dataset.
- **A, neural models:** char CNN, char GRU and tiny transformer (PyTorch), exported to NumPy for
  timing, with int8 quantization. Produce the accuracy-per-byte plot.
- **Both:** a `scheme-stripped` ablation of the URL dataset, and a first look at shift ratios
  for the learned filters. Report shift sets only in Phase 5; use val for development.

**Risks raised by this phase**

- **Model size.** The 353 KB text dump shows that model format and size decide the outcome.
  This is good motivation for idea 1 (compression-aware optimization).
- **Python latency.** The model forward pass will dominate reject time. Export to NumPy and
  batch, as the plan already says.
- **Guarded test set.** It has been opened twice so far: both Phase 1 classic-BF runs, which
  have nothing to tune. Keep it that way until Phase 5.

## 8. Reproduce

```bash
bash scripts/fetch_third_party.sh
python -m lbf.data.prepare all
pytest -q
python -m lbf.eval.benchmark experiments/configs/bloom_url.yaml --overwrite
python -m lbf.eval.benchmark experiments/configs/bloom_words.yaml --overwrite
python -m lbf.eval.plots
python experiments/phase0_fastplbf/make_scores.py
python experiments/phase0_fastplbf/reproduce_fig12.py
```
