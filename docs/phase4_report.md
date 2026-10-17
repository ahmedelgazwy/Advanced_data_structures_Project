# Phase 4: learned filter variants (Person B), results and next steps

12 Oct 2026. Implementation details and design rules are in `docs/filters.md`.

## Summary

- **All five learned variants are implemented and tested:** basic LBF, sandwiched LBF, PLBF
  (fast PLBF), Ada-BF and CLBF. There are 161 tests in total.
  - They include property tests that no key is ever lost, under lossy compact models, under
    batch-vs-single score drift, and with heavily tied scores.
  - All 535 committed benchmark rows (495 in `lbf_url_dev.csv`, 40 in `clbf_url_dev.csv`)
    have **zero false negatives**, and measured FPR is on target.
- **PLBF reproduces the authors' Fast PLBF exactly** (identical partitions and FPRs) and is
  about 20× faster.
- **CLBF is a port of the authors' C++ optimizer.** The port exposed a normalisation flaw in the
  reference: on easily separable data, its water-filling step could output a plan that accepts
  every query. It is fixed and covered by a test.
- **On malicious URLs, every learned variant beats the classic Bloom filter by 37–72%.**
  - CLBF is best at every target (57–72% less memory with the compact model).
  - PLBF and Ada-BF come within 2–4% of CLBF.
  - Basic and sandwiched LBF are clearly behind.
- **The model's storage format matters as much as the filter design.** A model stored in its
  native LightGBM format loses to the classic filter beyond about 56 trees. The same model in
  Ruben's compact format stays well below it.

## Results: malicious URLs (development protocol)

**How these numbers were made.**
- Thresholds are tuned on a fixed half of the validation negatives, and FPR is measured on the
  other half (38,873 negatives). The test split stays closed.
- The model is Ruben's GBDT (20 lexical features) at 2 / 13 / 56 / 280 trees, fitted on keys +
  training negatives. For each variant and target, the smallest-memory size is shown. Memory is
  known at build time, so this choice does not use the evaluation half.
- Results are means of 3 hash seeds.
- CLBF uses a 280-tree candidate model and stores only its chosen depth-d prefix (λ = 1).
  At 1% with compact storage, the candidate is 222,889 bytes, but the retained 4-tree model
  is 3,193 bytes. CSV `model_bytes` records the candidate; `details.model_bytes` records the
  stored prefix. Total `memory_bytes` counts the stored prefix and all filters.
- Memory is real serialized bytes: model + every Bloom filter.

**Total memory (KB), compact model format:**

| Target FPR | Classic BF | Basic LBF | Sandwiched | PLBF | Ada-BF | CLBF |
|---|---|---|---|---|---|---|
| 0.1% | 380.3 | 221.1 | 215.6 | 169.6 | 169.5 | **163.6** |
| 0.5% | 291.7 | 138.3 | 138.3 | 113.7 | 116.4 | **111.1** |
| 1% | 253.5 | 111.0 | 111.0 | 93.3 | 94.8 | **90.8** |
| 2% | 215.4 | 89.9 | 90.0 | 72.3 | 72.6 | **70.6** |
| 5% | 164.9 | 62.1 | 62.2 | 47.6 | 47.8 | **46.9** |

**Native model format** (same models, LightGBM text): basic LBF 239 / 125 KB, PLBF 181 / 103 KB,
Ada-BF 183 / 105 KB, CLBF 175 / 99 KB, at 0.1% / 1%.

Figures:
- `report/figures/phase4_url_frontier.png`: memory vs measured FPR, compact vs native.
- `report/figures/phase4_url_model_format.png`: memory at 1% vs model size, per variant.
- `report/figures/phase4_clbf_lambda.png`: CLBF memory vs reject cost.

Findings:

1. **Small models win on this dataset.**
   - The best size is 13 trees at 0.1–1% and 2 trees at 2–5%.
   - At 56+ trees the model costs more than it saves.
   - In native format, 2 trees gives the smallest memory for the four fixed-depth variants,
     but 13 trees also beats the classic filter at every target (e.g. PLBF: 131.6 KB vs
     253.5 KB at 1%). The 56-tree native models lose at 0.5–5% but still beat it at 0.1%;
     280-tree native models lose at every target. CLBF instead stores a selected prefix.
   - This is the native-vs-compact experiment we agreed on. It is a direct motivation for idea 1
     (compression-aware optimization).
2. **CLBF wins, but by only 2–4% over PLBF on URLs.** The CLBF paper reports up to 17–24% on its
   datasets.
   - On URLs, CLBF's advantage comes from using a short, cheap prefix: d = 1–12 trees of the
     280.
   - Coarse lexical features leave little for deeper cascades to exploit.
   - Phase 5 should check this against the authors' C++ on the same data.
3. **The sandwich rarely pays off.** The initial filter is mostly dropped, so sandwiched ≈ basic
   LBF. That agrees with the Ada-BF paper's observation on URLs.
4. **CLBF trades memory for faster rejection** (λ sweep at F = 0.1%; reject cost = expected
   trees evaluated per negative query, independent of hardware):

   | λ | 0 | 0.5 | 0.9 | 0.99 | 0.999 | 1 |
   |---|---|---|---|---|---|---|
   | compact: memory (KB) | 380 (plain BF) | 230 | 184 | 167 | 164 | 164 |
   | compact: trees / negative | 0 | 0.06 | 0.50 | 1.37 | 3.0 | 10.5 |

   At λ = 0.5 a trunk filter rejects almost every negative before any tree is evaluated, using
   40% less memory than the classic filter.

## Bugs found and fixed along the way

- **CLBF reference water-filling.**
  - The reference adds 1e-3 pseudo-counts, so key shares sum to slightly more than 1.
  - Its `1 − G_sat` normalisation can then reach 0 and set every region to FPR 1.
  - We normalise by the remaining key share and reject plans that miss the target.
- **Ties on coarse features.**
  - Thousands of URLs share identical feature vectors, so they get identical scores.
  - Our safety margin (keys near a boundary are stored on both sides) treated exact ties as
    "near", and a 9-stage CLBF stored the same ~30k keys in six filters: 3× its planned
    memory.
  - Thresholds are now moved into the gap between distinct scores, which leaves the planned
    split unchanged. Built sizes now match plans within ~1%.

## Caveats

- These are development numbers on validation data; the final Phase 5 run uses the test split
  and the shift sets.
- The model seed is fixed (0). Seeds vary hashing only, so the ±std reflects hashing alone.
- Python query times are dominated by URL feature extraction (~1 ms per query). Measured reject
  times do not yet show real differences between variants, and Python CLBF evaluates all d trees
  per query.
- Neural models have not been run through the filters yet. They need full-data training first.
  Every variant except CLBF accepts any `lbf.models.Model`.

## Next steps

**Person B (filters)**
1. **Phase 5 reproduction.**
   - Run the authors' CLBF C++ pipeline (Docker / WSL2) on the URL dataset.
   - Compare its curve with ours, using the formula-memory column to separate protocol gaps from
     implementation gaps.
   - Reproduce the PLBF curve under Fast PLBF's 80/20 protocol.
2. **The words dataset:** the same benchmark configs with `dataset: words` (string keys, where
   character models should help).
3. **Final benchmark:** `eval.split: test` with all shift sets: memory/FPR frontiers plus
   robustness ratios. This is the first legitimate opening of the test set.
4. **Idea 1 (compression-aware optimization).** `prefix_sizes(fmt)` already gives the per-tree
   byte cost to the CLBF DP. Next, let the DP choose, per stage, between native, compact and
   quantized trees.

**Person A (models)**
1. **Fast single-query scoring.**
   - Today one URL costs ~1 ms in feature extraction, against ~2 µs for a Bloom filter.
   - Fixing it makes reject-time comparisons meaningful.
   - It also enables lazy tree-by-tree CLBF queries, which realise the early-exit savings.
2. **A smaller compact GBDT format.** Leaves and thresholds are float64 today. float16 leaves
   and uint8/uint16 binned thresholds could halve model bytes, which the results show is where
   the savings are.
3. **Full-data neural models (CNN/GRU/Transformer).** Every filter except CLBF accepts them
   directly: add `{family: char_cnn, ...}` to `models:` in a config.
