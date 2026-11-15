# Phase 5: reproduction, final benchmark and idea 1 (Person B), results

8 Nov 2026; round 2 added 14 Nov. Filter design: `docs/filters.md`. Development results: `docs/phase4_report.md`.
Every table here is produced by `python -m lbf.eval.tables <url|words> [--final]`, and every
figure by `python -m lbf.eval.plots`.

## Summary

- **The test set was opened exactly once per dataset**, by the frozen configs `final_url` and
  `final_words`. `results/test_access.log` has two entries, one per dataset. The configs were not
  changed after the runs started, and no config was re-run.
- **Zero false negatives** in all 14,145 new rows. Measured FPR is on target (details in
  [Sanity checks](#sanity-checks)).
- **Malicious URLs, test split: learned filters use 71–84% less memory than a Bloom filter.**
  - The smallest filters are PLBF and Ada-BF with a small neural model: 56 KB at 1%, against
    254 KB for the Bloom filter, or 2.13 vs 9.59 bits per key.
  - With GBDT models only, the saving is 60–72%. CLBF, PLBF and Ada-BF are within about 3% of
    one another (CLBF 84.5 KB at 1%).
- **The smallest filter is not the fastest.** The memory-optimal URL filter at 1% uses a
  character GRU and costs about 2.3 ms per query on the server. A character CNN gives 74 KB at
  0.15 ms, and a q8 GBDT gives 85 KB at 0.12 ms.
- **Every learned filter breaks under distribution shift. The Bloom filter does not.**
  - On 2024 legitimate URLs (PhiUSIIL, 100% `https://www.…`), every learned filter accepts
    every query (FPR = 100%).
  - On top sites and unseen domains, filters with neural models reach 1.6–3.7× the test FPR.
    Filters with GBDT models stay at 0.6–2.0×.
  - The Bloom filter stays at 1.0× on every shift set.
- **Idea 1 (CLBF chooses its tree storage format) works, but the ceiling is low.**
  - The `auto` format selection beats the compact format by 2–8% and Ruben's `quantized` format
    by 1–2%.
  - It always picked uniform q8, never a per-tree mix.
  - The optimizer leaves out about 100 B of fixed cost per stage filter. That makes deep
    cascades up to 4.7% larger than planned, and at one target `auto` is beaten by plain q16.
- **Idea 1, round 2 (Nov 8) fixes this and settles idea 1.** See
  [the round-2 section](#idea-1-round-2-exact-clbf-cost-model-compact-framing-ablation).
  - Compact filter framing and an exact cost model put planned memory within 0.1% of the built
    filter.
  - The revised CLBF is the smallest GBDT-based filter at every URL target: 146.6 KB at 0.1%
    and 83.1 KB at 1%, 0.7–2.7% below PLBF and Ada-BF.
  - The ablation shows where CLBF's saving comes from: final regions (+25–37% without them) and
    choosing the depth (up to 2.2× with the whole model). At λ = 1 its trunk filters are never
    used.
  - λ = 0.999 is the better setting. On words it rejects 48× faster at identical memory.
- **Words:** learned filters save only 11–26% over a Bloom filter (the model is weak, AUC ≈ 0.85),
  and the basic LBF does not beat it at all.

## How these numbers were made

- **Final runs (`final_url`, `final_words`).**
  - Thresholds and partitions are tuned on the full validation split.
  - FPR is measured on the test negatives: 77,746 for URLs, 80,000 for words.
  - The same filters are then queried on every shift set.
  - Results are means over 5 hash seeds; the model seed is fixed at 0.
- **Every model size and storage format is built:**
  - GBDT with 2 / 13 / 56 / 280 trees, in native, compact, `quantized`, q16 and q8 formats;
  - Ruben's character CNN, GRU and tiny transformer (URLs only), native and compact.
- **Model choice is by memory only.** For each variant and target, the table shows the
  configuration with the least mean memory. Memory is known at build time, so this choice never
  looks at the test FPR.
- **Development runs (`clbf_words_dev`, `idea1_url_dev`, `idea1_words_dev`)** tune on one half of
  the validation negatives and measure on the other half, as in Phase 4.
- **Memory** is real serialized bytes: the stored model plus every Bloom filter. For CLBF, only
  the depth-d prefix of the 280-tree candidate model is counted.
- **Machine.** All runs in this report were made on the department server: 2 × Intel Xeon Gold
  6226R, Linux, Python 3.11, commit 39e8d1f, one core per run. The URL and words chains ran in
  parallel and took 4.4 h and 5.3 h.

> **Query times come from the server, not from the development machines.** The Phase 3–4
> timings were recorded on a Windows laptop (Intel) and an Apple-silicon Mac. The same model is
> about 2–2.6× slower per query on the server (GRU: 1.27 ms on the Mac, 2.3 ms here). Compare
> times only within this report.

## Reproduction: the authors' CLBF pipeline vs ours (URL data)

The authors' C++ pipeline was run in Docker on the same keys. Results are in
`results/authors_clbf.csv`; the figure is `report/figures/phase5_authors_comparison.png`.

**Bits per key at each target FPR:**

| | 0.1% | 0.5% | 1% | 2% | 5% |
|---|---|---|---|---|---|
| Authors' Bloom filter | 14.38 | 11.03 | 9.59 | 8.14 | 6.24 |
| Our Bloom filter | 14.38 | 11.03 | 9.59 | 8.14 | 6.24 |
| Authors' PLBF (full 100-round XGBoost) | 9.06 | 7.08 | 6.38 | 5.73 | 4.93 |
| Our PLBF, native / compact model | 6.85 / 6.41 | 4.81 / 4.30 | 3.90 / 3.53 | 3.06 / 2.73 | 2.13 / 1.80 |
| Authors' CLBF (best depth) | 6.71 | 4.84 | 4.01 | 3.20 | 2.27 |
| Our CLBF, native / compact model | 6.62 / 6.19 | 4.59 / 4.20 | 3.73 / 3.43 | 2.90 / 2.67 | 2.00 / 1.77 |
| *Our CLBF, test split, `auto` format* | *5.73* | *3.95* | *3.19* | *2.53* | *1.74* |

The first six rows are development numbers. The last row is the final test result, for
reference.

Findings:

1. **The Bloom filters match exactly**, so key sets and memory accounting agree.
2. **Our CLBF uses 1–12% fewer bits per key than the authors'**, even with the native model
   format. Most of the gap comes from our model choice by memory and from compact storage.
3. **The authors' PLBF loses mainly because it must carry the full 100-round model.** With a
   model-size choice, PLBF comes within 2–4% of CLBF (Phase 4).

**Protocol differences** (these explain part of the gap, so a curve-for-curve match is not
expected):

| | Authors | Ours |
|---|---|---|
| Keys | 223,088 raw malicious rows (duplicates included) | 211,577 unique malicious URLs after normalization |
| Test negatives | 10,000 drawn at random from the benign URLs | 77,746 from a 60/20/20 split, after holding out 10% of benign domains |
| Model | XGBoost, eta 0.3, 100 rounds, depth 2 / 4 / 8 | LightGBM, 2 / 13 / 56 / 280 trees, 20 lexical features |

## Main benchmark: malicious URLs (test split, 5 seeds)

**Total memory, KB (measured test FPR), smallest configuration per target:**

| | 0.1% | 0.5% | 1.0% | 2.0% | 5.0% |
|---|---|---|---|---|---|
| Bloom filter | 380.3 (0.09%) | 291.7 (0.49%) | 253.5 (1.00%) | 215.4 (1.96%) | 164.9 (4.99%) |
| LBF | 160.5 (0.11%) | 96.4 (0.51%) | 76.0 (1.03%) | 56.8 (2.11%) | 35.6 (5.05%) |
| Sandwiched LBF | 160.5 (0.11%) | 96.4 (0.51%) | 76.0 (1.03%) | 56.8 (2.11%) | 35.6 (5.06%) |
| PLBF | 111.6 (0.10%) | 72.7 (0.48%) | **56.3** (1.07%) | **41.6** (2.07%) | 26.3 (5.05%) |
| Ada-BF | **108.9** (0.10%) | **71.6** (0.51%) | 56.5 (1.08%) | 41.7 (2.06%) | **26.2** (5.03%) |
| CLBF (GBDT only) | 151.5 (0.11%) | 104.4 (0.55%) | 84.5 (1.04%) | 66.8 (2.05%) | 46.0 (4.98%) |

**Bits per key:**

| | 0.1% | 0.5% | 1.0% | 2.0% | 5.0% |
|---|---|---|---|---|---|
| Bloom filter | 14.38 | 11.03 | 9.59 | 8.14 | 6.24 |
| LBF / sandwiched | 6.07 | 3.64 | 2.87 | 2.15 | 1.35 |
| PLBF | 4.22 | 2.75 | 2.13 | 1.57 | 0.99 |
| Ada-BF | 4.12 | 2.71 | 2.14 | 1.58 | 0.99 |
| CLBF | 5.73 | 3.95 | 3.19 | 2.53 | 1.74 |

**Chosen models:**

| | 0.1% | 0.5% | 1.0% | 2.0% | 5.0% |
|---|---|---|---|---|---|
| LBF, sandwiched | transformer, compact | transformer, compact | transformer, compact | GRU, compact | GRU, compact |
| PLBF, Ada-BF | transformer, compact | transformer, compact | GRU, compact | GRU, compact | GRU, compact |
| CLBF | d=59 of 280, q8 (`auto`) | d=17, q16 | d=17, q8 (`auto`) | d=15, q8 (`auto`) | d=3, q8 (`auto`) |

Figure: `report/figures/final_url.png`. The left panel is the test frontier; the right panel shows
FPR under shift.

### GBDT vs neural models

**GBDT-only frontier (KB at target):**

| | 0.1% | 0.5% | 1.0% | 2.0% | 5.0% |
|---|---|---|---|---|---|
| LBF | 185.6 | 124.3 | 102.2 | 83.2 | 59.7 |
| PLBF | 152.5 | **103.9** | 84.9 | **66.5** | **45.8** |
| Ada-BF | **150.7** | 105.1 | 87.1 | 68.5 | 46.6 |
| CLBF | 151.5 | 104.4 | **84.5** | 66.8 | 46.0 |

Figure: `report/figures/final_url_gbdt.png`, the same panels as `final_url.png` with every
variant restricted to GBDT models (like for like with CLBF).

**PLBF memory (KB) and query time per model family:**

| Model | 0.1% | 1% | 5% | Mean query time (server) |
|---|---|---|---|---|
| GBDT (best size and format) | 152.5 | 84.9 | 45.8 | 118 µs (q8/q16), 231 µs (compact) |
| Character CNN | 163.1 | 73.6 | 31.9 | 150 µs |
| Tiny transformer | **111.6** | 58.4 | 33.7 | 387 µs |
| Character GRU | 144.4 | **56.3** | **26.3** | 2,336 µs |
| *Bloom filter (no model)* | *380.3* | *253.5* | *164.9* | *1.0 µs* |

Findings:

1. **Neural models give 28–43% smaller filters than the best GBDT filter** (108.9 vs 150.7 KB at
   0.1%; 56.3 vs 84.5 KB at 1%; 26.2 vs 45.8 KB at 5%). They learn from the raw characters
   instead of 20 hand-made features, and in compact form they are only a few KB.
2. **The smallest filter is not the fastest.**
   - The GRU wins on memory at 1–5% but is about 20× slower per query than a GBDT.
   - The CNN is the best compromise: 13% smaller than the best GBDT PLBF at 1%, at a similar
     query time.
   - Choosing models by memory only (the agreed protocol) picks the GRU; a deployment with a
     latency budget would pick differently.
3. **With GBDT models, CLBF no longer wins clearly.**
   - On development data with compact models, CLBF led PLBF by 2–4%.
   - On test, with quantized storage available to every variant, the gap shrinks to under 1%
     in either direction.
   - Cheap trees reduce CLBF's main advantage, which is storing only a short prefix of a large
     model.
4. **CLBF evaluates the fewest trees per query.**
   - Lazy evaluation gives CLBF with a compact model the lowest reject time of the GBDT filters:
     67 µs at 1%, against 230 µs for PLBF.
   - The quantized CLBFs keep up to 59 trees, which raises that cost to about 125 µs at 1% (see
     [Idea 1](#idea-1-compression-aware-clbf)).

### Model storage format

**PLBF with 13 or 56 trees by storage format (development data, KB at target):**

| Format | 0.1% | 0.5% | 1.0% | 2.0% | 5.0% |
|---|---|---|---|---|---|
| native | 207.9 | 152.1 | 131.6 | 112.8 | 91.8 |
| compact | 169.6 | 113.7 | 93.3 | 74.5 | 53.5 |
| q32 | 157.2 | 107.0 | 86.5 | 67.8 | 46.8 |
| q16 (same scores as `quantized`) | 153.7 | 105.8 | 85.7 | 66.9 | 46.0 |
| q8 | **152.0** | **104.3** | **85.4** | **66.6** | **45.6** |

**On test, each variant at its smallest configuration within one format family (KB at 1%):**

| | native | compact | `quantized` | q16 | q8 |
|---|---|---|---|---|---|
| PLBF (GBDT or neural) | 62.7 | **56.3** | 86.1 | 85.2 | 84.9 |
| CLBF (GBDT) | 97.8 | 90.7 | 86.0 | 84.8 | **84.5** |

The quantized formats exist only for GBDT models, which is why the neural models' compact
format wins for PLBF.

Findings:

1. **Native LightGBM storage costs 23–72% extra memory for PLBF** (development data, relative to
   compact). That is enough to give away most of the learned-filter advantage at loose targets.
2. **Below compact, the gains are small and shrink with each step:**
   - compact to q32 saves 6–13%;
   - q32 to q16 saves 1–2%;
   - q16 to q8 saves 0.3–1.4%.
   The model is already a small part of the total memory.
3. **q8 never changes the measured FPR noticeably.** Lower-precision trees change the scores
   slightly, but every filter tunes its thresholds on the scores of the stored model, so zero
   false negatives still holds.

## Robustness under distribution shift (URL)

Measured FPR on each shift set, for each variant's configuration chosen on the test
distribution. The ratio to the test FPR is in brackets.

**At target 0.1%:**

| | test | PhiUSIIL 2024 | top sites | unseen domains |
|---|---|---|---|---|
| Bloom filter | 0.09% | 0.10% (1.0×) | 0.10% (1.1×) | 0.09% (1.0×) |
| LBF | 0.11% | 100% (913×) | 0.05% (0.4×) | 0.26% (2.4×) |
| Sandwiched LBF | 0.11% | 100% (892×) | 0.05% (0.4×) | 0.26% (2.3×) |
| PLBF | 0.10% | 100% (997×) | 0.35% (3.4×) | 0.26% (2.6×) |
| Ada-BF | 0.10% | 100% (989×) | 0.31% (3.1×) | 0.26% (2.5×) |
| CLBF | 0.11% | 100% (941×) | 0.16% (1.5×) | 0.08% (0.8×) |

**At target 1%:**

| | test | PhiUSIIL 2024 | top sites | unseen domains |
|---|---|---|---|---|
| Bloom filter | 1.00% | 1.01% (1.0×) | 1.01% (1.0×) | 0.98% (1.0×) |
| LBF | 1.03% | 100% (97×) | 2.08% (2.0×) | 1.63% (1.6×) |
| Sandwiched LBF | 1.03% | 100% (97×) | 2.08% (2.0×) | 1.61% (1.6×) |
| PLBF | 1.07% | 100% (93×) | 3.45% (3.2×) | 2.14% (2.0×) |
| Ada-BF | 1.08% | 100% (92×) | 4.01% (3.7×) | 2.15% (2.0×) |
| CLBF | 1.04% | 100% (96×) | 2.07% (2.0×) | 0.79% (0.8×) |

Findings:

1. **PhiUSIIL breaks every learned filter, as the data analysis predicted.**
   - All 134,850 of its legitimate URLs are written `https://www.…`.
   - In our training data, a scheme and `www.` mark mostly malicious URLs: 61% of keys start
     with `http://`, against 8% of benign URLs (`docs/data.md`).
   - The models put every PhiUSIIL URL in the "key" region, so every query passes.
   - No threshold tuned on the original distribution can protect against this. The filter would
     need shifted negatives or a monitor (idea 3).
2. **Milder shifts cost 1.5–4×.** PLBF and Ada-BF suffer most on top sites (3–4×).
3. **On milder shifts, robustness depends on the model, not the filter design.** CLBF looks the
   most robust above (0.8× on unseen domains), but only because it is the one variant that
   always uses a GBDT. Restricting every variant to GBDT or to neural models (configurations
   chosen on test, 1% target) gives:

   | Ratio to the test FPR | top sites | unseen domains |
   |---|---|---|
   | GBDT models, all five variants | 0.6–2.0× | 0.7–0.8× |
   | Neural models, four variants | 2.0–3.7× | 1.6–2.0× |

   The 20 lexical features generalize to new domains. The character models learn domain
   strings and lose part of their advantage when the domains change. **The neural models' 28–43%
   memory saving costs robustness.** A choice that has to hold up under shift should weigh
   this.
4. **The Bloom filter is shift-invariant by construction:** its FPR does not depend on which
   negatives are queried.

These ratios are the baseline for idea 3 (shift robustness).

## Idea 1: compression-aware CLBF

The CLBF dynamic program now chooses, per stage, how each tree is stored (q32, q16 or q8), and
pays that tree's real byte cost (`model_format: auto`, `docs/filters.md`).

**CLBF memory by format, URL development data, KB (FPR), d = trees kept:**

| Format | 0.1% | 0.5% | 1.0% | 2.0% | 5.0% |
|---|---|---|---|---|---|
| native | 175.1 (0.09%), d=1 | 121.5 (0.48%), d=1 | 98.5 (0.96%), d=1 | 76.6 (2.08%), d=1 | 52.9 (5.02%), d=1 |
| compact | 163.6 (0.09%), d=12 | 111.1 (0.49%), d=9 | 90.8 (1.05%), d=4 | 70.6 (2.08%), d=1 | 46.9 (5.02%), d=1 |
| `quantized` (Ruben) | 155.1 | | 86.1 | | |
| q32 | 154.9 (0.08%), d=37 | 105.5 (0.51%), d=17 | 86.0 (1.00%), d=17 | 68.1 (2.02%), d=16 | 46.1 (5.16%), d=3 |
| q16 | 152.4 (0.11%), d=55 | 104.4 (0.51%), d=17 | 85.0 (1.00%), d=17 | 67.1 (2.02%), d=16 | 46.3 (5.01%), d=10 |
| q8 | 150.6 (0.09%), d=50 | 104.1 (0.52%), d=17 | 84.6 (0.99%), d=15 | 66.6 (2.05%), d=15 | 46.1 (5.24%), d=9 |
| **`auto`** | **150.6** (0.09%), d=50 | **104.1** (0.52%), d=17 | **84.6** (0.99%), d=15 | **66.6** (2.05%), d=15 | **46.1** (5.24%), d=9 |

**The same comparison on test (KB at target):**

| Format | 0.1% | 0.5% | 1.0% | 2.0% | 5.0% |
|---|---|---|---|---|---|
| native | 174.1 | 120.7 | 97.8 | 76.4 | 53.0 |
| compact | 163.5 | 110.8 | 90.7 | 70.4 | 47.1 |
| `quantized` | 154.3 | 105.5 | 86.0 | 68.2 | 46.3 |
| q16 | 152.4 | **104.4** | 84.8 | 67.1 | 46.1 |
| **`auto`** (= q8) | **151.5** | 106.0 | **84.5** | **66.8** | **46.0** |
| `auto` vs compact | −7.3% | −4.3% | −6.8% | −5.1% | −2.3% |
| `auto` vs `quantized` | −1.8% | +0.5% | −1.7% | −2.1% | −0.6% |

Figures:
- `report/figures/idea1_url_formats.png`: memory relative to compact, CLBF and PLBF;
- `report/figures/idea1_words_formats.png`: the same for words;
- `report/figures/clbf_lambda_url_q8_auto.png` and `clbf_lambda_words_q8_auto.png`: λ sweeps.

Findings:

1. **`auto` always chose uniform q8.**
   - It never chose a per-tree mix, on either dataset, at any target, on dev or test.
   - `details.format_report` shows why. At 0.5% on test, the objective (bits per key) was
     uniform q8 0.347, a mixed q8/q16 plan 0.350–0.351, uniform q16 0.352 and uniform q32 0.356.
   - q8 trees are cheapest, and the extra precision of q16 is never worth its bytes. So on this
     data, `auto` reduces to "pick the cheapest format", and per-tree choice adds nothing yet.
2. **Cheaper trees make CLBF keep more of them.**
   - The optimal depth grows from d = 1–12 (compact) to d = 3–59 (q8).
   - This is the trade-off the DP is meant to find: once a tree costs about 200 B instead of
     about 800 B, a longer cascade pays for itself.
3. **The ceiling is low, as expected.**
   - The stored prefix is only 0.5–11 KB of a 46–152 KB filter, so the format can save only
     a few percent. Most of the memory is in the Bloom filters.
   - Ruben's `quantized` format already captured most of the gain: 90.8 → 86.1 KB at 1% on dev.
   - `auto` adds 1–2% on top of that.
4. **The plan leaves out about 100 B of fixed cost per filter, which matters for deep
   cascades.**
   - Built CLBFs exceed their planned size by `-270 B + 105 B × (number of non-empty filters)`
     on URLs (correlation 0.98) and by `80 B × filters` on words (correlation 1.00).
   - The cost is each Bloom filter's serialized header and parameters, plus per-stage metadata.
   - Shallow cascades are hardly affected (+0.1–1.3% at d ≤ 5), but deep ones are 3.5–4.7% over
     plan.
   - At 0.5% on test, `auto` picked the plan with the best objective (q8, d = 55, 101.2 KB
     planned). It was built at 106.0 KB, and the shallower q16 plan (d = 17) came out smaller,
     at 104.4 KB.
   - **Fix (done in round 2, below): add a per-filter constant to the DP cost.** The fixed `planned_bits`
     check (5% tolerance) never fired for CLBF, because the worst case was 4.7%.
5. **λ trades memory for reject speed, and cheap trees make this trade-off matter more.**
   (Test, 0.1% target; trees = expected trees evaluated per negative query; reject time measured
   on the server.)

   | λ | 0 | 0.5 | 0.9 | 0.99 | 0.999 | 1 |
   |---|---|---|---|---|---|---|
   | compact: KB | 380 (plain BF) | 229 | 186 | 166 | 164 | 164 |
   | compact: trees / reject time | 0 / 1.2 µs | 0.06 / 3.8 µs | 0.45 / 28 µs | 1.4 / 56 µs | 3.0 / 63 µs | 3.0 / 59 µs |
   | `auto` (q8): KB | 380 | 229 | 183 | 161 | 157 | 152 |
   | `auto` (q8): trees / reject time | 0 / 1.2 µs | 0.06 / 3.5 µs | 0.50 / 26 µs | 2.0 / 55 µs | 4.5 / 67 µs | 57 / 349 µs |

   With λ = 1, the q8 cascade keeps 59 trees and evaluates about 57 of them per negative query,
   5× slower than at λ = 0.999 for 3.3% less memory. **λ = 0.999 is the better operating point
   with quantized trees.** It is still 4% smaller than the compact CLBF at λ = 1, and about as
   fast.

## Idea 1, round 2: exact CLBF cost model, compact framing, ablation

Run on the server on Nov 8 (`scripts/run_round2.sh`). First the development configs
`idea1_round2_{url,words}_dev`; then, only after `scripts/check_round2_gate.py` passed on those,
the CLBF-only final configs `final_clbf_v2_{url,words}` (test + shift sets, 5 seeds). Both gates
passed. Zero false negatives in all 1,335 rows. The test set was opened once per final config.

**What changed** (`docs/filters.md`, "Round 2"):
- **Compact framing.** The CLBF stores its internal filters itself: 1 byte for an accept-all or
  empty filter, and 6 bytes plus the bits otherwise.
- **Fixed costs in the optimizer.** It charges those bytes and each threshold's (`FixedCosts`),
  so the plan equals the built size.
- **Ablation switches** for the component study.

**CLBF on test, KB (measured FPR) at target, and the gap to the next-best GBDT filter:**

| URL | 0.1% | 0.5% | 1.0% | 2.0% | 5.0% |
|---|---|---|---|---|---|
| CLBF, round 1 (`auto`) | 151.5 | 104.4 | 84.5 | 66.8 | 46.0 |
| **CLBF, round 2 (`auto` = q8)** | **146.6** (0.10%) | **102.6** (0.55%) | **83.1** (1.04%) | **65.6** (2.05%) | **45.5** (5.04%) |
| Best other GBDT filter | 150.7 (Ada-BF) | 103.9 (PLBF) | 84.9 (PLBF) | 66.5 (PLBF) | 45.8 (PLBF) |
| Round 2 vs round 1 | −3.2% | −1.7% | −1.7% | −1.8% | −1.1% |
| Round 2 vs best other GBDT filter | −2.7% | −1.3% | −2.1% | −1.4% | −0.7% |

| Words | 0.1% | 0.5% | 1.0% | 2.0% | 5.0% |
|---|---|---|---|---|---|
| CLBF, round 1 | 590.5 | 435.5 | 368.7 | 302.0 | 213.8 |
| **CLBF, round 2** | **589.4** | **434.5** | **367.7** | **301.0** | **212.7** |
| PLBF | 590.8 | 435.8 | 369.0 | 302.3 | 214.1 |

Findings:

1. **Plans are now exact.**
   - Built memory is within 0.1% of plan in every configuration: 0.098% worst case on URLs and
     0.025% on words. Round 1 reached +4.7%.
   - With GBDT models, the revised CLBF is now the smallest filter at every URL target, by 0.7–2.7%.
     Words gains only 0.2–0.5%, because the model there is weak.
2. **The saving comes from compact framing, not from the smarter objective.**
   - The ablation row "reference objective (no fixed costs)" is identical to the full CLBF on both
     datasets.
   - With 1- and 6-byte framing the remaining fixed costs are too small to change which plan wins.
     Charging them makes the plan an exact prediction, but changes no decision.
3. **`auto` still always picks uniform q8.**
   - It is identical to the q8 CLBF at every target on dev and test (gate: `auto` = best single
     format).
   - So per-tree format choice remains a negative result on this data.

**Which CLBF components save memory** (`report/figures/round2_clbf_ablation.png`; q8 trees,
validation, λ = 1; extra total memory when the component is removed):

| Removed | URL, 0.1% / 1% / 5% | Words, 0.1% / 1% / 5% |
|---|---|---|
| Multiple final regions (use one) | +25.4% / +36.2% / +36.8% | +9.3% / +14.9% / +25.8% |
| Depth choice (use all 280 trees) | +27.2% / +57.2% / +117.1% | +8.6% / +14.6% / +26.4% |
| Depth choice (use one tree) | +14.6% / +10.0% / +1.6% | +0.2% / +0.4% / +0.6% |
| Branch exits | +2.8% / +0.4% / +0.3% | 0 |
| Trunk filters | 0 | 0 |
| Fixed costs in the objective | 0 | 0 |

4. **CLBF's memory advantage comes from two things:**
   - PLBF-style **final regions**, which are worth 25–37% on URLs;
   - **choosing how many trees to keep**: the whole model costs up to 2.2×, and a single tree
     10–15% at the strict targets.
5. **Branch exits matter little, and trunk filters not at all, when memory is the only goal.**
   - At λ = 1 the optimizer sets every trunk FPR to 1, so removing trunks changes nothing.
   - CLBF with λ = 1 is therefore "PLBF on a chosen prefix, with branch exits".
   - The trunks exist for reject speed, as the λ sweep shows.
6. **One ablation overshoots its target.** On words, forcing all 280 trees with the Bloom fallback
   disabled gives 2.1× the target FPR at 0.1%. Hundreds of tiny per-stage regions are estimated
   from a finite tuning set, and the estimate breaks down. Every regular configuration stays
   within 1.0–1.3× of target.

**λ trade-off on test, 0.1% target** (`report/figures/round2_clbf_lambda_url.png`, `..._words.png`):

| | λ = 0.5 | 0.9 | 0.99 | 0.999 | 1 |
|---|---|---|---|---|---|
| URL: KB | 228.6 | 182.3 | 159.8 | 155.5 | 146.6 |
| URL: trees per negative / mean reject | 0.06 / 3.4 µs | 0.50 / 26 µs | 2.0 / 55 µs | 4.3 / 62 µs | 46 / 268 µs |
| Words: KB | 591.0 | 590.0 | 589.6 | **589.4** | 589.4 |
| Words: trees per negative / mean reject | 0.00 / 1.6 µs | 0.01 / 1.6 µs | 0.02 / 1.6 µs | **0.05 / 1.6 µs** | 11.8 / 78 µs |

7. **Use λ = 0.999, not λ = 1.**
   - On words, λ = 0.999 gives *identical* memory and rejects 48× faster: one early trunk filter
     stops almost every negative, at a cost of a few bytes. λ = 1 refuses even that.
   - On URLs, λ = 0.999 costs 6% more memory than λ = 1 but rejects 4.3× faster. It is still 4%
     smaller than the compact CLBF at λ = 1 (162.5 KB).

**Verdict on idea 1** (compression-aware CLBF):
- **Positive, modest:** cheaper tree storage (2–8% against compact) and compact filter framing
  (1–3%) make CLBF the smallest GBDT-based filter on URLs.
- **Negative:** choosing a format per tree never helped; uniform q8 always wins.
- **Neutral:** charging fixed costs makes plans exact but changes no decision.
- **Informative:** the ablation shows where CLBF's advantage over PLBF really comes from.

## Words dataset (370,105 keys)

**Test frontier, KB (measured FPR):**

| | 0.1% | 0.5% | 1.0% | 2.0% | 5.0% |
|---|---|---|---|---|---|
| Bloom filter | 665.2 (0.10%) | 510.2 (0.49%) | 443.5 (1.01%) | 376.7 (2.00%) | 288.5 (4.94%) |
| LBF | 665.8 (0.10%) | 510.8 (0.49%) | 444.1 (1.01%) | 377.3 (2.00%) | 289.1 (4.94%) |
| Sandwiched LBF | 601.8 (0.10%) | 446.8 (0.49%) | 380.0 (1.02%) | 313.3 (2.06%) | 225.1 (5.09%) |
| PLBF | 590.8 (0.10%) | 435.8 (0.51%) | 369.0 (1.04%) | 302.3 (2.01%) | 214.1 (5.03%) |
| Ada-BF | 599.8 (0.10%) | 445.8 (0.49%) | 376.7 (1.03%) | 308.2 (1.99%) | 220.4 (5.01%) |
| CLBF | **590.5** (0.11%) | **435.5** (0.52%) | **368.7** (1.03%) | **302.0** (2.07%) | **213.8** (5.12%) |

- **Chosen models:** a 2-tree GBDT in q8 for every single-model variant. CLBF keeps d = 12 trees
  in q8 (`auto`).
- **FPR under shift (`markov4`, order-4 Markov non-words), at 1%:**
  - Bloom filter and LBF: 1.0×;
  - sandwiched LBF: 1.9×;
  - PLBF: 2.2×;
  - CLBF: 2.3×;
  - Ada-BF: 2.4×.

  The pattern is the same at 0.1%.
- **CLBF development re-run after the `separate_thresholds` fix** (`clbf_words_dev`): compact,
  d = 2, 590.7 / 435.8 / 369.0 / 302.3 / 214.0 KB. Built sizes are within 0.3% of plan, which
  confirms the fix.

Figures: `report/figures/final_words.png`, `phase4_words_frontier.png`,
`phase4_words_model_format.png`, `clbf_lambda_words.png`.

Findings:

1. **The gains are small because the model is weak.**
   - The character GBDT separates words from non-words with AUC ≈ 0.85.
   - A mediocre score cannot remove many keys from the backup filters.
   - PLBF and CLBF save 11% at 0.1%, 17% at 1% and 26% at 5%.
   - At these sizes, CLBF and PLBF are equal: a 0.3 KB difference.
2. **The basic LBF degenerates to a Bloom filter.**
   - Its best threshold is +∞: every key goes to the backup filter, and the model only adds its
     0.6 KB.
   - The sandwiched LBF recovers 10–22% through its initial filter, which also makes it the
     fastest learned filter on words (about 7 µs per query vs about 200 µs for model-first
     variants).
3. **Character-level non-words are a mild shift (about 2×)**, but they show the same weakness:
   the learned regions are tuned to the training generator (uniform + order-2 Markov).
4. **Neural models for words are still missing** (Person A's next step). They are the obvious
   way to improve AUC.

## Sanity checks

- **False negatives:** 0 in every row of `clbf_words_dev`, `idea1_url_dev`, `idea1_words_dev`,
  `final_url` and `final_words` (14,145 rows). The runner would have raised
  `FalseNegativeError` on any miss.
- **Test access:** exactly one guarded read per dataset (`results/test_access.log`).
- **FPR vs target:**
  - The median ratio of measured to target FPR is 0.99–1.04 in every CSV.
  - On test, learned filters are slightly but consistently above target, by 2–8% relative (for
    example, Ada-BF measured 1.08% at a 1% target). In 10 of 30 URL cells and 6 of 30 words
    cells, the target lies outside the 95% Wilson interval of the pooled measurement.
  - The Bloom filter shows no such bias. This is the expected optimism of thresholds tuned on
    one sample (validation) and measured on another.
  - It is small next to the memory differences, but a deployment should leave a few percent of
    headroom.
- **`WARNING ... built vs planned` lines: false alarms, now fixed.**
  - The logs had 603 such lines, all for Ada-BF and none for CLBF.
  - The check compared total memory, model included, with Ada-BF's `planned_bits`, which count
    only its bit array.
  - Without the model, Ada-BF's filter exceeds its plan by at most 210 B (1.0%).
  - `lbf/eval/benchmark.py` now adds the model bytes for Ada-BF. Replaying the corrected check
    over all 14,145 rows raises no warning.
  - Results and CSVs are unaffected, because the check only writes to stderr.
- **Code state:** the CSVs record `0.1.0+39e8d1f.dirty`. The only uncommitted file at launch
  was the runner's own console log, so the code was exactly commit 39e8d1f.
- **Reproducibility across machines:** the server re-run of `idea1_url_dev` reproduces Ruben's
  quantized CLBF exactly (155.1 KB at 0.1%, 86.1 KB at 1%), which was measured on his Mac. The
  words test frontier is within 1 KB of the Phase 4 development numbers measured on the Windows
  laptop.

**Analysis-script fixes made after the runs** (no effect on any measurement):
- `lbf.eval.tables` crashed on neural models, which have no `n_estimators`. Its chosen-model
  table now names neural families and CLBF's stored depth.
- `lbf.eval.plots`:
  - The idea-1 λ figure overwrote the Phase 4 λ figure. It is now saved as
    `clbf_lambda_<dataset>_q8_auto.png`.
  - The λ axis no longer cuts off deep cascades.

## Caveats

- The model seed is fixed (0). Seeds vary hashing only, so variation across seeds reflects
  hashing alone.
- Query times are Python times on a shared server, one core per process. They rank models
  reliably (GRU ≫ transformer > GBDT ≈ CNN ≫ Bloom), but absolute values would be about
  100× lower in C++.
- Memory-only model choice picks the GRU, whose query cost is about 20× that of the
  alternatives. A latency-constrained comparison would need its own protocol, fixed before
  looking at the test results.
- The neural models were used for URLs only, and CLBF needs a staged (tree) model, so CLBF has
  no neural variant.

## Next steps

Updated 2026-11-14, after idea 1 round 2.

**Person B (filters): done.**
- Round 2 is above.
- The complexity analysis is in `docs/milestone1_analysis.md` §7a.
- What remains is the write-up: the final report (`report/final.tex`) and slides.

**Person A (models):** see `docs/person_a_next_steps.md`:
- idea 3 (shift robustness), with the ratios above as the baseline;
- neural models for words;
- the models sections of the report.
