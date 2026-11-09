# Milestone 1: analysis of the implemented Bloom-filter algorithms

16 Oct 2026. COSC 520 first optional milestone: algorithm analysis. This material is intended
for reuse in the final report. It analyzes the existing implementations; it introduces no
new algorithms or experiments. `report/` currently contains figures but no report source.

## 1. Problem, notation and accounting

Given a static key set S, answer approximate membership queries: every member must be
accepted, while non-member acceptance is controlled toward a false-positive target F. False
positives cost extra exact lookups; false negatives are forbidden. Learned filters exploit
differences between keys and representative non-key queries to reduce memory.

Notation used throughout:

- n = |S|; v = number of tuning negatives; t = n + v. Model training negatives are separate.
- F = target overall FPR; f_i = a component filter's FPR; m_i = its allocated bits;
  k_i = its number of probes. N = score segments; r = score regions; g = Ada-BF groups.
- s = serialized model bits; s_d = bits of a retained d-tree prefix. C(x) and C_d(x) include
  feature extraction and inference. H(x) is the cost of hashing/encoding a key once.
- D = maximum candidate boosting depth; d <= D = retained depth; P = trunk-FPR levels;
  A = number of cascade threshold candidates (six here).

All operation bounds below assume fixed-width arithmetic and constant-time bit access.
For variable-length strings, H(x) must be counted; hashing is not constant in key length.
Model training, scoring the build/tuning data, and serialization/restoration are additional
costs, not hidden in optimizer bounds. No architecture-independent exact training bound is
claimed. `build()` receives an already fitted model; the benchmark trains/caches it first.

For a conventional BF, the standard sizing approximation is

    B(a, f) = a ln(1/f) / (ln 2)^2 bits,    k ≈ log2(1/f).

Thus B(n, F) = Theta(n log(1/F)) in the usual nondegenerate regime. This is a sizing model,
not an exact finite-size FPR guarantee. Empty and always-accept components need no bitmap.
The implementation rounds allocations/probe counts and adds serialization headers. It
measures `len(to_bytes())`: model + bitmaps + thresholds/probe counts + framing. It does
not measure training workspace or resident RAM. Sources: [S1], [I1].

For assembly of any collection of BFs, charge bitmap initialization/packing and insertion:
O(sum_i m_i + sum_i a_i k_i), plus hashing each inserted key in each applicable component;
a_i is the actual number of inserted keys, including boundary copies. This follows the
loops in `BloomFilter.add_batch` [I1]. Routing keys to components is additional and is
identified below. The NumPy builder temporarily expands bitmaps to one byte per bit;
serialized bitmap size alone therefore understates construction workspace.

**Shared correctness assumptions.** Filters are static, bits are not cleared, and build and
query use the same key encoding, seeds, model and routing rules. Learned models are frozen
by serializing/restoring the selected format before tuning and insertion. Thresholds are
moved into gaps between tied scores; keys near boundaries are covered on both paths
(Ada-BF uses nested probes). This protects against score drift only within the configured
margin at each boundary, not arbitrary model changes. Cached scores must correspond to the
same model and ordered inputs. A model digest is checked, but is not a proof of input-order
identity. The benchmark checks all keys with cached scores and up to 200 live single queries
[I2], [I7].

FPR formulas assume representative calibration negatives and standard hash/occupancy
approximations; products of component FPRs additionally assume appropriate independence.
The implementation uses distinct seeds for separate filters. Distribution shift can
invalidate learned FPR estimates without invalidating the key-coverage argument.

## 2. Classical Bloom filter (`bloom`)

**Idea and components.** Replace exact key storage with an m-bit array and k hash-derived
positions per key. This is the reference against which learned-model overhead must pay off.
Here one XXH3-128 digest supplies double-hashing probes, rather than k separate string hashes.

**Construction/configuration.** Choose m = ceil(B(n, F)) and
k = max(1, round((m/n) ln 2)), initialize the bitmap, and set every key's k positions.
There is no learned optimization. Fixed-bit-budget configurations are also supported.

**Query and correctness.** Reject at the first zero bit; otherwise accept. Every inserted
key's positions were set, so it cannot be rejected. Collisions can only create false
positives. EMPTY and ALL modes represent degenerate backup filters.

**Costs.** Persistent space is m bits plus a constant-size header. Construction is
O(m + nk), plus sum over keys of H(x); query is O(H(x) + k) worst case. At optimal sizing,
probe work is O(log(1/F)), becoming constant when F is fixed. Early rejection may reduce
actual probe counts; it does not improve the worst-case bound [I1], [S1].

**Trade-off.** Simple, fast and independent of query semantics under the hash model, but it
cannot exploit predictable key/non-key structure. It is the baseline, so there is no
preceding learned approach to compare against.

## 3. Basic learned Bloom filter (`lbf`)

**Idea and components.** Use a fixed classifier, one score threshold tau, and one BF holding
the keys the classifier would reject. A useful model reduces the backup population [S2].

**Construction/optimization.** Freeze and score the model. For each distinct key score and
an above-all-keys threshold, count keys below tau and tuning negatives at/above tau. If p
is the latter fraction, the estimated total FPR is p + (1-p) f_b. Choose a feasible
threshold and f_b = (F-p)/(1-p) minimizing backup bits; model size is fixed in this search.
Insert all keys below the chosen threshold, including the safety margin [I2], [I3].

**Query and correctness.** Accept if score(x) >= tau; otherwise consult the backup. Every
key is either accepted directly or was inserted in that backup. Boundary coverage handles
bounded score drift under the shared assumptions.

**Costs.** Space is s + m_b + O(1) bits, with m_b approximately B(a_b, f_b), where a_b is
the actual backup population. Sorting both score arrays and binary-searching counts for at
most n+1 candidates costs O(t log(t+1)) time and O(t) score/statistics workspace. Moving the
threshold off ties has the same sorting bound. Key selection is O(n); add scoring,
representation costs and backup assembly. Worst-case query is O(C(x) + H(x) + k_b).
These optimizer bounds are derived from `_threshold_stats` and its vectorized candidate
scan, not asserted as a training-complexity theorem [I2], [I3].

**Trade-off versus classic BF.** Can save memory when the model is small and informative.
Every query pays inference cost, the model can outweigh bitmap savings, and accepted
model errors cannot be repaired by the backup. A single threshold discards much of the
information in intermediate scores.

## 4. Sandwiched learned Bloom filter (`sandwiched`)

**Idea and components.** Put an initial BF over all keys before a basic LBF: initial BF,
fixed model/threshold, backup BF. This can remove many negative queries before inference.

**Construction/optimization.** Sweep the same thresholds as basic LBF. For model FPR p and
key miss fraction q, estimate overall FPR as f_0 [p + (1-p) f_b]. For an interior solution,

    f_b* = q p / ((1-p)(1-q)),    f_0 = F / [p + (1-p) f_b*].

This is the backup-FPR form of Mitzenmacher's optimal bit allocation, not a formula for
backup bits. The code handles endpoint cases and drops the initial bitmap when its optimum
would require f_0 > 1. Build the initial filter on all keys and the backup on missed/margin
keys, with different seeds [S3], [I3].

**Query and correctness.** Logically, reject on an initial miss; otherwise apply the basic
LBF rule. Every key passes the initial filter and is covered by either the model or backup.
In this repository, inherited `contains`/`contains_batch` score the model *before* checking
the initial filter. Correctness is unchanged, but inference avoidance is not realized [I2].

**Costs.** Space is s + m_0 + m_b + O(1), approximately
s + B(n, f_0) + B(a_b, f_b). Threshold optimization is O(t log(t+1)) time and O(t) score
workspace, as above; add two-filter assembly. Worst-case query is
O(C(x) + 2H(x) + k_0 + k_b). The logical lazy version can avoid C(x) on an initial miss;
the current eager implementation cannot [I2], [I3].

**Trade-off versus basic LBF.** The formula-space search includes dropping the initial
bitmap, so its planned bitmap cost need not exceed basic LBF's. Extra headers can still
make serialized bytes slightly larger. It adds probes and tuning parameters, still uses
one threshold, and may collapse to basic LBF; this occurs frequently in the URL results.

## 5. Adaptive learned Bloom filter (`adabf`)

**Idea and components.** Use the full score more finely: one shared bitmap, g score groups,
and a decreasing probe count K_j in each group. High-scoring groups need fewer probes;
K_j = 0 accepts directly. This is the shared-array Ada-BF, not disjoint Ada-BF [S4].

**Construction/optimization.** For each configured (K_max, c), set g = K_max+1 and choose
negative-score quantiles with desired adjacent negative-share ratio c. Count actual
negative shares p_j and key counts n_j, then use the occupancy approximation

    estimated FPR = sum_j p_j (1 - exp(-sum_i n_i K_i / m))^K_j.

Find the minimum bitmap size by bracket doubling and 64 bisection iterations; choose the
least-bit candidate. Insert keys with their group's probes. Near group boundaries, insert
the larger count so the smaller count is a prefix of the probes already set [I4].

**Query and correctness.** Score, locate the group by binary search, and check its K_j
positions (or accept if zero). A key's required positions are a subset of those set during
insertion, including when bounded drift changes its group.

**Costs.** Space is s + m + O(g) fixed-width metadata bits. Scalar query costs
O(C(x) + log(g+1) + H(x) + K_j), with hashing omitted for K_j = 0. For a grid of G candidate
pairs and maximum group count g_max, the score-based tuning upper bound is

    O(G [Q(v, g_max) + t log(g_max+1) + (E+64) g_max]),

where Q(v, g_max) bounds quantile-call cost over candidate group counts up to g_max, and E
bounds bracket-doubling iterations. This is a
decomposition of `build`/`min_bits` [I4]; no exact library-independent bound for NumPy's
multi-quantile routine is established here. It must not be called simply O(n) or O(1).
Threshold tie separation adds O(t log(t+1) + g log(t+1)). Actual `_insert` generates
K_max positions per key before masking unused probes: O(n K_max + m) bitmap work, plus
group lookup and hashing, rather than just sum_j n_j K_j. The batch query similarly
generates K_max probes for queried positive-probe groups. Temporary probe arrays and an
expanded bitmap are additional to persistent space [I4].

**Trade-off versus threshold LBFs.** Exploits multiple score levels without separate bitmap
headers per region. The grid is restricted, shared occupancy couples the groups, and the
analytic FPR is approximate. It does not provide a general guarantee of better memory
than sandwiching or PLBF, and still evaluates the complete model.

## 6. Partitioned / fast partitioned learned Bloom filter (`plbf`)

**Idea and components.** Partition scores into r contiguous regions; each region gets a
separate BF with its own FPR. High key-to-negative density can justify accepting a region
without a bitmap. Unlike Ada-BF, regions do not share occupancy [S5], [S6].

**Construction/optimization.** Freeze/score the model and aggregate key/negative shares in
N equal-width segments. A KL-divergence DP chooses boundaries for every segment prefix
and region count. Reuse this table while enumerating the last region's start. For each
candidate, allocate region FPRs proportional to key/negative shares, iteratively saturating
rates at one. Minimize backup bits at target F, or expected FPR under `backup_bits`.
Build one BF per region, covering all regions within each key's margin [I5].

**Query and correctness.** Score, binary-search boundaries, consult exactly the selected
region's BF. Every key was inserted in the corresponding region, or that region accepts
everything. Margin copies protect adjacent routing outcomes.

**Costs.** Space is s + sum_i m_i + O(r) metadata bits; the planned bitmap term is
sum_i B(n_i, f_i), with actual n_i increased by any boundary copies. Scalar query costs
O(C(x) + log(r+1) + H(x) + k_i). The current batch implementation additionally scans region
masks for every region, so scalar routing bounds should not be mistaken for its batch
throughput bound [I5].

The original general PLBF algorithm builds a DP for each last-region boundary:
O(N^3 r). Fast PLBF reuses one O(N^2 r) table, with O(N r^2) subsequent allocation work;
for r <= N the total is O(N^2 r). This is the implemented optimizer, not the cubic
original and not fast PLBF++ [S5, Appendix C; S6, Sec. 3 and Appendix B]. The code adds
O(t log(N+1)) segmentation; its DP workspace is O(Nr). Assembly also sorts scores to move
thresholds off ties and scans n keys for each region: O(t log(t+1) + r log(t+1) +
n log(r+1) + nr), before hashing/bitmap insertion [I2], [I5].

**Trade-off versus Ada-BF and threshold LBFs.** Independently allocates bits to informative
regions and optimizes contiguous boundaries rather than a geometric group grid. It adds
DP time, tuning workspace, region metadata and multiple filter headers. The original
last-region argument assumes increasing key-to-negative density ratios across score
regions; discretization also limits precision. Exact agreement with the reference does
not prove a globally optimal continuous partition for arbitrary score distributions.
Default smoothing is zero; upstream comparison uses smoothing one when matching the
post-paper code. Fast PLBF++ is used only through upstream reproduction scripts; its
separate 2023 bound O(Nr log N + Nr^2) is not claimed for `lbf/optimize/partition.py` [S6].

## 7. Cascaded learned Bloom filter (`clbf`)

**Idea and components.** Jointly choose model prefix size and filter allocation. Up to d
stages contain a trunk BF, one boosting tree, and (except at the last stage) a possible
branch BF; the last stage has r final-region BFs. d = 0 stores a plain BF without a model.
The candidate model has D trees, but only the chosen d-tree prefix is serialized [I6].

**Construction/optimization.** Compute staged raw scores on keys and tuning negatives.
Enumerate six branch-threshold vectors, using negative quantiles plus a no-branch case.
For each, compute stage reach/branch shares and final-region partitions with a KL DP.
A stage-by-trunk-FPR DP over P levels chooses depth and trunk rates; branch/final rates
are allocated by water-filling. Compare with PLBF and plain-BF fallbacks. The objective
balances normalized memory and expected inference cost using lambda; lambda = 1 minimizes
memory. The repository fixes the reference pseudo-count normalization issue and rejects
plans whose estimated FPR exceeds F [I6].

**Query and correctness.** Logically, at each stage a trunk miss rejects; otherwise evaluate
the next tree, then branch to a terminal BF or continue to the next stage. At the last
stage, use the score's final-region BF. Each key is inserted into every trunk on its route
and the corresponding terminal filter; near boundaries it is covered on both paths.
Truncation must preserve prefix scores. No key can fail its route under the shared
assumptions. *(Milestone 1 text: the Python query computed all d staged scores first. Since
commit a60409e queries are lazy: features are extracted once and tree i is evaluated only
for queries that pass trunk i; see §7a for measured reject times.)* [I6].

**Space.** Persistent bits are s_d + sum trunk m_i + sum branch m_i + sum final m_i +
O(d+r) metadata. A key can be present in several trunks, so total filter populations must
not be equated with n. The training/candidate model and staged-score matrices are temporary
costs, not the stored s_d.

**Optimization/construction cost.** For fixed threshold vectors and already available
statistics, the paper's cached configuration DP costs O(DPr + DP^2), not exponential
enumeration O(P^D) [S7, Sec. 5.1]. This is not a bound for the entire Python build.
Implementation-derived additional terms are [I6]:

- One-time sorting of staged negative scores: O(D v log(v+1)).
- Per threshold vector, stage histograms and final-region DPs:
  O(D [t log(N+1) + r N^2]). `final_regions` materializes N-by-N candidates per region.
- Per vector, cached final costs/configuration DP: O(DPr + DP^2).
- Per vector, final water-filling: O((D+r)^2) worst case, since at most D+r terminal
  regions saturate and each pass scans them. One extra PLBF-fallback statistics pass is
  also performed, bounded by the same stage-statistics term.

Thus the score-input optimizer has the conservative upper bound

    O(D v log(v+1)
      + (A+1) D [t log(N+1) + r N^2 + Pr + P^2]
      + (A+1) (D+r)^2).

This follows the enumerated loops, not a new published CLBF theorem. Add model training,
staged scoring, prefix-size serialization, optional timing calibration and filter assembly
for end-to-end construction. Routing/tie separation in assembly costs at most
O(d t log(t+1) + r log(t+1) + n log(r+1) + n(d+r)), plus component BF construction.
Optimizer workspace, including input staged scores, is
O(tD + Dr + DP + N^2 + Nr); component-building/model workspace is additional [I2], [I6].

**Query cost.** A lazy query visiting l <= d stages costs its visited tree work, up to l
trunk BF queries, and one terminal BF query/region lookup. With at most k_max probes per
component, its worst case is O(C_d(x) + (d+1)(H(x)+k_max) + log(r+1)). The current Python
path always pays C_d(x); its final-region loop also adds O(r) mask work, giving an upper
bound O(C_d(x) + (d+1)(H(x)+k_max) + r) for d > 0. For d = 0 use the classical BF bound.
For tree path lengths h_i, retained-model traversal contributes O(sum_i h_i) plus feature
extraction; it is not automatically O(d). Expected trees in the optimizer are a cost
proxy, not measured end-to-end rejection time [I6], [S7].

**Trade-off versus PLBF.** Optimizes retained model bytes and can reject before expensive
stages in the lazy design. It needs a staged boosting interface (currently GBDT), more
filters, more tuning/statistics, and an approximate execution-cost model. The discrete
search/fallbacks do not establish global continuous optimality or guarantee that real
serialized memory never exceeds classic BF: the optimizer sizes bitmaps by formula.

## 7a. Idea 1 additions and measured costs (Person B, November 2026)

This section extends §7 with the parts added in Phase 5 and idea 1. It uses the same
notation: D candidate trees, P trunk-FPR levels, r final regions, N segments, A + 1
branch-threshold candidates, n keys, v tuning negatives.

**Quantized tree encodings** (`lbf/models/gbdt_quantized.py`).
- Encoding and decoding are O(S + L) for S splits and L leaves in total.
- Prefix sizes for all D prefixes are O(D) after one pass, computed with each prefix's own
  field widths, so a truncated model's bytes equal the planned bytes.
- Space per split is 2 + w_t + 2 w_c bytes, plus 2 bytes per tree and 4, 2 or 1 bytes per
  leaf (q32 / q16 / q8; q8 adds one 4-byte scale per tree). Threshold width w_t is 1, 2 or
  4 for integral features and 4 otherwise; child width w_c is 1 or 2.
- The mixed format adds one byte per tree.

**Per-stage format DP** (`optimize_cascade_formats`). For |F| candidate formats, every
stage picks a format inside the stage × trunk-level DP:
- statistics per format and candidate: O((A+1) |F| D [t log(N+1) + r N^2]);
- the DP itself: O((A+1) |F| D P^2), versus O((A+1) D P^2) for one format.

The best c plans are then re-planned exactly on the mixed model (`evaluate_structure`, one
statistics pass each) after scoring keys and negatives with it, O(c (n+v) Σ h_i). Scoring
the |F| uniform models costs |F| times the staged scoring of §7. In practice the |F| = 3
formats share split structure, so only the leaf values differ.

**Fixed costs per stored filter** (`FixedCosts`, round 2). Each stage adds a constant to its
DP cell:
- 6 bytes for a filter that stores bits, 1 byte for an accept-all or empty one;
- 8 bytes per branch threshold, and r filters plus r−1 thresholds for the final stage.

This changes no complexity term, but it makes the objective equal to the serialized size.
Before the change, deep cascades were built up to 4.7% over plan.

**Measured costs** (final benchmark, server, 2 × Xeon Gold 6226R, one core per run; medians):

| | Build (s), URL | Build (s), words | Reject at 1% (µs), URL | Reject at 1% (µs), words |
|---|---|---|---|---|
| Bloom filter | 0.08 | 0.14 | 1.0 | 1.0 |
| LBF / sandwiched (GBDT) | 0.06 | 0.19 | 101 / 108 | 80 / 3 |
| PLBF (GBDT) | 0.14 | 0.26 | 120 | 92 |
| Ada-BF (GBDT) | 1.30 | 1.98 | 116 | 100 |
| CLBF (GBDT, all formats) | 25.7 | 48.8 | 126 | 5.9 |
| PLBF with CNN / transformer / GRU (URL) | 0.13–0.14 | n/a | 152 / 388 / 2,300 | n/a |

- **Building.** CLBF builds take 20–40× longer than PLBF builds. Most of that is the
  per-tree scoring and the (A+1) × stage-statistics passes, not the configuration DP.
- **Rejecting.** Lazy queries make rejection cheap whenever early trunk filters stop most
  negatives: on words, CLBF rejects in 5.9 µs while PLBF, which always scores, needs 92 µs.
  The sandwiched LBF's initial filter has the same effect (3 µs).
- **The λ trade-off** on URLs, q8 trees, 0.1% target (test):

  | λ | KB | Trees per negative | Depth | Mean reject (µs) |
  |---|---|---|---|---|
  | 1 | 151.5 | 57.5 | 59 | 349 |
  | 0.999 | 156.6 | 4.5 | 15 | 67 |
  | 0.99 | 160.7 | 2.0 | 9 | 55 |
  | 0.9 | 182.6 | 0.5 | 1 | 26 |

  The optimizer's tree count predicts the measured reject time well. The λ = 1 and λ = 0.999
  points imply about 5.3 µs per tree, plus about 43 µs of feature extraction once a query
  reaches its first tree.

## 8. Comparison summary

Costs below exclude fitting, representation conversion, build-data scoring and (except in
the classical row) BF assembly; those costs and implementation overhead are specified
above. Query expressions denote O upper bounds. Space is persistent bits.

| Method | Learned model requirement | BF structure | Optimization/configuration | Memory components | Query work (worst case) | Construction/optimization cost | Main advantage | Main limitation |
|---|---|---|---|---|---|---|---|---|
| Classical BF | None | One bitmap | Formula sizing | m + header | H + k | No search; assembly O(m+nk) plus hashing | Simple, no inference/distribution model | Cannot exploit score structure |
| Basic LBF | Fixed scalar scorer | One backup | Threshold scan | s + m_b + metadata | C + H + k_b | O(t log(t+1)) tuning | Smaller backup | Always scores; one threshold |
| Sandwiched | Fixed scalar scorer | Initial + backup | Threshold scan, analytic allocation | s + m_0 + m_b + metadata | C + 2H + k_0 + k_b; eager here | O(t log(t+1)) tuning | Initial rejection in lazy design | Extra probes/headers; may collapse to basic |
| Ada-BF | Fixed scalar scorer | Shared bitmap, g probe groups | (K_max,c) grid, quantiles, bisection | s + m + O(g) | C + log(g+1) + H + K_j | G[Q + t log(g_max+1) + (E+64)g_max], plus tie handling | Score-dependent probes, shared storage | Coupled occupancy; Q library-dependent |
| PLBF / fast PLBF | Fixed scalar scorer | r region BFs | Segment KL DP, FPR allocation | s + sum m_i + O(r) | C + log(r+1) + H + k_i | O(t log(N+1)+N^2 r); original PLBF O(N^3 r) | Independent region allocation; reused DP | DP/metadata cost; fixed full model |
| CLBF | Staged boosting model | Trunks + branches + r finals | Threshold candidates + cascade DP | s_d + all m_i + O(d+r) | Current: C_d + (d+1)(H+k_max) + r | Core O(DPr+DP^2) per vector; full bound in Sec. 7 | Chooses model prefix and rejection trade-off | Staging required; current inference eager |

## 9. Preliminary empirical context: development/validation only

All six methods are implemented. The committed Phase 4 CSVs contain 535 rows (495 in
`lbf_url_dev.csv`, 40 in `clbf_url_dev.csv`), all with zero recorded false negatives.
The development configs tune on half of validation negatives and measure on the other
38,873 negatives, using 211,577 URL keys. No final learned-filter test/shift results are
claimed here. Model training seed is zero; the three seeds vary hashing only [I7].

At **1% target FPR**, the following are means across hash seeds 0/1/2. Learned rows use
compact GBDT storage; the lowest-memory model candidate is selected per variant using
build-time memory, not holdout FPR. CLBF uses lambda = 1. KB means 1,000 bytes. Measured
FPR is reported separately and is not required to equal its target.

| Method | Stored model | Total serialized KB | Measured validation FPR |
|---|---|---:|---:|
| Classical BF | None | 253.5 | 0.9835% |
| Basic LBF | 13 trees | 111.0 | 0.9775% |
| Sandwiched LBF | 13 trees | 111.0 | 1.0033% |
| PLBF / fast PLBF | 13 trees | 93.3 | 1.0204% |
| Ada-BF | 13 trees | 94.8 | 1.0093% |
| CLBF | 4-tree prefix of 280-tree candidate | 90.8 | 1.0487% |

For CLBF, the candidate compact model has 222,889 bytes; the stored four-tree prefix has
3,193 bytes. CSV `model_bytes` describes the candidate, while `details.model_bytes`
describes the retained model; total `memory_bytes` counts the built filter correctly.
These results demonstrate working integration and motivate the model/filter accounting.
They do not establish robustness, training-seed stability, equal measured FPR, or realized
lazy-query speedups. The paper protocols differ in splits and memory accounting; compare
published curves only after accounting for those differences [paper notes](paper_protocols.md).

## Sources and traceability

Paper claims and local derivations are distinguished above. Existing reading notes are in
[paper_protocols.md](paper_protocols.md); implementation rules in [filters.md](filters.md).
The following are the original cited sources (no new baseline is introduced):

- **[S1]** Sato & Matsui, [CLBF, arXiv v2](https://arxiv.org/html/2502.03696v2#S2.SS1),
  Sec. 2.1: classical BF sizing/occupancy background, also implemented in [I1].
- **[S2]** Kraska et al., [The Case for Learned Index Structures, v3](https://arxiv.org/html/1712.01208v3),
  Sec. 5: learned classifier plus backup filter. The sorting bound here is derived from [I3].
- **[S3]** Mitzenmacher, [A Model for Learned Bloom Filters, and Optimizing by Sandwiching](https://arxiv.org/html/1901.00902v1),
  Secs. 3–5, especially Eq. (2): distribution assumptions and sandwich allocation.
- **[S4]** Dai & Shrivastava, [Adaptive Learned Bloom Filter, NeurIPS 2020](https://proceedings.neurips.cc/paper_files/paper/2020/file/86b94dae7c6517ec1ac767fd2c136580-Paper.pdf),
  Secs. 3–4: group-dependent hashes and shared occupancy. Grid/bisection costs here follow [I4].
- **[S5]** Vaidya et al., [Partitioned Learned Bloom Filters, v2](https://arxiv.org/html/2006.03176v2),
  Sec. 3.3.2 and Appendix C: KL DP and original general construction; Sec. 3.3.3 limits optimality.
- **[S6]** Sato & Matsui, [Fast Partitioned Learned Bloom Filter, v3](https://arxiv.org/html/2306.02846v3),
  Secs. 2–4 and Appendix B: cubic original, quadratic fast construction, allocation cost,
  and the separate fast PLBF++ bound.
- **[S7]** Sato & Matsui, [CLBF, arXiv v2](https://arxiv.org/html/2502.03696v2#S5.SS1),
  Secs. 4–5: objective and O(DPr+DP^2) cached configuration DP with fixed thresholds/statistics.

Implementation-derived costs refer to these functions, rather than attributing Python
overhead or chosen parameter grids to a paper:

- **[I1]** [bloom.py](../lbf/filters/bloom.py): `optimal_params`, `add_batch`, `contains`;
  [hashing.py](../lbf/utils/hashing.py): digest and double-hash probes.
- **[I2]** [learned.py](../lbf/filters/learned.py): `_prepare`, `separate_thresholds`, query wrappers;
  [lbf.py](../lbf/filters/lbf.py), [sandwiched.py](../lbf/filters/sandwiched.py): build/query paths.
- **[I3]** [threshold.py](../lbf/optimize/threshold.py): `_threshold_stats`, `optimize_lbf`, `optimize_sandwich`.
- **[I4]** [adabf.py](../lbf/filters/adabf.py): `group_boundaries`, `min_bits`, `build`, `_insert`, queries.
- **[I5]** [partition.py](../lbf/optimize/partition.py): `segment_counts`, `max_kl_dp`, `optimal_fpr`, `optimize_partition`;
  [plbf.py](../lbf/filters/plbf.py): routing/assembly/serialization.
- **[I6]** [cascade.py](../lbf/optimize/cascade.py): `branch_candidates`, `stage_statistics`, `final_regions`,
  `water_fill`, `optimize_cascade`; [clbf.py](../lbf/filters/clbf.py): `_assemble`, query paths;
  [gbdt.py](../lbf/models/gbdt.py): `staged_raw_scores`, `truncate`, `prefix_sizes`.
- **[I7]** [benchmark.py](../lbf/eval/benchmark.py), development configs
  [LBF](../experiments/configs/lbf_url_dev.yaml) / [CLBF](../experiments/configs/clbf_url_dev.yaml),
  committed results [LBF](../results/lbf_url_dev.csv) / [CLBF](../results/clbf_url_dev.csv),
  and [Phase 4 report](phase4_report.md). No experiments were rerun for this analysis.
