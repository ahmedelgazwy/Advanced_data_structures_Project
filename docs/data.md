# Data: sources, decisions, splits

Everything here is produced by `python -m lbf.data.prepare all` (about 1 minute in total), which
downloads the raw files, writes the processed splits, records SHA-256 checksums in
`data/processed/<dataset>/manifest.json`, and then runs `lbf.data.splits.verify`. That check
confirms the checksums and that keys, every negative split and every shift set are pairwise
disjoint. Raw downloads and their checksums are logged in `data/raw/MANIFEST.json`.

## Sources

| Name | Used for | Source | Notes |
|---|---|---|---|
| `malicious_urls` | primary dataset | Kaggle `sid321axn/malicious-urls-dataset` (`malicious_phish.csv`), public download endpoint | The file PLBF, Fast PLBF and CLBF use. 651,191 rows: 428,103 benign, 96,457 defacement, 94,111 phishing, 32,520 malware |
| `tranco` | shift set `top_sites` | tranco-list.eu top-1M, daily list downloaded 2026-09-27 | Research top-sites ranking; the list changes daily, so the file checksum is recorded |
| `phiusiil` | shift set `phiusiil_2024` | UCI dataset 967, PhiUSIIL Phishing URL Dataset (Prasad & Chandra, 2024) | 134,850 legitimate (label 1) and 100,945 phishing URLs. We use only the legitimate ones |
| `english_words` | second dataset | github.com/dwyl/english-words `words_alpha.txt` | 370,105 lowercase alphabetic words (Unlicense) |

## Primary dataset: malicious URLs (`url`)

### Normalization (`lbf/data/normalize.py`)

| Rule | Rows affected | Why |
|---|---|---|
| Remove all whitespace | 308 | Raw whitespace is not valid inside a URL; CLBF also strips it |
| Lowercase scheme and host (not userinfo/path/query/fragment) | 140 | Hosts are case-insensitive; paths are not |
| Strip trailing slashes | 141,666 | `example.com/` and `example.com` name the same resource (plan requirement) |

What we deliberately do **not** do:

- **Drop the scheme or a leading `www.`.** Both are strongly label-correlated (see below), and
  keeping them keeps our key strings comparable to the published setups. CLBF's preprocessing
  removes `"www."` with `str.replace('www.', '', regex=True)`, where the `.` is a regex
  wildcard, so it also deletes `www` plus *any* character anywhere in the URL. We do not copy
  that.
- **Percent-decoding, punycode or IDNA conversion.** These are rare here, and decoding can create
  collisions the original data does not have.

`normalize_url` is idempotent (property-tested with Hypothesis).

### Deduplication and labels

- Deduplicating on the normalized string turns 651,191 rows into **638,958 unique URLs**. That
  merges 12,233 rows: 10,072 exact duplicates and 2,161 that only collide after normalization.
- **A URL with any malicious label is a key.** 8 URLs had both benign and malicious rows. They
  resolve to "key", so they can never appear among the negatives. (Counting them as negatives
  would add unavoidable false positives that are really label noise.)
- **Keys = 211,577 unique malicious URLs**: 95,308 defacement, 92,624 phishing, 23,644 malware,
  1 malware|phishing. `keys.csv` keeps the type for the multi-set idea (idea 4).
- **Negatives = 427,381 unique benign URLs.**

Our key count (211,577) is below the paper counts (223,088 malicious rows) only because of
deduplication. The papers insert the raw rows, so their "keys" include duplicates.

### Splits (seed 42)

1. **Unseen-domain holdout.** Group benign URLs by registrable domain (eTLD+1, from
   `tldextract`'s bundled Public Suffix List snapshot, which needs no network and is
   deterministic). There are 105,034 distinct benign domains. We hold out 10% of them uniformly
   at random (10,503 domains, 38,650 URLs). Every URL on those domains goes to the shift set
   `unseen_domains`.
2. The remaining 388,731 negatives are split uniformly at random, **60 / 20 / 20**:

| File | Rows | Purpose |
|---|---|---|
| `keys.csv` | 211,577 | every key is inserted; also the positive class for training |
| `negatives_train.csv` | 233,239 | classifier training |
| `negatives_val.csv` | 77,746 | threshold / partition / cascade tuning (PLBF, CLBF DPs) |
| `negatives_test.csv` | 77,746 | final FPR only; guarded, see "split discipline" |

78.8% of test URLs share a registrable domain with some training URL, which is normal for a
random split. The `unseen_domains` shift set measures the other case.

**Why not the papers' splits?** CLBF holds out only 10,000 test negatives. That gives an FPR
resolution of 1e-4, or about 10 expected false positives at the 0.1% target (±30% relative
noise). Fast PLBF's code uses a 30/70 train/test split of negatives with no separate
validation set. With 77,746 test negatives we get about 78 false positives at 0.1% (±11% relative noise), and
the plan's protocol needs a validation split separate from test. The Phase 0 reproduction script
(`experiments/phase0_fastplbf/`) emulates Fast PLBF's own split instead, so its numbers are
comparable to that paper.

### Label-correlated surface artifacts (important for Phases 3–6)

| Set | Has a scheme | `www.` host | `https://` | Mean length |
|---|---|---|---|---|
| Keys (malicious) | 66.7% | 48.8% | 6.2% | 63.9 |
| Negatives (benign) | 8.3% | 3.1% | 0.5% | 57.4 |
| Shift: unseen domains | 5.4% | 4.2% | 0.3% | 57.2 |
| Shift: top sites | 0% | 0.03% | 0% | 12.5 |
| Shift: PhiUSIIL 2024 | 100% | 100% | 100% | 27.2 |

Every raw defacement URL and 96% of malware URLs carry a scheme, against 8% of benign URLs. A
classifier can therefore score "malicious" from the scheme alone. That makes learned filters
look strong in-distribution, and it predicts they will fail on benign URLs written with a
scheme. This is exactly what the `phiusiil_2024` shift set contains: 100% `https://www.`
homepages. We keep this property on purpose, because it is the robustness question idea 3
investigates. Figure: `report/figures/phase2_url_artifacts.png`.

### Shift sets (`data/shifted/url/`)

Each set is normalized with the same function. Anything that is a key, or that already appears
in any split or earlier shift set, is removed, so every shift set measures FPR on queries the
filter has never seen.

| Set | Rows | What it probes | Removed |
|---|---|---|---|
| `unseen_domains` | 38,650 | same source, domains never seen in training | none |
| `top_sites` | 99,016 | a different source: top-100k Tranco domains (bare hostnames, no paths) | 9 were keys, 975 were already Kaggle negatives |
| `phiusiil_2024` | 134,850 | a different source and year (2024): legitimate homepages written `https://www.…` | none |

Robustness is reported as FPR on the shift set divided by FPR on `negatives_test`, at the
memory budget chosen on the original distribution. A classic Bloom filter scores about 1.0 on
all three (`report/figures/phase1_bloom_shift_bloom_url.png`), which confirms the sets carry no
leakage.

## Second dataset: English words vs generated non-words (`words`)

Keys are the 370,105 words of `words_alpha.txt`. Negatives are generated strings, never real
words (`lbf/data/words.py`):

| Source | In | Rows | How |
|---|---|---|---|
| `uniform` | train/val/test | 200,000 | uniform letters; lengths resampled from the key length distribution (easy) |
| `markov2` | train/val/test | 200,000 | order-2 character Markov chain fitted on the keys (pronounceable, hard) |
| `markov4` | shift set | 100,000 | order-4 chain: much more English-like non-words, e.g. *underconvulsively*, *nonanarcotic* |

The 400,000 in-distribution negatives are split 60/20/20 (240k / 80k / 80k). `markov4` models a
drift toward key-like queries, a natural adversarial shift. Why this dataset: it is a
string-keyed dataset where character models (CNN/GRU/transformer, Phase 3) should shine, it
needs no labels, and the difficulty is controllable through the Markov order.

## Split discipline in code

- `lbf.data.splits.load_negatives(ds, "test")` and `load_shifted(...)` raise
  `TestSetAccessError` unless called inside `with test_set_access("reason"):`. Every entry into
  that block is appended to `results/test_access.log` with a timestamp and the reason.
- Train and val load freely. Thresholds, partitions and cascades must be tuned on these only.
- `verify(dataset)` re-checks checksums and pairwise disjointness. It runs automatically after
  preparation and in the test suite (`pytest -m data`).
- Loading uses `na_filter=False`, so literal strings such as `nan`, `null` or `NA` stay keys
  (there is a regression test).

The two entries currently in the access log are the Phase 1 classic-Bloom-filter runs. A classic
filter has nothing to tune, so evaluating it on test leaks nothing. The next legitimate access
is the Phase 5 final benchmark.
