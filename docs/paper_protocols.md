# Phase 0 Reading Notes: Evaluation Protocols of the Key Learned-Bloom-Filter Papers

Compiled 2026-09-27. I checked every fact against the paper text. I downloaded the PDFs and extracted their text, and rendered pages as images to confirm equations and figure axes. Section, figure and table numbers refer to the version listed in the next table.

**Conventions**

- **not stated**: I searched the paper and it does not say.
- **not verified**: I could not access or confirm the source.
- *[derived]*: my own arithmetic from numbers the paper states; the paper does not claim it.
- *[read from plot]*: estimated by eye from a figure, so approximate.
- Units are copied exactly as each paper writes them (MB, Kb, Mbit, kB). They differ between papers.

**Versions read**

| # | Paper | Version(s) actually read |
|---|---|---|
| 1 | Kraska et al., *The Case for Learned Index Structures* | arXiv 1712.01208v3 (30 Apr 2018): Sec. 5 and App. E |
| 2 | Mitzenmacher, *A Model for Learned Bloom Filters, and Optimizing by Sandwiching* | arXiv 1901.00902v1. arXiv comment: "the complete version of the paper that appears in NIPS 2018". Also 1802.00884v1 |
| 3 | Dai & Shrivastava, *Ada-BF* | arXiv 1910.09131v1 (Oct 2019, the only arXiv version) **and** the NeurIPS 2020 proceedings PDF. The NeurIPS version adds query-cost numbers and a fake-news experiment |
| 4 | Vaidya, Knorr, Mitzenmacher, Kraska, *PLBF* | arXiv 2006.03176v2 (Oct 2020) **and** the ICLR 2021 camera-ready (OpenReview 6BRLOfrMhW, via a Wayback snapshot). The main text is identical; the camera-ready adds App. E.3 and E.4 |
| 5 | Sato & Matsui, *Fast PLBF* | arXiv 2306.02846v3 (the NeurIPS 2023 camera-ready) and the GitHub repo atsukisato/FastPLBF (HEAD a4c6fa1, 2025-06-24; paper-era commit 78a76f3, 2023-11-15) |
| 6 | Sato & Matsui, *CLBF* | arXiv 2502.03696v1 (6 Feb 2025) **and** v2 (24 Aug 2026). The two differ substantially. The "ICLR 2025" venue is **not verified** (see §6) |
| 7 | Sato & Matsui, *Fast Construction of PLBF with Theoretical Guarantees* | arXiv 2410.13278v1 (17 Oct 2024) |

---

## 1. Kraska, Beutel, Chi, Dean, Polyzotis: Sec. 5 "Existence Index" (SIGMOD 2018)

**Design evaluated.**
- The main design is a classifier f with a threshold τ, plus an "overflow" (spillover) Bloom filter that stores the model's false negatives K_τ− = {x ∈ K | f(x) < τ} (Sec. 5.1.1).
- The alternative is a "model-hash" Bloom filter that uses d = f(x)·m as a hash (Sec. 5.1.2, App. E).

**Datasets (Sec. 5.2)**
- **Keys:** blacklisted phishing URLs from Google's transparency report, "1.7M unique URLs".
- **Non-keys:** "a mixture of random (valid) URLs and whitelisted URLs that could be mistaken for phishing pages". The count is **not stated**.
- **Assumption (Sec. 5.1):** non-keys come from observable historical queries, and future queries follow the same distribution.

**Classifier**
- Character-level RNN (a GRU) with sigmoid output, trained on log loss (Sec. 5.1.1).
- Main model: a 16-dimensional GRU with a 32-dimensional embedding per character. Its size is 0.0259 MB (Sec. 5.2).
- Fig. 10 also shows W=128,E=32 and W=32,E=32, where W is the RNN width and E the embedding size.
- Training hyperparameters (epochs, optimizer): **not stated**.

**Memory accounting**
- The model **is included**: "our model plus the spillover Bloom filter uses 1.31MB".
- How the filter memory is computed (formula or real bit array): **not stated**.
- *[derived]* The quoted 2.04 MB and 3.06 MB equal the standard formula n·log2(1/p)·log2(e) bits for n = 1.7M and p = 1% / 0.1%, taking MB = 10^6 bytes.
- Plot unit: Megabytes.

**Splits and threshold tuning**
- "We split our negative set randomly into train, validation and test sets." The ratios are **not stated**.
- τ is set on the validation set, and the FPR is reported on the test set.
- The FPR budget is split in half: FPR_τ = FPR_B = p*/2, so the overall FPR_O = FPR_τ + (1−FPR_τ)·FPR_B ≤ p* (Sec. 5.1.1).

**FPR targets**
- p* = 1%: τ set for 0.5% FPR on validation, giving FNR 55% and a test FPR of 0.4976%.
- p* = 0.1%: FNR 76%.
- Fig. 10 sweeps FPR from 0 to 2%; the individual points are **not stated**.
- App. E: p* = 0.1% (with a model-hash bitmap of m = 1,000,000 bits) and p* = 1%.

**Metrics:** memory footprint and FPR (plus the model's FNR). Sec. 5 reports no construction or query times.

**Figures**
- Fig. 9: architecture diagrams only.
- Fig. 10: y = Memory Footprint (Megabytes), 0–5; x = False Positive Rate (%), 0–2. Lines: BloomFilter and learned BF with W=128, 32, 16 (E=32). Phishing-URL data.

**Headline results**
- At 1% FPR the Bloom filter needs 2.04 MB; model plus spillover filter needs 1.31 MB (**−36%**).
- At 0.1% FPR: 3.06 MB → 2.59 MB (**−15%**).
- Covariate shift: validating and testing on random URLs only saves 60% vs a 1%-FPR BF; on whitelisted URLs only, 21%.
- Model-hash variant (App. E): 2.21 MB at p* = 0.1% (−27.4%) and 1.19 MB at p* = 1% (−41%).

---

## 2. Mitzenmacher: model and sandwiching (NeurIPS 2018; arXiv 1901.00902) [+ 1802.00884]

**Scope.**
- The paper is purely analytical: **no datasets, classifiers, memory measurements, splits or timings**. It gives numerical examples only.
- 1802.00884 is a 5-page precursor with the same Definitions 1–3 and Theorem 4, and no sandwiching. The one protocol fact it adds: an LBF's size is "|f| + |B|" (Sec. III.C).
- The separate sandwiching note arXiv 1803.01474 (cited as [9]) was **not read (not verified)**.

**Protocol-relevant definitions (Sec. 3.2)**
- **Def. 2** (FPR under a query distribution D): Pr_{y~D}(f(y) ≥ τ) + (1 − Pr_{y~D}(f(y) ≥ τ))·F(B).
- **Def. 3** (empirical FPR): false positives on a test set T (with T ∩ K = ∅) divided by |T|.
- **Theorem 4:** if the test set T and the query set Q are both drawn from D, then Pr(|X−Y| ≥ ε) ≤ e^{−Ω(ε²·min(|T|,|Q|))}.
- The paper draws three consequences:
  - τ can be picked by trying a finite set of candidate values.
  - The training negatives U need not come from D.
  - The test set must, however, match the future query distribution.

**Model (Sec. 4)**
- **Notation warning:** here **m = |K| is the number of keys**, not the number of bits.
- The oracle has false-positive probability Fp and produces Fn·m false negatives.
- The backup filter gets b·m bits, so it spends b/Fn bits per key it stores.
- A Bloom filter's FPR is modelled as α^(bits per key): α ≈ 0.6185 for a standard BF with the optimal number of hashes, α = 1/2 for a perfect-hash static filter.
- LBF FPR = Fp + (1−Fp)·α^{b/Fn}.
- A learned function of ζ bits helps iff ζ/m ≤ log_α(Fp + (1−Fp)·α^{b/Fn}) − b.

**Optimal sandwich sizes (Sec. 5.2)**
- **Setup.** The total budget b·m bits is split between an initial filter (b1·m bits) and a backup filter (b2·m bits).
- **FPR:** α^{b1}·(Fp + (1−Fp)·α^{b2/Fn}).
- **Eq. (1):** at the optimum, Fp / ((1−Fp)(1/Fn − 1)) = α^{(b−b1)/Fn} = α^{b2/Fn}.
- **Eq. (2):** **b2\* = Fn · log_α[ Fp / ((1 − Fp)(1/Fn − 1)) ]**. This is a constant, independent of the total budget b.
- **Initial (sandwich) filter:** **b1\* = b − b2\*** bits per key (the paper writes "Using b1\* = b − b2\*").
  - If the best b2 equals b, no initial filter is needed.
  - In bits: initial filter = (b − b2\*)·|K| bits; backup filter = b2\*·|K| bits, i.e. b2\*/Fn bits per stored false negative.
- **Gain condition** for an optimized sandwich with b1 > 0: ζ/m ≤ log_α(Fp/(1−Fn)) − Fn·log_α[Fp/((1−Fp)(1/Fn−1))]. For Fp = 0.01, Fn = 0.5, α = 0.6185 the paper gets ζ/m < ≈3.36.
- **The paper's worked example:** Fp = 0.01, Fn = 0.5, α = 0.6185 → "b2\* = (log_α 1/99)/2 ≈ 6". At b = 8 bits/key the FPR drops from ≈0.010045 to 0.005012; at b = 10, from ≈0.010066 to 0.001917.
- ⚠ **My arithmetic check of that example** *[derived]*:
  - Eq. (2) actually evaluates to b2\* = 9.564/2 ≈ **4.78**, not 6.
  - The paper's sandwich FPRs (0.005012, 0.001917) are what b2 = 6 produces. With b2 = 4.78 they would be ≈0.00426 and ≈0.00163.
  - The plain-LBF value at b = 8 computes to ≈0.010454, not the printed 0.010045. The b = 10 value (0.010066) and the 3.36 threshold do match the exact formulas.
  - **Implement Eq. (2) directly; don't hard-code "≈ 6".**
- **Sec. 4 example:** 1 byte/key gives a standard-BF FPR of ≈0.0214. An LBF with a 3-bit/key function and 5 bits/key of backup gives ≈0.0181 (more than 10% fewer false positives).
- **Later use.** Ada-BF sizes its sandwich baseline "by the formula in Mitzenmacher [2018]". PLBF App. D.1 shows sandwiching is a special case of PLBF with two regions.

---

## 3. Dai & Shrivastava: Ada-BF (NeurIPS 2020; arXiv 1910.09131v1 + NeurIPS PDF)

**Methods.**
- **Ada-BF:** one shared bit array; each score group j uses a different number of hash functions K_j.
- **Disjoint Ada-BF:** a separate Bloom filter per group, with lengths R_j (Secs. 3–4).

**Datasets**

| Task | Source | Size | Keys | Non-keys |
|---|---|---|---|---|
| Malicious URLs (Sec. 5.1) | "URLs dataset downloaded from Kaggle" | 485,730 unique URLs, 16.47% malicious | malicious (Fig. 2 caption: "keys (Malicious) and non-keys (Benign)"), ≈80.0K *[derived]* | benign, ≈405.7K *[derived]* |
| Virus scan (Sec. 5.2) | virus files from VirusShare; MD5 plus 53 file variables | 41,323 benign, 96,724 viral | viral files. Implied by the task framing, **not stated explicitly** | benign |
| Fake news (NeurIPS Sec. 6 only) | Kaggle fake-and-real-news dataset | 23,481 fake, 21,417 true ("cleaned version") | fake news. Implied, **not stated explicitly** | true news |

**Classifiers**
- **URLs:** sklearn RandomForestClassifier with 10 trees, at most 20 leaf nodes each, on 17 lexical features (host name length, path length, TLD length, …). Pickled model = **146 Kb**. Accuracy 0.93 (majority-class baseline 0.84).
- **Virus:** random forest with 15 trees, at most 5 leaf nodes each, ≈**136 Kb**. Accuracy 0.98 on the testing set.
- **Fake news:** naive Bayes on TF-IDF features. Model size **not stated**.
- Scores come from `predict_proba`.

**Memory accounting**
- The x-axis is "Bitmap Size (Kb)", where **Kb = kilobits** (Sec. 5.1 says so explicitly).
- For the learned methods, the x-value is the filter bits only; the model is **not** added.
- For fairness, the standard-BF baseline is given budget + model size ("346Kb to 646Kb"). Fig. 4 caption: "the bit budget of BF = bitmap size + learner size".
- Whether real bit arrays are measured, or a formula is used: **not stated**. The LBF's hash count is K = Round(R/n0·log 2).

**Budgets swept (no FPR targets; FPR is the output)**
- URLs: 200–500 Kb (Fig. 4a).
- Virus: 100–300 Kb (Fig. 4b).
- Fake news: 50–100 Kb (NeurIPS Fig. 6).
- LBF-vs-sandwich comparison: up to 800 Kb (URLs) and 500 Kb (virus) (arXiv App. B).

**Splits**
- URLs: a random 30% of URLs (145,719) trains the classifier.
- Virus: a random 20% of samples is the training set.
- Which data tunes τ, (K_max, c) or (g, c), and which data measures the FPR: **not stated**. Fake-news split: **not stated**.

**Filter hyperparameters**
- g groups. Thresholds follow p_j/p_{j+1} = c (estimated as m_j/m_{j+1} = c), with K_j − K_{j+1} = 1 (Sec. 3.1).
- **Ada-BF:** tunes (K_max, c) with K_min = 0.
- **Disjoint Ada-BF:** fixes R_g = 0 and searches (g, c) (Sec. 5.1).
- The search grids are **not stated**.
- **Baselines:** LBF tunes τ over [0, 1] for minimum FPR. Sandwiched LBF uses the optimal τ plus the Mitzenmacher sizes; on URLs it reduced to plain LBF because the optimal backup filter was larger than the budget.

**Metrics**
- FPR versus bitmap size.
- The NeurIPS version adds query cost: at 400 Kb, BF / LBF / Ada-BF / disjoint Ada-BF use 3.39 / 6.98 / 9.40 / 12.07 hashing operations per query, at "10 micro seconds per hash evaluations".
- Construction time: **not reported**.

**Figures (NeurIPS numbering)**
- **Fig. 2:** score histograms (log counts) of malicious keys and benign non-keys, URLs.
- **Fig. 3:** score histograms, virus dataset.
- **Fig. 4:** FPR vs Bitmap Size (Kb). (a) URLs, 200–500; (b) virus, 100–300. Methods: BF, LBF, sandwiched LBF, Ada-BF, disjoint Ada-BF.
- **Fig. 5:** FPR vs Bitmap Size (Kb), 200–500, for Ada-BF and disjoint Ada-BF with the number of groups fixed at 10, 11 or 12 versus "Optimal" (tuning both). The caption does **not state** the dataset. This is App. A Fig. 5 in the arXiv version.
- **Fig. 6 (NeurIPS only):** fake news, FPR vs Bitmap Size (Kb), 50–100, all five methods.
- **LBF vs sandwiched LBF over wider budgets:** arXiv App. B Fig. 6; NeurIPS supplementary Fig. A.1.

**Headline results**
- **URLs at 500 Kb:** Ada-BF has 81% lower FPR than LBF or sandwiched LBF; disjoint Ada-BF 84% lower.
- **URLs at fixed FPR:** ≈0.9% FPR needs 200 Kb (Ada-BF) vs more than 350 Kb (LBF). ≈0.35% FPR needs 300 Kb vs more than 500 Kb ("save over 40%").
- **Virus:** all learned BFs cut FPR by more than 98% vs a standard BF. Ada-BF variants are more than 80% below LBF. For 0.2% FPR, ≈150 Kb vs ≈300 Kb (a 50% reduction).
- **Fake news:** more than 70% lower FPR at the same memory; half the space at the same FPR.

---

## 4. Vaidya, Knorr, Mitzenmacher, Kraska: PLBF (ICLR 2021; arXiv v2 + camera-ready)

**Optimization (Sec. 3.2)**
- Minimize Σ_i |S|·(G(t_i) − G(t_{i−1}))·c·log2(1/f_i) **+ Size of Learned Model**, subject to Σ_i (H(t_i) − H(t_{i−1}))·f_i ≤ F and f_i ≤ 1.
- c = log2(e) for a standard BF (footnote 3); c = 1.0 for an "optimal" BF (App. D.3, footnote 6).
- Space saved vs a plain BF = c·|S|·D_KL(g, h) − model size (Eq. 10).

**Complexity**
- The DP over N score segments, DP_KL(N, k), costs **O(N²k)** (Sec. 3.3.2).
- The full algorithm (Alg. 3) tries every boundary for the last region, so its worst case is **O(N³k)** (App. C).

**Baselines (Sec. 4)**
- "Theoretically optimal" Bloom filter: the standard-BF space divided by log2(e) (footnote 4).
- Sandwiching and AdaBF.
- The standard BF appears only in App. E.1. The original LBF is excluded because "the sandwiching approach was strictly better".
- "We used the optimal Bloom filter as the backup bloom filter for all learned variants."

**Datasets (Sec. 4)**
- **URLs:** 103,520 (23%) malicious and 346,646 (77%) benign URLs, with 17 features (host name length, use of shortening, counts of special characters, etc.).
  - The text says "As in previous papers", but these counts differ from Ada-BF's URL set.
  - Which class is the key is not stated; malicious-as-key is implied.
- **EMBER:** 1.1M sha256 hashes scanned by VirusTotal in 2017. 400K malicious, 400K benign; the 300K unlabeled files are ignored. Features come with the dataset. Malicious-as-key is implied.
- **Synthetic:** key and non-key score distributions drawn from Zipfian distributions. Model size is 0. Key/non-key counts are **not stated**.

**Classifier**
- sklearn random forest; hyperparameters **not stated**.
- F1 = 0.99 (synthetic), 0.97 (URLs), 0.85 (EMBER).
- **Model size = the pickle file size on disk** (Sec. 4.1).

**Memory accounting**
- The model **is included**: "We include the size of the learned model with the size of the learned Bloom filter".
- Filter memory is **theoretical**: optimal-BF sizes with c = 1. App. D.3 calls the Sec. 4.1 gains conservative for that reason.
- Plot unit: "Space Used (in Kb)". Kb is **not defined**; the magnitudes fit kilobits rather than kilobytes *[derived]*.
- The ICLR runtime appendix (E.3/E.4) builds real backup filters with the Python `bloom-filter` package.

**Split (Sec. 4.1)**
- Quote: "We train the model on the entire key set and 40% of the non-key set. The thresholds and backup Bloom filters are then tuned using this model with the aim of achieving the fixed target F. The rest of the non-keys are used to evaluate the actual false positive rate."
- So: **40% of non-keys for training (and implicitly tuning) and 60% for testing.** Which non-key sample estimates H is not stated explicitly.

**Filter hyperparameters**
- N = 1000 segments, and **k = 5 regions for both PLBF and AdaBF** (Sec. 4.1).
- Fig. 2(D–F) varies k from 2 to 10, with a reference line at 25 regions. The authors conclude "4–6 regions should be sufficient".
- ICLR App. E.3 varies N over {50, 100, 500, 1000, 2000}.

**FPR targets**
- The F values plotted in Fig. 2(A–C) are **not listed**.
- F = 0.001 for Fig. 2(D–F) and Fig. 5. An empirical FPR of ≈0.001 for App. E.3 and E.4.

**Metrics**
- Space (Kb) vs FPR, and space saved vs k.
- ICLR camera-ready only: DP runtime (s) and construction-time breakdown (s), measured on a 2.8 GHz quad-core Intel Core i7 with 16 GB. The DP is implemented in Python.

**Figures and tables**
- **Fig. 2(A–C):** FPR (log) vs Space Used (Kb) for Synthetic, URLs and EMBER. Methods: optimal BF, sandwiching, AdaBF, PLBF. Key and non-key score histograms are shown underneath.
- **Fig. 2(D–F):** Space Saved (Kb) vs number of regions k (2–10) at F = 0.001, PLBF vs "PLBF with 25 regions".
- **Fig. 4 (App. E.1):** the same as Fig. 2(A–C) but against the standard BF.
- **Fig. 5 (App. E.2):** Space Used (Kb) vs model F1 (0.84–1.00) on synthetic data, varying the Zipf skew, at F = 0.001.
- **ICLR Tables 1 and 2 (App. E.3):** DP runtime and PLBF size vs N, at FPR ≈0.001.

  | N | URLs runtime | URLs size | EMBER runtime | EMBER size |
  |---|---|---|---|---|
  | 50 | 1.17 s | 187.6 Kb | 1.36 s | 2952.33 Kb |
  | 100 | 2.15 s | 184.37 Kb | 2.52 s | 2944.68 Kb |
  | 500 | 10.97 s | 183.63 Kb | 11.39 s | 2933.09 Kb |
  | 1000 | 26.94 s | 183.55 Kb | 25.26 s | 2928.76 Kb |
  | 2000 | 56.79 s | 182.85 Kb | 56.12 s | 2926.79 Kb |

- **ICLR Fig. 6 (App. E.4):** stacked construction time on URLs at FPR ≈0.001: model training, parameter estimation and key insertion. *[read from plot]* PLBF(N=1000) ≈35 s, PLBF(N=500) ≈19 s, PLBF(N=100) ≈10.5 s, AdaBF ≈9 s, sandwiching ≈9 s, standard BF ≈5 s.

**Headline results (Sec. 4.1)**
- **Same space** (400 / 500 / 3000 Kb for synthetic / URLs / EMBER): PLBF's FPR is 22× / 26× / 3× lower than sandwiching and 8.5× / 9× / 1.9× lower than AdaBF.
- **FPR = 0.001:** sandwiching needs 8.8× / 3.3× / 1.2× PLBF's space, and AdaBF 6× / 2.5× / 1.1×.

---

## 5. Sato & Matsui: Fast PLBF (NeurIPS 2023; arXiv 2306.02846v3)

**Methods**
- **Fast PLBF:** builds exactly the same structure as PLBF in **O(N²k)**, by reusing one DP table instead of rebuilding it for every j.
- **Fast PLBF++:** **O(Nk log N + Nk²)**, using a divide-and-conquer algorithm for monotone matrices. It builds the same structure as PLBF when the score distribution is "ideal", i.e. g_i/h_i is non-decreasing (Thm 4.3).

**Framework change used in all experiments (Sec. 5, App. D)**
- Instead of minimizing memory subject to F, they **minimize expected FPR subject to a backup-filter memory budget M** (Eq. 53).
- Among the candidate last-region boundaries j, they keep the one with the minimum expected FPR "calculated using the training data" (App. D, Alg. 5).

**Baselines (Sec. 5):** Bloom filter, Ada-BF, sandwiched LBF, PLBF. The baselines' own hyperparameters (Ada-BF groups or c, the sandwich τ grid) are **not stated**.

**Datasets (Sec. 5)**
- **Malicious URLs** (Kaggle, Siddhartha 2021; kaggle.com/datasets/sid321axn/malicious-urls-dataset).
  - 223,088 malicious URLs as keys (Fig. 8 labels them "Malicious (key)"), and 428,118 benign URLs as non-keys.
  - 20 lexical features, "such as URL length, use of shortening, number of special characters, etc."
- **EMBER:** 300,000 malicious (keys) and 400,000 benign (non-keys), with the dataset's features.
- **Artificial (App. G).**
  - Zipfian key and non-key score distributions "as in the original PLBF paper".
  - Non-monotonicity is added by 0, 10, 10², …, 10⁸ random swaps of adjacent segments, with 10 seeds per swap count.
  - Key/non-key counts and the Zipf parameters are **not stated**.

**Split (Sec. 5)**
- **URLs:** the training set is all malicious URLs plus 342,482 (80%) benign URLs; the test set is the remaining benign URLs (85,636 *[derived]*).
- **EMBER:** all malicious files plus 300,000 (75%) benign files for training; the remaining 100,000 benign files *[derived]* for testing.
- There is **no separate validation split**. The PLBF optimization uses the training data (App. D and E).

**Classifier**
- LightGBM. Model size **312 Kb** (URLs) and **1.19 Mb** (EMBER); training time 1.09 s and 2.71 s.
- LightGBM hyperparameters: **not stated**.

**Memory accounting**
- Sec. 5: "The memory usage of LBF is the total memory usage of the backup Bloom filters and the machine learning model." So the "Total Memory Usage [Mbit]" axis of Figs. 11, 18 and 21 includes the model.
- **The ablations are different.** Figs. 12–17 fix "the memory usage of the backup Bloom filters" at **500 Kb**, which excludes the model.
- The optimization uses c|S|·G_i·log2(1/f_i), with "c ≥ 1 … determined by the type of backup Bloom filters" (App. A).
- Whether the reported memory is a formula or real bit arrays: **not stated** in the paper. The repo uses the formula (§5.2).

**Filter hyperparameters**
- **N = 1000, k = 5** for Figs. 10, 11, 17, 18 and 21, "following the PLBF paper".
- The ablation grids are in the table below.
- App. E recommends **N ∼ 1000 and k ∼ 100**.

**Metrics**
- Construction time in seconds, split into three parts: inserting keys, training the model, and finding the optimal parameters.
- FPR on the test non-keys vs memory, and expected FPR on the training data (App. E).
- Query or reject time: **not reported**. Hardware and implementation language: **not stated** in the paper; the repo is pure Python.

**Headline results:** at k = 50, construction is up to **233× faster (fast PLBF)** and **761× faster (fast PLBF++)** than PLBF. Fast PLBF has exactly PLBF's accuracy; fast PLBF++ has at most **1.0019×** (URLs) and **1.000083×** (EMBER) PLBF's FPR.

### 5.1 Per-figure protocol

In every real-data figure the model is LightGBM, and the non-key split is **80/20 (URLs)** or **75/25 (EMBER)**, with all keys in training.

| Fig. | What is plotted | Data | N | k | Memory or F | Model counted in memory? | Was PLBF run at the largest N or k? Reported times |
|---|---|---|---|---|---|---|---|
| 8 | score histograms of keys and non-keys (log counts) | URLs, EMBER | – | – | – | – | – |
| 9 | g_i/h_i vs i | URLs, EMBER | 1000 | – | – | – | – |
| 10 | construction time [s], stacked bars. Methods: BF, Ada-BF, sandwiched LBF, PLBF, fast PLBF, fast PLBF++ | URLs, EMBER | 1000 | 5 | **not stated in Sec. 5.1**. The analogous App. F Fig. 17 uses a 500 Kb backup | n/a (time) | Yes, but only N = 1000 is run. Text: PLBF takes ">3 minutes to find the optimal t and f"; the fast variants take "<2 seconds". Speed-ups 50.8× / 34.3× (fast PLBF) and 63.1× / 39.3× (fast PLBF++) for URLs / EMBER. PLBF bar ≈2×10² s *[read from plot]* |
| 11 | FPR (log) vs Total Memory Usage [Mbit], all six methods | URLs (x ≈0.6–2.0), EMBER (x ≈1.4–3.0) | 1000 | 5 | Budgets not listed. PLBF-family markers sit at ≈0.56, 0.81, …, 2.06 Mbit (URLs) and ≈1.44 … 2.94 (EMBER). That fits model size + {0.25, …, 1.75} Mbit of backup *[read from plot / derived, unverified]* | **Yes** | Yes (N = 1000). Fast PLBF equals PLBF. Fast PLBF++ reaches at most 1.0019× (URLs) and 1.000083× (EMBER) PLBF's FPR |
| 12 | FPR vs N, and construction time [s] vs N (log–log). PLBF, fast PLBF, fast PLBF++ | URLs, EMBER | not listed in the text. The plot shows doubling steps from ≈8 to ≈8×10³ *[read from plot]* | 5 | backup BF fixed at 500 Kb | **No** (backup only) | **No.** The PLBF curve stops at N ≈ 10³, at ≈2×10² s (URLs) and ≈2.5×10² s (EMBER). Fast PLBF reaches ≈8×10³ in ≈60 s; fast PLBF++ stays at ≈4–7 s *[read from plot]*. The text gives no times; test FPR is ≈1.39–1.47×10⁻² on URLs |
| 13 | FPR vs k, and construction time vs k | URLs, EMBER | 1000 | not listed. Plot shows ≈3, 5, 7, 10, 20, 50, 100, 200, 500 *[read from plot]* | backup BF 500 Kb | No | **PLBF only up to k = 50**, at ≈3×10³ s *[read from plot]*. Text: at k = 50 fast PLBF is 233× / 199× faster and fast PLBF++ 761× / 500× faster (URLs / EMBER). The FPR stops improving at k ≈ 20 on EMBER and keeps improving to k ≈ 500 on URLs |
| 14 (App. E) | expected FPR on training data, vs N (k = 5) and vs k (N = 1000) | URLs, EMBER | varied | varied | 500 Kb | No | – |
| 15 (App. E) | FPR vs construction time, one curve per k | URLs, EMBER | 8, 16, …, 1024 | 3, 5, 10, 20 | 500 Kb | No | PLBF is run on the whole grid; its times go up to ≈10³ s *[read from plot]* |
| 16 (App. E) | fast-PLBF test FPR over an (N, k) grid with k < N | URLs, EMBER | text: 20, 50, 100, 200, 300, …, 1500 | text: 50, 100, 200, 300, …, 1400. **The caption swaps the two lists** | not stated (Figs. 14–15 use 500 Kb) | – | Fast PLBF only. Best URL setting N = 1300, k = 700 ("333 times faster than PLBF"); best EMBER N = 500, k = 50 ("45 times"). Whether PLBF was actually run there: **not stated** |
| 17 (App. F) | construction time: PLBF, PLBF on the relaxed problem, fast PLBF, fast PLBF++ | URLs, EMBER | 1000 | 5 | 500 Kb | n/a | PLBF ≈2×10² s *[read from plot]*. The relaxed variant is about as fast as fast PLBF (both O(N²k)) |
| 18 (App. F) | FPR vs total memory [Mbit], including the relaxed PLBF | URLs, EMBER | 1000 | 5 | as in Fig. 11 | Yes | The relaxed variant has at most 1.06× (URLs) and up to 1.48× (EMBER) PLBF's FPR |
| 19–20 (App. G) | histograms and g_i/h_i of the artificial sets (0–10⁸ swaps, seed 0) | artificial | 1000 (Fig. 20) | – | – | – | – |
| 21 (App. G) | FPR vs total memory on artificial data, seed 0 | artificial | 1000 | 5 | not listed | not stated (scores are generated, so there is no model) | – |
| 22 (App. G) | distribution of fast PLBF++'s FPR divided by PLBF's, per swap count | artificial, 10 seeds | as Fig. 21 (not restated) | as Fig. 21 | 0.25, 0.5, 0.75, 1.0, 1.25, 1.5 Mb | – | Identical to PLBF for ≤10³ swaps (240 runs). Below 1.1× up to 10⁷ swaps, except 14 cases. Up to 1.85× at 10⁸ swaps |

### 5.2 Authors' repo (github.com/atsukisato/FastPLBF)

These facts come from reading the code, not the paper.

- **Contents.**
  - Pure Python. `requirements.txt` pins `bloom-filter==1.3.3`, pandas and scikit-learn.
  - PLBF, FastPLBF and FastPLBFpp each come in two frameworks: `*_M.py` minimizes FPR under a memory budget `--M` (the paper's framework), and the plain versions minimize memory under a target `--F`.
- **Scores, not models.** There is **no classifier or feature-extraction code and no URL or EMBER data.** The input is a CSV with columns `key,label,score`, where label 1 marks a key. You must train the model and produce the scores yourself.
- **Different split.** The command-line scripts split non-keys with `train_test_split(negative_sample, test_size=0.7, random_state=0)`, i.e. 30% for construction and 70% for testing. This **differs from the paper's 80/20 (URLs) and 75/25 (EMBER)**. The 2023 code (commit 78a76f3) has the same split.
- **Memory is a formula, in bits.**
  - `SpaceUsed` computes Σ pos_num·log2(1/f)/ln 2 bits, the standard-BF formula with c = log2(e).
  - `OptimalFPR_M` uses the same c and the same units, so **M is in bits**. The paper's "500 Kb" is therefore about `--M 500000`, assuming 1 Kb = 1000 bits; the paper does not define Kb.
  - The printed "Memory Usage of Backup BF" is this formula value. The actual filters are `bloom_filter.BloomFilter(max_elements, error_rate=f_i)`, and the FPR is measured empirically on the test non-keys.
- **Toy run scripts.** `sh/runM.sh` (added 2025-06-24) runs N = 50, k = 5 and M ∈ {100, …, 3000} on the toy `data/example.csv`. These are not the paper's settings.
- **Post-paper smoothing change.** Commit 11d1fba (2025-06-24, "fix counting method") added add-one smoothing to the segment counts in `prList` and to the key counts in `insert_keys`. The paper-era code (78a76f3, 2023-11-15) had no smoothing, so results may differ slightly from the paper.
- **Complexity in the code.** `PLBF_M` calls `ThresMaxDivDP` for every j = k…N, which is O(N³k). `FastPLBF_M` builds one DP table and reuses it.

### 5.3 Which Fast PLBF figure to reproduce

**Recommendation: Fig. 12(a), the N ablation on Malicious URLs (k = 5, backup-BF memory fixed at 500 Kb).**

1. **Everything it needs is in the repo.** It uses only PLBF, fast PLBF and fast PLBF++ (`PLBF_M`, `FastPLBF_M`, `FastPLBFpp_M`). The Ada-BF and sandwiched baselines are not in the repo and are not needed here.
2. **Your model size doesn't matter.** Memory excludes the model, so your LightGBM need not be 312 Kb. The claims to reproduce are relative:
   - PLBF and fast PLBF give identical FPR, and fast PLBF++ is almost the same.
   - Construction time grows roughly as N³, N² and N log N respectively.
3. **The cost is bounded.** The paper itself stops PLBF at N ≈ 10³ (≈200 s). Fast PLBF reaches ≈8×10³ in ≈60 s, and fast PLBF++ takes seconds.

**Recipe**
1. Take the Kaggle sid321axn dataset. Keys are the 223,088 non-benign URLs.
2. Extract 20 lexical features (the paper doesn't give the exact list).
3. Train LightGBM (hyperparameters not given) on all keys plus 80% of benign URLs, and write the score CSV.
4. In the repo, change the split to `test_size=0.2`.
5. Run with `--M 500000 --k 5`, for N ∈ {8, 16, …, 8192}. Run PLBF only up to N = 1024.

Absolute FPR values (≈1.4×10⁻² in the paper, read from plot) and times will differ because the features, model and hardware differ.

**Alternatives**
- **Runner-up: Fig. 11(a)** restricted to BF plus the PLBF variants. A complete version would need your own Ada-BF and sandwiched LBF implementations.
- **Fig. 13** is expensive: PLBF at k = 50 took ≈3×10³ s in the paper.
- **Fig. 22** is under-specified: the artificial-data sizes and Zipf parameters are not given.

---

## 6. Sato & Matsui: Cascaded LBF (CLBF) (arXiv 2502.03696 v1 and v2)

**Versions and venue**
- **v1** (6 Feb 2025) is titled "…for **Optimal** Model-Filter Size Balance and Fast Rejection".
- **v2** (24 Aug 2026) is titled "…for **Optimizing** Model–Filter Size Balance and Fast Rejection". This matches your title, and its experiments changed substantially.
- arXiv lists **no venue** for either version.
- An OpenReview entry (id GOjr2Ms5ID) with the v1-style title exists but returned HTTP 403, so **ICLR 2025 acceptance and the camera-ready content are not verified**. Both arXiv versions are summarized below.

**Architecture and objective (both versions)**
- **Structure.**
  - D ML stages, where each stage is one boosting weak learner.
  - A Trunk BF (TBF_d) sits before each ML_d. If the score is ≥ θ_d, the query goes to a Branch BF (BBF_d).
  - K Final BFs (PLBF-style) follow ML_D.
- **Objective.** Minimize λ·M/M_BF + (1−λ)·R/R_BF subject to expected FPR ≤ F.
  - M_BF and R_BF are the memory and reject time of a classical BF with the same n and F, measured on the validation or calibration data (v1 Sec. 3.2; v2 Sec. 4, Eq. 3).
- **Memory.** M = Σ Size(ML_i) + Σ Size(TBF_i) + Σ Size(BBF_i) + Σ Size(FBF_k). In the optimizer, BF sizes are c·n·g·log2(1/f) with c = log2(e) (v2 Eqs. 4–7).
- **Expected reject time.** R = Σ_i Time(ML_i)·h_i^(t)·Π_{j≤i} f_j^(t). This approximates reject time by ML inference time only (v1 Eq. 4, v2 Eq. 8).
- **λ is the only trade-off parameter; there is no μ** (v2 Table 1).
- **How Size(ML) is measured** (for example, serialized XGBoost bytes): **not stated in v1 or v2.**

**Definition of reject time**
- **v1 (Sec. 1):** "the time it takes to answer 'q does not belong to S'". Experiments report "average reject time" in ns, measured on the test data (Sec. 4).
- **v2 (Sec. 6.4):** "the time required for the data structure to process a non-key query and return an answer. We measure it by averaging the query time over all test non-keys … an end-to-end time: for LBFs, the reject time includes the ML inference overhead as well as any additional operations within the data structure."

### 6a. v1 protocol (Feb 2025)

**Implementation:** C++, on an Intel Core i9-11900H @ 2.50 GHz with 64 GB, compiled with GCC 11.4.0 -O3, single-threaded (Sec. 4).

**Datasets and splits (Sec. 4)**
- **Malicious URLs** (Kaggle, Siddhartha 2021): 223,088 malicious URLs (the key set S) and 428,103 benign; 20 lexical features.
  - Benign URLs are split **80% train / 10% validation / 10% test**.
  - All malicious URLs are used for training and for validation.
- **EMBER:** 400,000 malicious and 400,000 benign files (the 200,000 unlabeled files are unused).
  - Benign files are split **10% train / 10% validation / 80% test**.
  - Malicious files: 10% for training, all of them for validation ("to avoid excessive training time").
- **Test-query counts:** **not stated** as numbers (≈42,810 for URLs and 320,000 for EMBER *[derived]*).
- **App. B "Random" dataset:** 700,000 uniform 20-dimensional vectors, 200,000 keys and 500,000 non-keys. Non-keys split 80/10/10.
- **App. E synthetic datasets:** each has 200,000 keys and 500,000 non-keys in 20 dimensions.
  - Separation-controlled: keys ~ N(0, I), non-keys ~ N(δ·1, I), with δ = 0, 0.5, …, 5.0.
  - Cluster-number-controlled: c = 1, 2, 4, …, 16384 clusters, with centers drawn from U[−10, 10].

**Model:** XGBoost with D̄ = num_round = 100. max_depth for the main runs is **not stated**; App. D ablates max_depth over 1, 2, 4, 6.

**CLBF settings**
- TBF FPR candidates are p⁰ … p^{P−1} with p = 0.5 and P = 20.
- Intermediate threshold θ_d is the top-α quantile of non-key scores, with α ∈ {0.5, 0.2, 0.1, …, 0.0001, 0.0}.
- The last stage uses PLBF's KL-divergence thresholds.
- K is **not stated**. The DP costs O(D̄P² + D̄PK).

**Sweeps**
- **Memory vs FPR (Sec. 4.1):** F from 0.1 to 0.001 (the exact points are not listed), λ = 1.0. PLBF is run with D ∈ {1, 10, 100}.
- **Memory vs reject time (Sec. 4.2):** F = 0.001, λ varied in [0, 1] (the values are not listed). Sandwiched LBF and PLBF are run with D = 1 … 100.

**Baselines**
- **Main text:** Bloom filter, PLBF, sandwiched LBF.
- **App. C additions:**
  - Disjoint Ada-BF: a C++ port of the authors' Python code. Its points are kept only if the FPR lies within 0.75–1.25 × 0.001. Its construction-time point is given as "200 MB" total memory, exactly as written in the paper.
  - PHBF: the authors' Python code and the CLBF authors' own C++ version, with s = 10 and k = 30.
  - HABF: the authors' C++ code, with bits per key from 1 to 15.
  - Fast PLBF, for the construction-time comparison.
- N and k for the PLBF baseline in v1: **not stated**.

**Figures**
- **Fig. 4:** FPR vs Memory Usage [kB] (URLs 0–375, EMBER 0–700). CLBF, BF, and PLBF with D = 100 / 10 / 1.
- **Fig. 5:** Average Reject Time [ns] vs Memory Usage [kB]. CLBF, BF, PLBF, sandwiched LBF.
- **Figs. 6–7 (App. B):** the model-vs-filter memory split chosen by CLBF as D̄ varies, and PLBF's memory as D varies. F = 0.001; URLs, EMBER and Random.
- **Figs. 8–9 (App. C):** memory vs FPR and memory vs reject time for all baselines.
- **Fig. 10 (App. C):** construction time, split into scoring and configuration time.
- **Figs. 11–13 (App. D):** the max_depth ablation.
- **Figs. 14–16 (App. E):** the synthetic datasets, and memory vs δ and c at F = 0.001.

**Headline results**
- Up to **24% less memory** than PLBF with D = 10 or 100 (EMBER, F = 0.01).
- Up to **14× shorter reject time** than PLBF (EMBER, at ≈500 kB).
- On EMBER, CLBF's minimum memory is ≈400 kB, while no sandwiched LBF configuration goes below 500 kB.
- Construction takes ≈10–40% longer than existing LBFs (App. C.3), and up to 1.8× in App. D.

### 6b. v2 protocol (Aug 2026)

**Implementation:** the same machine. Everything is C++ except the Optuna Bayesian optimization and the original PHBF code, which are Python (Sec. 6).

**Baselines (Sec. 6.1)**
- Bloom filter, from a public C++ implementation.
- PLBF in C++ with **N = 100 segments and K = 8 regions**, built with Fast PLBF.
- Sandwiched LBF in C++, choosing among 100 candidate thresholds.
- G-PLBF (PLBF tuned by the Gama framework) with N = 100 and K = 8.
- ELBF with Δ = 0.1, ε = 0.01, δ = 0.01, sweeping its total space budget T.
- PHBF, both Python and C++, with s = 100 and k = 30.
- HABF, the authors' C++ code, with bits_per_key from 1 to 15.
- Ada-BF and disjoint Ada-BF are excluded.

**Model (Sec. 6.2):** XGBoost with num_round = D̄ = 100 and **max_depth = 4**.
- App. B varies the model with D̄ = 10: max_depth ∈ {2, 4, 8}, a linear classifier (lr 1e-3, 50 epochs), and a shallow NN (one hidden layer of width 10, lr 1e-3, 50 epochs).
- Both the linear classifier and the NN are "trained in a boosting framework".
- In those runs the other LBFs use D ∈ {1, 5, 10} for FPR plots and D = 1 … 10 for reject-time plots.

**Datasets (Sec. 6.3, Tables 2–3; |S| = keys, |Q| = non-keys excluding the test set)**

| Dataset | Dim. | \|S\| | \|Q\| | Keys |
|---|---|---|---|---|
| URL | 20 | 223,088 | 418,103 | malicious URLs |
| Ember | 2,381 | 400,000 | 390,000 | malicious files |
| Higgs | 28 | 5,829,123 | 5,160,877 | signal (label 1) |

- App. C adds 11 more datasets (14 in total):
  - Nine Kitsune splits: 115 dimensions, attack traffic = keys.
  - MNIST: three random digit classes = keys; 21,604 keys and 38,396 non-keys.
  - DNA: 14-mers of human chromosome 14; 49,906,253 keys and 49,906,253 non-keys.
- **Split.** All keys are used for training and calibration. Q is split **90% training / 10% calibration**, and **10,000 test non-keys per dataset** are held out, never used for training or calibration.

**CLBF settings**
- 𝒫 = {1, 0.5, …, 0.5^{P−1}} with P = 20.
- The DP costs O(D̄PK + D̄P²), "with D̄ ≈ 100, P ≈ 20, and K ≈ 10". The exact K used in experiments is **not stated**.
- θ candidates are the upper α-quantiles of calibration non-key scores, α ∈ {0.1, 0.01, 0.001, 0.0001, 0.0}.
- "CLBF w/ Optuna" adds 100 iterations of Bayesian optimization of θ.

**Sweeps**
- **Memory vs FPR:** F from 0.1 to 0.001, λ = 1.0, D̄ = 100; the other LBFs use D ∈ {1, 10, 100}. The figure annotates F ∈ {0.1, 0.01, 0.001}.
- **Memory vs reject time:** F = 0.001, λ ∈ [0, 1], with λ ∈ {0.0, 0.9, 1.0} annotated. At λ = 0, D = 0 and CLBF becomes a plain Bloom filter.
- **Ablations:** F = 0.001.

**Metrics (Sec. 6.4)**
- Memory: the ML model plus all BF components.
- FPR on the 10,000 test non-keys.
- Reject time, as defined above.
- Construction time = ML training + calibration + configuration (including BenchmarkClassicBF) + adding keys.

**Figures**
- **Fig. 5:** FPR vs Memory Usage [kB] for URL, Ember and Higgs, all methods, with the chosen D annotated.
- **Fig. 6:** Reject Time [ns] vs Memory Usage [kB].
- **Fig. 7:** reject-time distributions at F = 0.001 at matched memory: ≈220 kB (URL), 460 kB (Ember), 9,700 kB (Higgs). CLBF, PLBF, sandwiched LBF.
- **Fig. 8:** construction time.
- **Figs. 9–10:** memory vs D̄ for CLBF, and memory vs D for PLBF.
- **Fig. 11:** the ML-model variants.
- **Figs. 12–16:** all 14 datasets.

**Headline results**
- Up to **17% less memory** than the best PLBF (Ember, F = 0.005).
- Up to **14.6× faster rejection** than PLBF (Higgs, at ≈9,250 kB).
- On Ember, CLBF's minimum is 321 kB, while no sandwiched LBF configuration goes below 465 kB.
- Construction takes 1.003–1.23× as long as sandwiched LBF. The configuration step is up to 16× longer, but it is only 0.3–24% of the total.
- Sandwiched LBF itself takes 180–1,100,000× longer to build than a plain BF. The Optuna variant takes 4.1–66.4× longer than plain CLBF.
- App. B: up to 65× faster rejection (Higgs, shallow NN, 9,190 kB).
- Against Gama: up to 25× better on the memory–reject-time trade-off and up to 6× faster construction.
- Kitsune [SSDP] at F = 0.01: 3.3 kB vs 1,684 kB for a BF, a 99.8% reduction.

---

### 6c. Authors' repo (github.com/atsukisato/CascadedLBF), from reading the code

These facts come from the code, pinned at commit 5927949 (2026-08-24, the same day as arXiv v2).
They fill several of the "not stated" items above.

- **Language.** C++17 with the XGBoost C API. Python is used only for preprocessing and plots.
  The reproducible environment is Docker (Ubuntu 22.04). The repo's README calls it "the
  implementation for CLBF". It lives in the first author's account, like FastPLBF, so it is
  very likely the official code, not a third-party one.
- **Model size, which the paper does not state.** `get_xgboost_model_size_kb` saves the booster
  with `XGBoosterSaveModel` and returns the file size / 1000. The per-stage sizes
  (`get_xgboost_model_sizes`) are the size differences between prefix models of 1…D trees
  (`reduce_xgboost_model`). So memory is **serialized XGBoost bytes**, matching our plan's rule.
- **URL preprocessing** (`experiment/preprocess/url_preprocess.py`).
  - Label = `type != "benign"`. Features are the 20 lexical ones: `url_len`, 13 character
    counts, `abnormal_url`, `https`, `digits`, `letters`, `Shortining_Service`,
    `having_ip_address`.
  - Whitespace is stripped, and `"www."` is removed with a *regex* replace, where `.` matches
    any character.
  - **No deduplication.**
- **Split** (`split_all` in `common.py`, called with `pos_train_frac = pos_val_frac = 1.0,
  pos_test_num = 10000, neg_test_num = 10000, neg_train_frac = 0.9, neg_val_frac = 0.1`,
  seed 42).
  - All keys go into both train and validation.
  - 10,000 non-keys (and 10,000 keys) are held out for test.
  - The remaining non-keys are split 90 / 10 into train / validation.
  - This matches v2. The function's docstring still describes an older 10k / 10k scheme.
- **Hashing.**
  - Each key string becomes a uint64 via djb2 (`str2uint64_hash`).
  - `fastfilter_cpp` `BloomFilter` then applies murmur64 finalizer + random seed, with
    word-level double hashing.
  - Sizing: bits per key = −ln F / ln²2, and k = round(bits per key · ln 2).
- **Experiment grids** (`scripts/`).
  - XGBoost with max_depth ∈ {2, 4, 8}, num_boost_round ∈ {1…10, 20…100}, eta = 0.3.
  - F ∈ {0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001} with λ = 1.
  - λ ∈ {0, 0.1, …, 0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999, 1.0} at F = 0.001.
  - The code also has a μ parameter, always 0.
  - Test queries: 10,000 non-keys (`pos_query_ratio = 0`).
- **Baselines shipped:** Bloom, PLBF, sandwiched LBF, ELBF, PHBF (Python and C++), HABF, and
  CLBF + Optuna. It also ships boosted linear and shallow-NN models.

**Spot check (main session).** The load-bearing Fast PLBF facts were re-read verbatim in the
arXiv v3 PDF:
- "all malicious URLs and 342,482 (80%) benign URLs as the training set";
- LightGBM, "312 Kb and 1.19 Mb";
- "Figure 12 … backup Bloom filters is fixed at 500 Kb and k is fixed at 5".

## 7. Sato & Matsui: "Fast Construction of PLBF with Theoretical Guarantees" (arXiv 2410.13278v1)

**Venue:** not stated. The arXiv note reads "substantial text overlap with arXiv:2306.02846".

**New relative to paper 5 (Sec. 1, Table 1)**
- Fast PLBF# with O(Nk log k) construction.
- Fast PLBF++'s worst case improved to O(Nk log N).
- A bound on fast PLBF++'s memory-efficiency gap when the score distribution is not ideal.

**Protocol (Sec. 5): identical to paper 5.**
- **Malicious URLs:** 223,088 malicious / 428,118 benign, 20 features; all keys plus 80% of benign for training, the rest for testing.
- **EMBER:** 300,000 malicious / 400,000 benign; 75% of benign for training.
- **Model:** LightGBM, 312 Kb / 1.19 Mb, trained in 1.09 s / 2.71 s.
- **Memory:** backup BFs plus the model, in the memory-constrained framework.
- **Settings:** N = 1000, k = 5; ablations with a 500 Kb backup BF.
- **Artificial data:** Zipf plus swaps, with 0.25–1.5 Mb of memory.

**Results**
- **At N = 1000, k = 5:** fast PLBF 50.8× / 34.3×, fast PLBF++ 63.1× / 39.3×, fast PLBF# 67.2× / 40.8× faster than PLBF (URLs / EMBER).
- **Memory vs FPR:** fast PLBF++ and fast PLBF# build the same structure as PLBF "in all cases".
- **k ablation:** fast PLBF++ has at most 1.022× / 1.007× and fast PLBF# at most 1.007× / 1.015× PLBF's FPR (URLs / EMBER).
- **At k = 50:** 233× / 199× (fast PLBF), 761× / 500× (fast PLBF++), 778× / 507× (fast PLBF#).
- **Artificial data at 10⁸ swaps:** up to 1.85× (fast PLBF++) and 1.83× (fast PLBF#) PLBF's FPR.

---

## Cross-paper comparison

| Paper | Dataset(s) | Keys / non-keys | Classifier | Model size counted in memory? | Non-key split (model / tuning / test) | FPR targets or memory budgets |
|---|---|---|---|---|---|---|
| Kraska '18, Sec. 5 | Google transparency-report phishing URLs | 1.7M / not stated | char-GRU (16-dim, 32-dim embedding; 0.0259 MB) | Yes | random train / val / test; ratios not stated; τ set on val | 1%, 0.1% (Fig. 10 sweeps 0–2%) |
| Mitzenmacher '18 | none (analytical) | – | – | ζ appears in the analysis | test set must match the query distribution (Thm 4) | examples at b = 8 and 10 bits/key |
| Ada-BF '20 | Kaggle URLs; VirusShare; fake news (NeurIPS only) | 485,730 URLs with 16.47% malicious; 96,724 viral / 41,323 benign; 23,481 fake / 21,417 true | random forest (10 trees ≤20 leaves; 15 trees ≤5 leaves); naive Bayes on TF-IDF | No for LBFs; the BF baseline gets extra model bits | 30% (URLs) or 20% (virus) of the data trains the model; the rest is not stated | budgets 200–500 Kb (URLs), 100–300 Kb (virus), 50–100 Kb (fake news) |
| PLBF '21 | URLs; EMBER; synthetic Zipf | 103,520 / 346,646; 400K / 400K; not stated | sklearn RF (pickle size) | Yes (with theoretical optimal-BF backups) | 40% train and tune / 60% test | F values in Fig. 2(A–C) not listed; 0.001 for the k ablation |
| Fast PLBF '23 | Kaggle Malicious URLs; EMBER; artificial | 223,088 / 428,118; 300,000 / 400,000; not stated | LightGBM (312 Kb; 1.19 Mb) | Yes in Figs. 11 and 18; **no** in ablations (500 Kb backup only) | 80/20 (URLs), 75/25 (EMBER); the training data also drives the optimization | memory-constrained; ≈0.25–1.75 Mbit of backup (from the plot); 500 Kb in ablations |
| CLBF v1 '25 | Kaggle Malicious URLs; EMBER (+ Random, synthetic) | 223,088 / 428,103; 400,000 / 400,000 | XGBoost, 100 rounds | Yes | URLs 80/10/10; EMBER 10/10/80 (train / val / test) | F 0.1 → 0.001 with λ = 1; F = 0.001 with λ ∈ [0, 1] |
| CLBF v2 '26 | URL, Ember, Higgs (+11 in the appendix) | 223,088 / 428,103; 400,000 / 400,000; 5,829,123 / 5,170,877 (each non-key total = \|Q\| + 10,000 *[derived]*) | XGBoost, 100 rounds, max_depth 4 | Yes | 90% train / 10% calibration, plus a fixed 10,000-query test set | F 0.1 → 0.001 with λ = 1; F = 0.001 with λ ∈ [0, 1] |
| Fast PLBF extension '24 (2410.13278) | as Fast PLBF | as Fast PLBF | LightGBM | as Fast PLBF | as Fast PLBF | as Fast PLBF |

## The five most important protocol differences: PLBF vs Fast PLBF vs CLBF

1. **Objective / sweep axis:** PLBF fixes a target F and minimizes space. Fast PLBF minimizes expected FPR under a backup-memory budget M. CLBF minimizes λ·memory + (1−λ)·reject time subject to expected FPR ≤ F.
2. **Memory accounting:** PLBF counts the RF pickle size plus theoretical optimal-BF backups (c = 1), in "Kb". Fast PLBF counts LightGBM plus standard-BF backups in Mbit for Fig. 11, but its ablations fix the backup alone at 500 Kb. CLBF counts all its filters (c = log2 e) plus the XGBoost prefix it chooses (D ≤ D̄), in kB. Only CLBF optimizes the model size itself.
3. **Non-key splits:** PLBF uses 40% for training and tuning and 60% for testing. Fast PLBF uses 80/20 (URLs) or 75/25 (EMBER), with no validation set. CLBF has a separate validation or calibration set: v1 uses 80/10/10 (URLs) and 10/10/80 (EMBER); v2 uses 90/10 plus a fixed 10,000-query test set.
4. **Same dataset names, different data:** PLBF's URLs (103,520 / 346,646, RF) are not the Kaggle set used by Fast PLBF and CLBF (223,088 / 428,1xx, LightGBM or XGBoost). EMBER is 400K / 400K in PLBF and CLBF but 300K / 400K in Fast PLBF.
5. **Hyperparameters and metrics:** PLBF uses N = 1000, k = 5 and reports FPR and space (runtime only in the ICLR appendix). Fast PLBF uses N = 1000, k = 5 plus N and k ablations, and headlines construction time (Python). CLBF v2's PLBF baseline uses N = 100, K = 8, its own settings are P = 20, D̄ = 100 and a λ sweep, and it adds reject time in ns measured in C++.

## Sources

- Kraska et al.: https://arxiv.org/abs/1712.01208
- Mitzenmacher: https://arxiv.org/abs/1901.00902 · https://arxiv.org/abs/1802.00884
- Ada-BF: https://arxiv.org/abs/1910.09131 · NeurIPS 2020 PDF: https://proceedings.neurips.cc/paper_files/paper/2020/file/86b94dae7c6517ec1ac767fd2c136580-Paper.pdf
- PLBF: https://arxiv.org/abs/2006.03176 · ICLR 2021: https://openreview.net/forum?id=6BRLOfrMhW (camera-ready PDF read via a Wayback Machine snapshot)
- Fast PLBF: https://arxiv.org/abs/2306.02846 · code: https://github.com/atsukisato/FastPLBF
- CLBF: https://arxiv.org/abs/2502.03696 (v1 and v2) · OpenReview entry (not accessible, HTTP 403): https://openreview.net/forum?id=GOjr2Ms5ID
- Fast construction of PLBF with guarantees: https://arxiv.org/abs/2410.13278
- Kaggle Malicious URLs dataset (Fast PLBF ref. [17]): https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset
