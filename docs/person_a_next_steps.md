# Person A (Ruben): next steps, weeks 9–12

Written 2026-11-08 by Person B (Ahmed), after the Phase 5 final benchmark. This file lists
what is yours to do next, with the numbers you need. The full results are in
`docs/phase5_report.md`, on branch `person-b-phase5`, under review in
[PR #1](https://github.com/ahmedelgazwy/Advanced_data_structures_Project/pull/1).

## Deadline and schedule

**Final deadline: November 30.** We aim to submit on **November 28**, leaving 2 days of buffer.

| Dates | Ruben | Ahmed | Milestone |
|---|---|---|---|
| Nov 8–11 | Review and merge PR #1; design idea 3 (direction a, below) and its validation-only shift proxy | Round-2 server run (CLBF fix, ablation); write up idea 1 | **Nov 11:** PR #1 merged |
| Nov 12–18 | Idea-3 development experiments; train neural models for words on the server (it runs while you work) and do their development run | Final-report skeleton (LaTeX); filters, reproduction, idea-1 and complexity sections | **Nov 18:** idea-3 and words-neural final configs frozen |
| Nov 18–19 | Final test runs for idea 3 and words-neural (server, overnight) | Main-benchmark section, final figures | **Nov 19:** all experiments done |
| Nov 20–24 | Models, idea-3 and robustness sections | Integrate the sections, check every number against the CSVs, merge branches into `main`, reproducibility README | **Nov 24:** full report draft |
| Nov 25–27 | Slides for models and idea 3; proofread | Slides for filters and idea 1; proofread | **Nov 27:** slides done |
| Nov 28 | Submit | Submit | **Nov 28:** submission (deadline Nov 30) |

**What is in scope, given the time:**
- **Must:** task 1 (PR review), task 2 (idea 3) and task 3 (neural models for words), plus the
  write-up.
- **Only if idea 3 is finished early:** task 4 (ONNX/NumPy timing).
- **Dropped:** task 5 (INT4 neural storage).
- **Idea 3: do direction a first** (training-side augmentation). It needs no new filter code
  and targets the PhiUSIIL failure directly. Direction b (an online monitor) only if a is done
  by about Nov 15.

## Where we are

Phase 5 is done for both datasets, on the test split plus all shift sets, with 5 seeds and zero
false negatives in 14,145 rows.

**Your neural models win on memory.** On URLs at 1% FPR, PLBF and Ada-BF with your compact GRU
need 56 KB (2.13 bits/key), against 85 KB for the best GBDT filter and 254 KB for a Bloom
filter. At 0.1%, the tiny transformer gives 109 KB against 151 KB (GBDT) and 380 KB (Bloom).
- CLBF can't use neural models, because it needs per-tree scores.
- With GBDT models only, CLBF, PLBF and Ada-BF are within 1–3% of each other.

**They are slow to query** (server, per query): GRU 2.3 ms, tiny transformer 0.39 ms,
CNN 0.15 ms, GBDT 0.12 ms, Bloom filter 1 µs. The CNN with PLBF (73.6 KB at 1%) is the best
memory/speed compromise.

**They are less robust.** Shift-set FPR divided by test FPR, URLs, 1% target, for each filter's
smallest configuration:

| Filter (model chosen by memory) | PhiUSIIL 2024 | Top sites | Unseen domains |
|---|---|---|---|
| Bloom filter | 1.00× | 1.01× | 0.98× |
| PLBF, GRU | 93× (FPR 100%) | 3.22× | 2.00× |
| Ada-BF, GRU | 92× (FPR 100%) | 3.70× | 1.99× |
| LBF / sandwiched, transformer | 97× (FPR 100%) | 2.02× | 1.57× |
| PLBF, GBDT q8 | 102× (FPR 100%) | 1.77× | 0.79× |
| Ada-BF, GBDT q8 | 97× (FPR 100%) | 1.37× | 0.81× |
| LBF / sandwiched, GBDT q8 | 98× (FPR 100%) | 0.63× | 0.70× |
| CLBF, GBDT q8 | 96× (FPR 100%) | 1.99× | 0.76× |

- **PhiUSIIL** (2024 legitimate URLs, all written `https://www.…`): every learned filter
  accepts every query. This is the scheme shortcut from `docs/phase0-2_report.md`: in our data
  most malicious URLs carry a scheme and most benign ones don't.
- **Words:** the `markov4` shift gives 2.2–2.4× for PLBF, Ada-BF and CLBF. The GBDT's AUC there
  is only about 0.85, so learned filters save just 11–26%.

## Your tasks, in priority order

### 1. Review PR #1 (about 1 hour)

Three places merge your Oct 27 work:
- **`lbf/models/gbdt.py`:**
  - `INTEGRAL_FEATURES` decides whether thresholds are floored integers (your `quantized`
    idea, used by idea-1 q32/q16/q8 for URLs) or float32.
  - `CharGBDTModel` refuses `quantized`.
  - Your lazy scoring now reads the feature functions and width from the class (`FEATURE_ROW`,
    `N_FEATURES`).
- **`lbf/eval/benchmark.py`** keeps your `model_bytes = filt.model_bytes` and
  `candidate_model_bytes`.

Merge the PR when you're happy. Ahmed's round-2 work continues on `person-b-idea1-round2`.

### 2. Idea 3: distribution-shift robustness (your Phase 6 idea; the main remaining item)

**Goal:** a learned filter whose FPR under shift stays near target (the plan's success
criterion: degrading about 1.3× where the baselines triple), at a memory cost you report. The
table above is the baseline to beat. Two directions from the plan; try at least one.

**a) Remove the shortcut on the training side.** Train with negatives whose surface form is
randomised:
- add or remove `http(s)://` and `www.`;
- optionally use the same augmentation on keys, or feed the model a normalised URL.

The filter code doesn't change: filters freeze whatever model they are given. Expected effect:
PhiUSIIL drops from 100% FPR toward the target. Watch the memory cost on the normal test set:
the model loses an easy feature.

**b) Detect the shift on the filter side.** Add an online FPR monitor:
- keep a reservoir of recent queries verified as negatives;
- when the estimated FPR exceeds k × target, raise the threshold or route to the backup
  filter (or grow it).

This needs a query-stream experiment: for example, test negatives, then a switch to
PhiUSIIL. Report FPR over time and the extra memory.

**Protocol (keep it as strict as Phase 5):**
- Tune only on train/validation data. For a development-time shift you may build *proxies
  from validation data*, for example validation negatives rewritten as `https://www.…`.
  Never look at the shift sets while developing.
- Freeze the config, then run once on test + shift sets. Copy the structure of
  `experiments/configs/final_url.yaml`, with 5 seeds and the memory budget chosen on the
  original distribution (`best_per_target`).
- Report "shift FPR / test FPR" with Wilson intervals: `python -m lbf.eval.tables url --final`
  and the right panel of `report/figures/final_url.png` do this already.
- Shift sets are read only inside `lbf.data.splits.test_set_access(...)`; every read is logged.

### 3. Neural models for the words dataset

GBDT is the bottleneck there, and your character models are generic.
1. Train the char CNN, GRU and tiny transformer on words with the same specs as
   `neural_url_dev.yaml`: `python -m lbf.eval.train_models <config>` caches the fits.
2. Run a development config like `neural_url_dev.yaml` with `dataset: words`.
3. After the development check, run a final config (words test + `markov4`) once.

Expected: much better than GBDT's 11–26% saving, if the models reach a higher AUC.

### 4. Fair timing for the neural models

The plan says to export small models to ONNX or plain NumPy for timing. The PyTorch
per-query cost (2.3 ms for the GRU) dominates every neural filter's query time. A NumPy or
ONNX forward pass for the CNN and transformer would make the speed comparison fair. Add it
as a model option and re-measure `mean_query_ns` / `mean_reject_ns`.

### 5. Dropped for time (kept for the report's future work): lower-precision neural storage

Your compact format stores weights as INT8. At 0.1% the tiny transformer is 16.7 KB of a
109 KB filter (15%), a far larger model share than the CLBF trees, where idea 1 found only
2–8%.
- An INT4 (or mixed-precision) format, `to_bytes("int4")`, would let PLBF and Ada-BF trade
  model bytes against filter bytes, which is exactly idea 1's question.
- Filters already freeze the stored copy, so lossy formats stay correct.
- If you add the format, Ahmed can run the format sweep.

### 6. Write-up: the report and slides drafts are ready for your sections

Ahmed drafted the whole report and the slides on branch **`final-report`**:
- `report/final.tex` (12 pages now; target 12–15);
- `report/slides.tex` (15 slides, Beamer).

They reuse your Milestone 1 setup and bibliography. Every place for your text is an orange
box made by `\todoA{...}`; search for `todoA` and replace each box with your text. Your parts:
- the abstract and conclusion sentences on idea 3;
- **Models** in §3 (architectures, training, accuracy per byte);
- **neural models on words** in §6;
- **§9, idea 3**, in full;
- the matching slides 7 and 14.

**Compile:** `tectonic -X compile final.tex`, run inside `report/`. Tectonic is a single
binary that downloads the LaTeX packages it needs (https://tectonic-typesetting.github.io).
Or upload `report/` to Overleaf. Figures are read from `report/figures/`.

The original task 6 list, for reference:

- **Models section of the final report:** accuracy per byte, the native/compact/quantized
  sizes, training cost (your `training_metadata`), and the robustness results.
- **Slides** for the models and idea 3.

## Practical notes

- **Shared server** (`~/ADSP/Advanced_data_structures_Project`):
  - venv `~/.venvs/lbf` (Python 3.11 via `uv`; the system Python is 3.8);
  - data already prepared from the PC's `data/raw`. Don't download it again: the Tranco list
    changes daily;
  - use `tmux`, and cap threads (`OMP_NUM_THREADS`) because the server is shared;
  - the server has no GitHub credentials. Bring results back as a git bundle, or add a deploy
    key.
- **Run times:** `scripts/run_phase5.sh` took about 5 h on the server with both datasets in
  parallel. The model cache in `data/cache/` (server only) holds the fitted GBDT and neural
  URL models.
- **Don't edit** `experiments/configs/final_*.yaml`: they were frozen before the test runs.
  Make new configs for new methods.
- **Tests:** `pytest -q` (210 pass on `person-b-idea1-round2`).
