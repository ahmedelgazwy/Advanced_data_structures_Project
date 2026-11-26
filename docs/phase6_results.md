# Phase 6 evaluation provenance

The frozen configurations were run once each on November 26, 2026, at
`8839c54`, in a clean detached worktree. GitHub fetch and shared-server SSH
were unavailable. No matching final outputs or local access-log entries were
found before the runs. The local audit log recorded one guarded opening per
configuration. Both used the previously prepared local data and the fitted
model cache. No model or filter parameters changed after freezing.

| Artifact | SHA-256 |
| --- | --- |
| `experiments/configs/final_idea3_url.yaml` | `88e16da7a3ab25f188d3c6193e76d94b0b6e4e6734f8f676aa318410600e17a5` |
| `experiments/configs/final_neural_words.yaml` | `46514c5b5ffcb14f9402aed82554bc344582b3e951b52e6b2fb64369898ff7e5` |
| Local `data/processed/url/manifest.json` | `1654c068308c1da44cd1c78b2cf4f860559f958c63fbedd5e46e7cff3cf8d3c6` |
| Local `data/processed/words/manifest.json` | `7ecb1f856350a8a34318361448350f391e536fec2d08eb10a07569464b62531b` |
| Local `data/shifted/url/top_sites.csv` | `c12217158d4727ff32970b5195ee84ca3e410f92fe3cc114f2c2a87933f188bd` |

Both prepared datasets passed the manifest checksum and split-disjointness
checks. The original server benchmark has 99,016 top-sites negatives. The local
snapshot has 99,017. Historical Bloom FP counts match the Phase 6 counts for
URL test, PhiUSIIL, unseen domains, words test, and Markov at each shared
target and seed. The two top-sites snapshots produce different FP counts,
and the row-count difference alone cannot account for them. The paired Idea 3
treatments and their Bloom reference all use the same local snapshot.

The development CSVs contain only validation and validation-proxy records
(Idea 3) or only validation records (neural words). Frozen filter/target
choices match the saved selection CSVs. The separate Idea 1 round-2 gates
apply to the CLBF revisions. Phase 6 used the validation-selection protocol
in [the Person A task list](person_a_next_steps.md).

## Commands and verification

The benchmark commands used Python 3.12.13, LightGBM 4.6.0, NumPy 2.5.3 and
PyTorch 2.14.1 on arm64 macOS, with `OMP_NUM_THREADS=1`,
`OPENBLAS_NUM_THREADS=1` and `VECLIB_MAXIMUM_THREADS=1`. In the detached
worktree, `LBF_DATA_DIR` pointed to the existing repository's `data/`, and
`LBF_ACCESS_LOG` pointed to its `results/test_access.log`. The runs used the
following commands with temporary output paths. Their CSVs were then copied
to `results/`.

```sh
python -m lbf.eval.benchmark experiments/configs/final_idea3_url.yaml --output /private/tmp/cosc520-person-a/final_idea3_url.csv
python -m lbf.eval.benchmark experiments/configs/final_neural_words.yaml --output /private/tmp/cosc520-person-a/final_neural_words.csv
```

Use `python -m lbf.eval.phase6` to validate the existing CSVs and regenerate
the two LaTeX tables. It checks target, model, seed and split coverage,
false negatives, false-positive counts and Wilson limits, serialized model
and total memory accounting, and the recorded timing samples. It reads
benchmark output only.

Idea 3 produced 900 rows and neural words produced 100, with zero false
negatives. Latency is measured on 300 sampled negatives per split at hash
seed 0. The two evaluations shared the local host for part of their runs,
so timings are indicative. Wilson intervals are per seed and per split.
All hash seeds for a split use the same query set.
