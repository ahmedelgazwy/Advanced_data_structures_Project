# Handoff: idea 1, round 2 on the server

For the Claude Code agent on the server, 2026-11-08. The Phase 5 handoff is done and its
results are in [PR #1](https://github.com/ahmedelgazwy/Advanced_data_structures_Project/pull/1).
This round only **runs experiments and brings the CSVs back**. The analysis and write-up happen
on the PC.

## What changed (branch `person-b-idea1-round2`)

The Phase 5 run showed that the CLBF optimizer ignored each stored filter's fixed bytes. So it
chose very deep cascades with cheap q8 trees (up to 59 stages, 125 filters), and they were
built up to 4.7% over plan. Round 2 fixes this and adds an ablation:

- **Compact framing.** `lbf/filters/clbf.py` stores its internal filters with 1 byte for an
  accept-all or empty filter and 6 bytes plus the bit array otherwise. Seeds come from one base
  seed. Serialization version 2.
- **Fixed costs.** `lbf/optimize/cascade.py` (`FixedCosts`) charges those bytes inside the DP,
  so the plan equals the built size to within about 50 bytes.
- **Ablation switches:** `branches`, `trunks`, `regions`, `fixed_depth`, `allow_bloom`,
  `fixed_costs` (see `docs/filters.md`, "Round 2").
- **Configs:**

  | Config | Data | Builds |
  |---|---|---|
  | `idea1_round2_url_dev` | validation only | 175 |
  | `idea1_round2_words_dev` | validation only | 160 |
  | `final_clbf_v2_url` | test + 3 shift sets | 175 |
  | `final_clbf_v2_words` | test + 1 shift set | 150 |

  The final configs are CLBF only, and frozen.
- **Gate.** `scripts/check_round2_gate.py` reads only the development CSV. It passes when:
  - there are no false negatives;
  - every built filter is within 1% of plan;
  - `auto` is never more than 0.3% worse than the best single format.

  `scripts/run_round2.sh` runs each final config only if its gate passes.

## Steps

```bash
cd ~/ADSP/Advanced_data_structures_Project
git fetch && git checkout person-b-idea1-round2 && git pull
source ~/.venvs/lbf/bin/activate
pytest -q                                        # expect 208 passed, 2 skipped (third_party)
tmux new -s round2
OMP_NUM_THREADS=1 bash scripts/run_round2.sh     # URL and words in parallel; ~3-4 h
```

**Monitoring:**
- `cat results/run_round2.log` gets one line per step;
- the gate output is in `results/gate_round2_<dataset>.txt`;
- a CSV is written only when its config finishes.

**If a gate fails,** its final config is not run. Do **not** change the gate or the configs to
make it pass. Report the gate log to the user; the fix belongs on the PC.

## After the runs

1. **Check:**
   - `false_negatives` is 0 in all four CSVs;
   - both gates passed;
   - `results/test_access.log` gained exactly one entry per final config that ran.
2. **Print the tables** for the user: `python -m lbf.eval.tables url --round2` and
   `python -m lbf.eval.tables words --round2`.
3. **Commit** `results/idea1_round2_*_dev.csv`, `results/final_clbf_v2_*.csv`,
   `results/gate_round2_*.txt` (results/*.log is gitignored) on `person-b-idea1-round2`. Put the
   gate result in the commit message.
4. **Bring it back.** The server has no GitHub credentials, so make a bundle as last time:
   `git bundle create ~/ADSP/person-b-idea1-round2.bundle person-b-idea1-round2`.
   Tell the user its path. If credentials have since been added, push instead.

Rules from the Phase 5 handoff still hold:
- test data only inside the logged guard;
- never edit frozen `final_*` configs;
- commit, but don't push or merge unless the user asks.
