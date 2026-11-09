#!/usr/bin/env bash
# Idea 1, round 2 (revised CLBF optimizer), unattended. Per dataset:
#
#   idea1_round2_<ds>_dev  (validation only: formats, lambda sweep, ablation)
#   -> scripts/check_round2_gate.py <ds>  (development results only)
#   -> final_clbf_v2_<ds>  (test + shift sets, only if the gate passed)
#
#   bash scripts/run_round2.sh              # URL and words in parallel (~4 GB RAM)
#   PARALLEL=0 bash scripts/run_round2.sh   # one after the other
#   PYTHON=/path/to/python bash scripts/run_round2.sh
#
# Needs the prepared data (python -m lbf.data.prepare all). Logs: results/<config>.log; one line
# per step in results/run_round2.log. Fitted models are reused from data/cache/.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
PARALLEL=${PARALLEL:-1}
STATUS=results/run_round2.log

run() {
  "$PY" -m lbf.eval.benchmark "experiments/configs/$1.yaml" --overwrite > "results/$1.log" 2>&1
  local code=$?
  echo "$(date '+%F %T') $1 exit=$code" | tee -a "$STATUS"
  return $code
}

chain() {
  local ds=$1
  run "idea1_round2_${ds}_dev" || return 1
  if "$PY" scripts/check_round2_gate.py "$ds" > "results/gate_round2_${ds}.txt" 2>&1; then
    echo "$(date '+%F %T') gate ${ds}: passed" | tee -a "$STATUS"
    run "final_clbf_v2_${ds}"
  else
    echo "$(date '+%F %T') gate ${ds}: FAILED, final not run (see results/gate_round2_${ds}.txt)" | tee -a "$STATUS"
    return 1
  fi
}

"$PY" -c "import lbf.data.splits as s; assert s.is_available('url') and s.is_available('words')" \
  || { echo "data missing: run  python -m lbf.data.prepare all"; exit 1; }
echo "$(date '+%F %T') start (parallel=$PARALLEL)" | tee -a "$STATUS"
if [ "$PARALLEL" = 1 ]; then
  chain url & chain words & wait
else
  chain url; chain words
fi
echo "$(date '+%F %T') done" | tee -a "$STATUS"
