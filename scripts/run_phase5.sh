#!/usr/bin/env bash
# Phase 5 + idea-1 experiments, unattended: development runs (validation only), then the final
# benchmark (test split + shift sets, opened once). Two chains, URL and words:
#
#   url:    idea1_url_dev                  -> final_url
#   words:  clbf_words_dev, idea1_words_dev -> final_words
#
#   bash scripts/run_phase5.sh               # both chains in parallel (needs ~8 GB RAM)
#   PARALLEL=0 bash scripts/run_phase5.sh    # one chain after the other (about twice as long)
#   PYTHON=/path/to/python bash scripts/run_phase5.sh
#
# Needs `python -m lbf.data.prepare all` first. Per-config logs: results/<config>.log;
# one line per finished config in results/run_phase5.log. Every config is re-run from scratch
# (--overwrite); fitted models are cached in data/cache/ and reused.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
PARALLEL=${PARALLEL:-1}
STATUS=results/run_phase5.log

run() {
  "$PY" -m lbf.eval.benchmark "experiments/configs/$1.yaml" --overwrite > "results/$1.log" 2>&1
  local code=$?
  echo "$(date '+%F %T') $1 exit=$code" | tee -a "$STATUS"
  return $code
}

url_chain() { run idea1_url_dev; run final_url; }
words_chain() { run clbf_words_dev; run idea1_words_dev; run final_words; }

"$PY" -c "import lbf.data.splits as s; assert s.is_available('url') and s.is_available('words')" \
  || { echo "data missing: run  python -m lbf.data.prepare all"; exit 1; }
echo "$(date '+%F %T') start (parallel=$PARALLEL)" | tee -a "$STATUS"
if [ "$PARALLEL" = 1 ]; then
  url_chain & words_chain & wait
else
  url_chain; words_chain
fi
echo "$(date '+%F %T') done" | tee -a "$STATUS"
grep -h "WARNING\|Error" results/idea1_*_dev.log results/clbf_words_dev.log results/final_*.log | head -20
