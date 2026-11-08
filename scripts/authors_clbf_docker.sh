#!/usr/bin/env bash
# Phase 5 reproduction: run the authors' C++ CLBF pipeline on the URL dataset in Docker and copy
# the results to results/authors_clbf/. Needs Docker Desktop running and data/raw from
# `python -m lbf.data.prepare url`. The repo, the build and the models live in the Docker volume
# `clbf-ref` (outside OneDrive; Linux line endings), so re-runs skip finished steps.
set -euo pipefail
export MSYS_NO_PATHCONV=1  # stop Git Bash on Windows rewriting /workspace/... into C:/Program Files/Git/...
cd "$(dirname "$0")/.."
COMMIT=5927949a3df1789a6dead4adc6e33a844f1b94c9

docker build -q -t cascaded-lbf third_party/CascadedLBF
docker volume create clbf-ref >/dev/null
if ! docker ps -a --format '{{.Names}}' | grep -qx clbf-ref; then
  docker run -d --name clbf-ref -v clbf-ref:/workspace cascaded-lbf sleep infinity >/dev/null
fi
docker start clbf-ref >/dev/null
docker exec clbf-ref bash -c "test -d /workspace/.git || (git clone -q https://github.com/atsukisato/CascadedLBF.git /tmp/r \
  && cd /tmp/r && git checkout -q $COMMIT && git submodule update -q --init --recursive && cp -a /tmp/r/. /workspace/)"
docker exec clbf-ref mkdir -p /workspace/data/url
docker cp data/raw/malicious_urls/malicious_phish.csv clbf-ref:/workspace/data/url/malicious_phish.csv
docker cp scripts/authors_clbf_url.sh clbf-ref:/workspace/run_url.sh
docker exec clbf-ref bash -c "sed -i 's/\r$//' /workspace/run_url.sh && bash /workspace/run_url.sh"

rm -rf results/authors_clbf && mkdir -p results/authors_clbf
docker cp clbf-ref:/workspace/results/url results/authors_clbf/results
docker exec clbf-ref bash -c "cd /workspace && find models/url -name info.json -o -name config.json | tar -cf /tmp/info.tar -T -"
docker cp clbf-ref:/tmp/info.tar results/authors_clbf/info.tar
(cd results/authors_clbf && tar -xf info.tar && rm info.tar)
echo "results copied to results/authors_clbf/"
