#!/usr/bin/env bash
# Fetch the upstream baseline code at pinned commits into third_party/ (gitignored).
#   FastPLBF    - Sato & Matsui, NeurIPS 2023 (Python): PLBF, fast PLBF, fast PLBF++
#   CascadedLBF - Sato & Matsui, ICLR 2025 (C++ / XGBoost): CLBF and its baselines
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p third_party

fetch() {  # name url commit
  if [ ! -d "third_party/$1/.git" ]; then
    git clone --quiet "$2" "third_party/$1"
  fi
  git -C "third_party/$1" fetch --quiet origin "$3" 2>/dev/null || true
  git -C "third_party/$1" checkout --quiet "$3"
  echo "$1 @ $(git -C "third_party/$1" rev-parse --short HEAD)"
}

fetch FastPLBF    https://github.com/atsukisato/FastPLBF.git    a4c6fa1e9970ed9a9a78f7599b9a55f22f1aeaa6
fetch CascadedLBF https://github.com/atsukisato/CascadedLBF.git 5927949a3df1789a6dead4adc6e33a844f1b94c9
