#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

python "${SCRIPT_DIR}/build_ood_splits.py" \
  --pool-dir "${POOL_DIR:-${PROJECT_ROOT}/data/Toolbench/source}" \
  --out-dir "${OUT_DIR:-${PROJECT_ROOT}/data/Toolbench/ood_strict}" \
  --test-ratio "${TEST_RATIO:-0.5}" \
  --n-clusters "${N_CLUSTERS:-100}" \
  --seed "${SEED:-42}"

