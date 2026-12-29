#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export REALLY_ROOT="${REALLY_ROOT:-${PROJECT_ROOT}}"

case "${1:-all}" in
  all)
    bash "${SCRIPT_DIR}/run_four_datasets_six_methods_mrr_recall100.sh"
    ;;
  toolhop-recall)
    bash "${SCRIPT_DIR}/run_toolhop_recall_curve.sh"
    ;;
  apibank-mrr)
    bash "${SCRIPT_DIR}/run_apibank_mrr_compare.sh"
    ;;
  *)
    echo "Usage: bash eval/evaluate.sh {all|toolhop-recall|apibank-mrr}" >&2
    exit 2
    ;;
esac

