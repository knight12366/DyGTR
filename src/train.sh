#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DATASETS="${DATASETS:-ToolHop}"

bash "${SCRIPT_DIR}/../run.sh" train
