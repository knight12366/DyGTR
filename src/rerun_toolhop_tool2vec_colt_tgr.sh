#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REALLY_ROOT="${REALLY_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
GPU_ID="${GPU_ID:-2}"
SEED="${SEED:-42}"
EXPERIMENT_ID="${EXPERIMENT_ID:?Set EXPERIMENT_ID to the existing RecallCurve experiment ID}"

DATA_DIR="${REALLY_ROOT}/data/ToolHop"
BASE_MODEL="${REALLY_ROOT}/model/Qwen3-Embedding/Qwen3-Embedding-0.6B"
RUN_DIR="${REALLY_ROOT}/result/RecallCurve/ToolHop/${EXPERIMENT_ID}"
OUTPUT_ROOT="${RUN_DIR}/classic_three_rerun"

TOOL2VEC_RUNNER="${REALLY_ROOT}/src/tool2Vec/run_tool2vec.py"
COLT_RUNNER="${REALLY_ROOT}/src/colt/train.py"
TGR_RUNNER="${REALLY_ROOT}/src/TGR/run_toolhop_tgr.py"

required_paths=(
  "${RUN_DIR}/curve/metrics/zero_shot.json"
  "${RUN_DIR}/curve/metrics/toolretriever.json"
  "${RUN_DIR}/curve/metrics/dygtr.json"
  "${DATA_DIR}"
  "${BASE_MODEL}"
  "${TOOL2VEC_RUNNER}"
  "${COLT_RUNNER}"
  "${TGR_RUNNER}"
)
for path in "${required_paths[@]}"; do
  [[ -e "${path}" ]] || { echo "Missing required path: ${path}" >&2; exit 1; }
done
[[ ! -e "${OUTPUT_ROOT}" ]] || {
  echo "Output already exists: ${OUTPUT_ROOT}" >&2
  exit 1
}
mkdir -p "${OUTPUT_ROOT}"

format_seconds() {
  local seconds="$1"
  printf '%02d:%02d:%02d' "$((seconds / 3600))" "$(((seconds % 3600) / 60))" "$((seconds % 60))"
}

run_stage() {
  local label="$1"
  shift
  local started now elapsed pid status
  started="$(date +%s)"
  echo "[$(date '+%F %T')] ${label} started on physical GPU ${GPU_ID}"
  "$@" &
  pid=$!
  while kill -0 "${pid}" 2>/dev/null; do
    sleep 60 & wait $! || true
    if kill -0 "${pid}" 2>/dev/null; then
      now="$(date +%s)"
      elapsed="$((now - started))"
      echo "[$(date '+%F %T')] ${label} running | elapsed $(format_seconds "${elapsed}") | pid ${pid}"
      nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu \
        --format=csv,noheader,nounits -i "${GPU_ID}" || true
    fi
  done
  set +e
  wait "${pid}"
  status=$?
  set -e
  elapsed="$(($(date +%s) - started))"
  echo "[$(date '+%F %T')] ${label} finished | status ${status} | elapsed $(format_seconds "${elapsed}")"
  return "${status}"
}

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:128}"

run_stage "Tool2Vec training-free retrieval" \
  python "${TOOL2VEC_RUNNER}" \
    --datasets toolhop --data-root "${REALLY_ROOT}/data" \
    --model "qwen=${BASE_MODEL}" --output-dir "${OUTPUT_ROOT}/tool2vec" \
    --top-k 1 3 5 10 20 50 100 --batch-size 16 --max-seq-length 512 \
    --gpu "${GPU_ID}"

run_stage "COLT semantic and collaborative training (3 + 3 epochs)" \
  python "${COLT_RUNNER}" \
    --split-dir "${DATA_DIR}" --base-model "${BASE_MODEL}" \
    --output-dir "${OUTPUT_ROOT}/colt" --backbone qwen --gpu "${GPU_ID}" --mode ood \
    --semantic-epochs 3 --semantic-lr 2e-5 --semantic-batch 4 \
    --epochs 3 --lr 1e-4 --collab-batch 512 --patience 99 \
    --encode-batch 16 --max-seq-length 512 \
    --top-k 1 3 5 10 20 50 100 --seed "${SEED}"

run_stage "TGR graph propagation (3 rounds)" \
  python "${TGR_RUNNER}" \
    --split-dir "${DATA_DIR}" --model "qwen=${BASE_MODEL}" \
    --output-dir "${OUTPUT_ROOT}/tgr" --rounds 3 \
    --top-k 1 3 5 10 20 50 100 --batch-size 16 --max-seq-length 512 \
    --device cuda:0

echo "Completed classic methods: Tool2Vec, COLT, TGR"
echo "Results: ${OUTPUT_ROOT}"
echo "Tool2Vec metrics: ${OUTPUT_ROOT}/tool2vec/toolhop/qwen/tool2vec_metrics.json"
echo "COLT metrics:     ${OUTPUT_ROOT}/colt/training_summary.json"
echo "TGR metrics:      ${OUTPUT_ROOT}/tgr/qwen/tgr_metrics.json"
