#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REALLY_ROOT="${REALLY_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
GPU_ID="${GPU_ID:-0}"
SEED="${SEED:-42}"
TIMESTAMP="$(date +%Y%m%d-%H%M%S)"
EXPERIMENT_ID="toolhop__recall_curve__${TIMESTAMP}__seed${SEED}"

DATA_DIR="${REALLY_ROOT}/data/ToolHop"
BASE_MODEL="${REALLY_ROOT}/model/Qwen3-Embedding/Qwen3-Embedding-0.6B"
RUN_DIR="${REALLY_ROOT}/result/RecallCurve/ToolHop/${EXPERIMENT_ID}"
MODEL_ROOT="${REALLY_ROOT}/model/RecallCurve/ToolHop/${EXPERIMENT_ID}"
TOOLRETRIEVER_MODEL="${MODEL_ROOT}/ToolRetriever"
DYGTR_MODEL="${MODEL_ROOT}/DyGTR"
CURVE_DIR="${RUN_DIR}/curve"

TOOLRETRIEVER_TRAIN="${REALLY_ROOT}/src/ToolRetriever/train_query_tool.py"
DYGTR_TRAIN="${REALLY_ROOT}/src/DyGTR/train_dynamic_sdd.py"
CURVE_SCRIPT="${SCRIPT_DIR}/recall_curve.py"
TOOL2VEC_RUNNER="${REALLY_ROOT}/src/tool2Vec/run_tool2vec.py"
TGR_RUNNER="${REALLY_ROOT}/src/TGR/run_toolhop_tgr.py"
COLT_RUNNER="${REALLY_ROOT}/src/colt/train.py"
TOOL2VEC_OUTPUT="${RUN_DIR}/tool2vec"
TGR_OUTPUT="${RUN_DIR}/tgr"
COLT_OUTPUT="${RUN_DIR}/colt"

required_paths=(
  "${DATA_DIR}/train_question_set.json"
  "${DATA_DIR}/train_tool_set.json"
  "${DATA_DIR}/test_question_set.json"
  "${DATA_DIR}/test_tool_set.json"
  "${DATA_DIR}/graphe_data/tool_tool_graph2"
  "${DATA_DIR}/graphe_data/history_graph/history_graph_edges.jsonl"
  "${BASE_MODEL}"
  "${TOOLRETRIEVER_TRAIN}"
  "${DYGTR_TRAIN}"
  "${CURVE_SCRIPT}"
  "${TOOL2VEC_RUNNER}"
  "${TGR_RUNNER}"
  "${COLT_RUNNER}"
)
for path in "${required_paths[@]}"; do
  [[ -e "${path}" ]] || { echo "Missing required path: ${path}" >&2; exit 1; }
done
[[ ! -e "${RUN_DIR}" && ! -e "${MODEL_ROOT}" ]] || {
  echo "Output already exists: ${EXPERIMENT_ID}" >&2
  exit 1
}
mkdir -p "${RUN_DIR}"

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

run_stage "ToolRetriever full fine-tuning (3 epochs)" \
  python "${TOOLRETRIEVER_TRAIN}" \
    --question-file "${DATA_DIR}/train_question_set.json" \
    --tool-file "${DATA_DIR}/train_tool_set.json" \
    --test-question-file "${DATA_DIR}/test_question_set.json" \
    --test-tool-file "${DATA_DIR}/test_tool_set.json" \
    --base-model-path "${BASE_MODEL}" \
    --output-dir "${TOOLRETRIEVER_MODEL}" \
    --device cuda:0 --epochs 3 --batch-size 4 --grad-accum 32 \
    --eval-batch-size 16 --patience 99 --seed "${SEED}" \
    --gradient-checkpointing --log-every 10

run_stage "DyGTR training (3 epochs)" \
  python "${DYGTR_TRAIN}" \
    --question-file "${DATA_DIR}/train_question_set.json" \
    --tool-file "${DATA_DIR}/train_tool_set.json" \
    --test-question-file "${DATA_DIR}/test_question_set.json" \
    --test-tool-file "${DATA_DIR}/test_tool_set.json" \
    --seed-tool-tool-dir "${DATA_DIR}/graphe_data/tool_tool_graph2" \
    --edges-file "${DATA_DIR}/graphe_data/history_graph/history_graph_edges.jsonl" \
    --base-model-path "${BASE_MODEL}" \
    --output-dir "${RUN_DIR}/dygtr_artifacts" \
    --graph-dump-dir "${RUN_DIR}/dygtr_graphs" \
    --best-model-dir "${DYGTR_MODEL}" \
    --epochs 3 --beta 0.234 --lr 3.36e-5 --temperature 0.093 \
    --hard-neg-per-anchor 1 --refresh-start 3 --refresh-every 1 \
    --pos-topk 6 --pos-threshold 0.801 \
    --batch-size 4 --tool-pair-batch-size 4 --grad-accum 32 \
    --eval-batch-size 16 --encode-chunk-size 4 \
    --patience 99 --seed "${SEED}" --gradient-checkpointing --dump-graphs

run_stage "Tool2Vec training-free retrieval" \
  python "${TOOL2VEC_RUNNER}" \
    --datasets toolhop --data-root "${REALLY_ROOT}/data" \
    --model "qwen=${BASE_MODEL}" --output-dir "${TOOL2VEC_OUTPUT}" \
    --top-k 1 3 5 10 20 50 100 --batch-size 16 --max-seq-length 512 \
    --gpu "${GPU_ID}"

run_stage "TGR graph propagation (3 rounds)" \
  python "${TGR_RUNNER}" \
    --split-dir "${DATA_DIR}" --model "qwen=${BASE_MODEL}" \
    --output-dir "${TGR_OUTPUT}" --rounds 3 \
    --top-k 1 3 5 10 20 50 100 --batch-size 16 --max-seq-length 512 \
    --device cuda:0

run_stage "COLT semantic + collaborative training (3 + 3 epochs)" \
  python "${COLT_RUNNER}" \
    --split-dir "${DATA_DIR}" --base-model "${BASE_MODEL}" \
    --output-dir "${COLT_OUTPUT}" --backbone qwen --gpu "${GPU_ID}" --mode ood \
    --semantic-epochs 3 --semantic-lr 2e-5 --semantic-batch 4 \
    --epochs 3 --lr 1e-4 --collab-batch 512 --patience 99 \
    --encode-batch 16 --max-seq-length 512 \
    --top-k 1 3 5 10 20 50 100 --seed "${SEED}"

model_args=(
  --model "Zero-shot=${BASE_MODEL}"
  --model "ToolRetriever=${TOOLRETRIEVER_MODEL}"
  --model "DyGTR=${DYGTR_MODEL}"
)
metric_args=(
  --metrics "Tool2Vec=${TOOL2VEC_OUTPUT}/toolhop/qwen/tool2vec_metrics.json"
  --metrics "COLT=${COLT_OUTPUT}/training_summary.json"
  --metrics "TGR=${TGR_OUTPUT}/qwen/tgr_metrics.json"
)

run_stage "Unified Recall@K evaluation and plotting" \
  python "${CURVE_SCRIPT}" \
    --data-dir "${DATA_DIR}" --output-dir "${CURVE_DIR}" \
    --device cuda:0 --encode-batch-size 16 \
    --top-k 1 3 5 10 20 50 100 "${model_args[@]}" "${metric_args[@]}"

echo "Real curve outputs: ${CURVE_DIR}"
echo "Experiment models:  ${MODEL_ROOT}"
