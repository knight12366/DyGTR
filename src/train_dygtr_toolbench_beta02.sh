#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REALLY_ROOT="${REALLY_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
GPU_ID="${GPU_ID:-0}"
SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-10}"

# ---- method knobs. Defaults reproduce the original beta=0.2 dynamic-graph run.
# ---- BETA=0            -> no tool-tool loss at all      (ablation A)
# ---- REFRESH_START=999 -> seed graph, never refreshed   (ablation B)
BETA="${BETA:-0.2}"
LR="${LR:-2e-5}"
REFRESH_EVERY="${REFRESH_EVERY:-1}"
REFRESH_START="${REFRESH_START:-2}"
POS_THRESHOLD="${POS_THRESHOLD:-0.5}"
POS_PER_TOOL_CAP="${POS_PER_TOOL_CAP:-5}"
PATIENCE="${PATIENCE:-3}"
TAG="${TAG:-}"

# ---- memory knobs (V100 32G). These do NOT change the loss: the effective
# ---- batch stays BATCH_SIZE*GRAD_ACCUM=128 and the encoder forward is only
# ---- chunked, so lowering ENCODE_CHUNK_SIZE is the first thing to try on OOM.
BATCH_SIZE="${BATCH_SIZE:-32}"
TOOL_PAIR_BATCH_SIZE="${TOOL_PAIR_BATCH_SIZE:-32}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
ENCODE_CHUNK_SIZE="${ENCODE_CHUNK_SIZE:-8}"
MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-512}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-32}"
LOG_EVERY="${LOG_EVERY:-20}"

# Fragmentation was part of the earlier OOM (1.6 GiB reserved-but-unallocated).
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

TIMESTAMP="$(date +%Y%m%d-%H%M%S)"
# beta goes into the name, so ablations never collide with the main run.
BETA_SLUG="beta$(printf '%s' "${BETA}" | tr '.' 'p')"
EXPERIMENT_ID="toolbench__dygtr__${BETA_SLUG}${TAG:+__${TAG}}__${TIMESTAMP}__seed${SEED}"

DATA_DIR="${REALLY_ROOT}/data/Toolbench"
TRAIN_SCRIPT="${REALLY_ROOT}/src/DyGTR/train_dynamic_sdd.py"
BASE_MODEL="${BASE_MODEL:-${REALLY_ROOT}/model/Qwen3-Embedding/Qwen3-Embedding-0.6B}"
RUN_DIR="${REALLY_ROOT}/result/Toolbench/DyGTR/${EXPERIMENT_ID}"
RESULT_DIR="${RUN_DIR}/artifacts"
GRAPH_DIR="${RUN_DIR}/graphs"
BEST_MODEL_DIR="${REALLY_ROOT}/model/DyGTR/Toolbench/${EXPERIMENT_ID}"
LOG_FILE="${RUN_DIR}/training.log"

required_paths=(
  "${TRAIN_SCRIPT}"
  "${DATA_DIR}/train_question_set.json"
  "${DATA_DIR}/train_tool_set.json"
  "${DATA_DIR}/test_question_set.json"
  "${DATA_DIR}/test_tool_set.json"
  "${DATA_DIR}/graphe_data/tool_tool_graph2"
  "${DATA_DIR}/graphe_data/history_graph/history_graph_edges.jsonl"
  "${BASE_MODEL}"
)

for required_path in "${required_paths[@]}"; do
  if [[ ! -e "${required_path}" ]]; then
    echo "Required path does not exist: ${required_path}" >&2
    exit 1
  fi
done

if [[ -e "${RUN_DIR}" || -e "${BEST_MODEL_DIR}" ]]; then
  echo "Experiment output already exists: ${EXPERIMENT_ID}" >&2
  exit 1
fi

mkdir -p "${RUN_DIR}"

command=(
  python "${TRAIN_SCRIPT}"
  --question-file "${DATA_DIR}/train_question_set.json"
  --tool-file "${DATA_DIR}/train_tool_set.json"
  --test-question-file "${DATA_DIR}/test_question_set.json"
  --test-tool-file "${DATA_DIR}/test_tool_set.json"
  --seed-tool-tool-dir "${DATA_DIR}/graphe_data/tool_tool_graph2"
  --edges-file "${DATA_DIR}/graphe_data/history_graph/history_graph_edges.jsonl"
  --base-model-path "${BASE_MODEL}"
  --output-dir "${RESULT_DIR}"
  --graph-dump-dir "${GRAPH_DIR}"
  --best-model-dir "${BEST_MODEL_DIR}"
  --beta 0.2
  --refresh-every 1
  --refresh-start 2
  --epochs "${EPOCHS}"
  --seed "${SEED}"
  --batch-size "${BATCH_SIZE}"
  --tool-pair-batch-size "${TOOL_PAIR_BATCH_SIZE}"
  --grad-accum "${GRAD_ACCUM}"
  --encode-chunk-size "${ENCODE_CHUNK_SIZE}"
  --max-seq-length "${MAX_SEQ_LENGTH}"
  --eval-batch-size "${EVAL_BATCH_SIZE}"
  --log-every "${LOG_EVERY}"
  --skip-oom-steps
  --gradient-checkpointing
  --dump-graphs
)

printf '%q ' PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF}" \
  CUDA_VISIBLE_DEVICES="${GPU_ID}" "${command[@]}" > "${RUN_DIR}/command.txt"
printf '\n' >> "${RUN_DIR}/command.txt"

START_EPOCH_SECONDS="$(date +%s)"
echo "Experiment:  ${EXPERIMENT_ID}"
echo "Results:     ${RUN_DIR}"
echo "Best model:  ${BEST_MODEL_DIR}"
echo "GPU:         ${GPU_ID}"
echo "Batch:       ${BATCH_SIZE} x ${GRAD_ACCUM} accum (effective $((BATCH_SIZE * GRAD_ACCUM)))"
echo "Encode chunk:${ENCODE_CHUNK_SIZE} | max_seq ${MAX_SEQ_LENGTH} | eval batch ${EVAL_BATCH_SIZE}"
echo "Alloc conf:  ${PYTORCH_CUDA_ALLOC_CONF}"
echo "Start:       $(date '+%Y-%m-%d %H:%M:%S')"

if command -v nvidia-smi >/dev/null 2>&1; then
  CUDA_VISIBLE_DEVICES="${GPU_ID}" nvidia-smi \
    --query-gpu=index,name,memory.used,memory.total \
    --format=csv,noheader || true
fi

set +e
CUDA_VISIBLE_DEVICES="${GPU_ID}" "${command[@]}" 2>&1 | tee "${LOG_FILE}"
exit_code="${PIPESTATUS[0]}"
set -e

ELAPSED=$(( $(date +%s) - START_EPOCH_SECONDS ))
printf 'End:         %s | elapsed %02d:%02d:%02d | exit %d\n' \
  "$(date '+%Y-%m-%d %H:%M:%S')" \
  $(( ELAPSED / 3600 )) $(( (ELAPSED % 3600) / 60 )) $(( ELAPSED % 60 )) \
  "${exit_code}" | tee -a "${LOG_FILE}"

exit "${exit_code}"
