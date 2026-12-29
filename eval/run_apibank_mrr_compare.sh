#!/usr/bin/env bash
# API-Bank six-method MRR comparison pipeline (physical GPU 1 by default).
#
# Methods: Zero-shot, ToolRetriever, Tool2Vec, COLT, TGR, DyGTR.
# All six are scored on ONE protocol: the same 554 test queries against the same
# train+test deduped tool pool (68 tools), with MRR taken from the full rank in
# that pool. The headline output is a bar chart, plus an ASCII chart in the log.
#
# API-Bank is ~4x smaller than ToolHop in queries and ~11x smaller in tools, so the
# ToolHop recipe does not transfer directly. What changed and why:
#   * GRAD_ACCUM 32 -> 4. 471 train queries / batch 4 = 117 micro-steps, so accum 32
#     would leave 3 optimizer steps per epoch and an effective batch of 128 (a quarter
#     of the training set). accum 4 gives an effective batch of 16 and ~29 steps/epoch.
#   * EPOCHS 3 -> 8. On ToolHop the 3-epoch recall@5 trajectory swung 4 points and
#     best-model selection landed on epoch 1; more epochs make selection less noisy.
#   * TOP_K caps at 20. Recall@50/@100 over a 68-tool pool is not informative.
#   * COLT_MODE defaults to `paper`, not `ood`. In colt/data.py `mode` only decides
#     cand_tool_ids: `ood` scores over test tools only (39), which is a 1.7x smaller
#     pool than the other five methods use and inflates COLT's MRR. `paper` uses the
#     full 68 and leaves the graph untouched, so all six bars share one pool.
#   * COLLAB_BATCH 512 -> 128, otherwise one collaborative batch covers every query.
#
# DyGTR uses the tuned API-Bank parameters. Note the flag is --pos-threshold (the WMC
# positive-edge cutoff); there is no --pos-sim-threshold, the sim-shaped flags are
# --sim-mid / --sim-scale.
#
# Env overrides: GPU_ID SEED EPOCHS BATCH_SIZE GRAD_ACCUM TOOL_PAIR_BATCH_SIZE
#   ENCODE_CHUNK_SIZE EVAL_BATCH_SIZE MAX_SEQ_LENGTH LOG_EVERY TOP_K COLT_MODE
#   COLLAB_BATCH SEMANTIC_EPOCHS COLT_EPOCHS TGR_ROUNDS
#   DYGTR_BETA DYGTR_LR DYGTR_TEMPERATURE DYGTR_HARD_NEG DYGTR_REFRESH_START
#   DYGTR_POS_TOPK DYGTR_POS_THRESHOLD
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REALLY_ROOT="${REALLY_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
GPU_ID="${GPU_ID:-1}"
SEED="${SEED:-42}"
TIMESTAMP="$(date +%Y%m%d-%H%M%S)"
EXPERIMENT_ID="apibank__mrr_compare__${TIMESTAMP}__seed${SEED}"

DATA_DIR="${REALLY_ROOT}/data/apibank"
BASE_MODEL="${REALLY_ROOT}/model/Qwen3-Embedding/Qwen3-Embedding-0.6B"
RUN_DIR="${REALLY_ROOT}/result/MRRCompare/apibank/${EXPERIMENT_ID}"
MODEL_ROOT="${REALLY_ROOT}/model/MRRCompare/apibank/${EXPERIMENT_ID}"
TOOLRETRIEVER_MODEL="${MODEL_ROOT}/ToolRetriever"
DYGTR_MODEL="${MODEL_ROOT}/DyGTR"
CHART_DIR="${RUN_DIR}/chart"
LOG_FILE="${RUN_DIR}/run.log"

TOOLRETRIEVER_TRAIN="${REALLY_ROOT}/src/ToolRetriever/train_query_tool.py"
DYGTR_TRAIN="${REALLY_ROOT}/src/DyGTR/train_dynamic_sdd.py"
MRR_SCRIPT="${SCRIPT_DIR}/mrr_compare.py"
TOOL2VEC_RUNNER="${REALLY_ROOT}/src/tool2Vec/run_tool2vec.py"
TGR_RUNNER="${REALLY_ROOT}/src/TGR/run_toolhop_tgr.py"
COLT_RUNNER="${REALLY_ROOT}/src/colt/train.py"
TOOL2VEC_OUTPUT="${RUN_DIR}/tool2vec"
TGR_OUTPUT="${RUN_DIR}/tgr"
COLT_OUTPUT="${RUN_DIR}/colt"

# ---- shared training / eval configuration (scaled for API-Bank) ----
EPOCHS="${EPOCHS:-8}"
BATCH_SIZE="${BATCH_SIZE:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
TOOL_PAIR_BATCH_SIZE="${TOOL_PAIR_BATCH_SIZE:-4}"
ENCODE_CHUNK_SIZE="${ENCODE_CHUNK_SIZE:-4}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-16}"
MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-512}"
LOG_EVERY="${LOG_EVERY:-10}"
TOP_K="${TOP_K:-1 3 5 10 20}"
TGR_ROUNDS="${TGR_ROUNDS:-3}"
COLT_MODE="${COLT_MODE:-paper}"
COLT_EPOCHS="${COLT_EPOCHS:-${EPOCHS}}"
SEMANTIC_EPOCHS="${SEMANTIC_EPOCHS:-3}"
COLLAB_BATCH="${COLLAB_BATCH:-128}"

# ---- DyGTR tuned API-Bank parameters ----
DYGTR_BETA="${DYGTR_BETA:-0.162}"
DYGTR_LR="${DYGTR_LR:-2.12e-5}"
DYGTR_TEMPERATURE="${DYGTR_TEMPERATURE:-0.068}"
DYGTR_HARD_NEG="${DYGTR_HARD_NEG:-2}"
DYGTR_REFRESH_START="${DYGTR_REFRESH_START:-1}"
DYGTR_REFRESH_EVERY="${DYGTR_REFRESH_EVERY:-1}"
DYGTR_POS_TOPK="${DYGTR_POS_TOPK:-8}"
DYGTR_POS_THRESHOLD="${DYGTR_POS_THRESHOLD:-0.626}"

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
  "${MRR_SCRIPT}"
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
exec > >(tee -a "${LOG_FILE}") 2>&1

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

read -r -a TOP_K_ARRAY <<< "${TOP_K}"

PIPELINE_START="$(date +%s)"
echo "=============================================================="
echo "Experiment : ${EXPERIMENT_ID}"
echo "Data       : ${DATA_DIR}"
echo "Base model : ${BASE_MODEL}"
echo "Results    : ${RUN_DIR}"
echo "Models     : ${MODEL_ROOT}"
echo "Physical GPU: ${GPU_ID} (each stage sees it as cuda:0) | seed ${SEED}"
echo "Shared      : epochs=${EPOCHS} batch=${BATCH_SIZE} grad_accum=${GRAD_ACCUM} "\
"(effective $((BATCH_SIZE * GRAD_ACCUM))) top_k=${TOP_K}"
echo "DyGTR       : beta=${DYGTR_BETA} lr=${DYGTR_LR} temperature=${DYGTR_TEMPERATURE}"
echo "              hard_neg_per_anchor=${DYGTR_HARD_NEG} refresh_start=${DYGTR_REFRESH_START}"
echo "              pos_topk=${DYGTR_POS_TOPK} pos_threshold=${DYGTR_POS_THRESHOLD}"
echo "COLT        : mode=${COLT_MODE} semantic_epochs=${SEMANTIC_EPOCHS} "\
"collab_epochs=${COLT_EPOCHS} collab_batch=${COLLAB_BATCH}"
echo "Started     : $(date '+%F %T')"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu \
  --format=csv,noheader,nounits -i "${GPU_ID}" || true
echo "=============================================================="

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

run_stage "ToolRetriever full fine-tuning (${EPOCHS} epochs)" \
  python "${TOOLRETRIEVER_TRAIN}" \
    --question-file "${DATA_DIR}/train_question_set.json" \
    --tool-file "${DATA_DIR}/train_tool_set.json" \
    --test-question-file "${DATA_DIR}/test_question_set.json" \
    --test-tool-file "${DATA_DIR}/test_tool_set.json" \
    --base-model-path "${BASE_MODEL}" \
    --output-dir "${TOOLRETRIEVER_MODEL}" \
    --device cuda:0 --epochs "${EPOCHS}" \
    --batch-size "${BATCH_SIZE}" --grad-accum "${GRAD_ACCUM}" \
    --max-seq-length "${MAX_SEQ_LENGTH}" \
    --eval-batch-size "${EVAL_BATCH_SIZE}" --patience 99 --seed "${SEED}" \
    --gradient-checkpointing --log-every "${LOG_EVERY}"

run_stage "DyGTR training (${EPOCHS} epochs)" \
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
    --epochs "${EPOCHS}" \
    --beta "${DYGTR_BETA}" --lr "${DYGTR_LR}" --temperature "${DYGTR_TEMPERATURE}" \
    --hard-neg-per-anchor "${DYGTR_HARD_NEG}" \
    --refresh-start "${DYGTR_REFRESH_START}" --refresh-every "${DYGTR_REFRESH_EVERY}" \
    --pos-topk "${DYGTR_POS_TOPK}" --pos-threshold "${DYGTR_POS_THRESHOLD}" \
    --batch-size "${BATCH_SIZE}" --tool-pair-batch-size "${TOOL_PAIR_BATCH_SIZE}" \
    --grad-accum "${GRAD_ACCUM}" --max-seq-length "${MAX_SEQ_LENGTH}" \
    --eval-batch-size "${EVAL_BATCH_SIZE}" --encode-chunk-size "${ENCODE_CHUNK_SIZE}" \
    --log-every "${LOG_EVERY}" \
    --patience 99 --seed "${SEED}" --gradient-checkpointing --dump-graphs

# Tool2Vec resolves the split through its own dataset registry; `apibank` maps to
# data/apibank and takes the shared name+description+parameters tool text.
run_stage "Tool2Vec training-free retrieval" \
  python "${TOOL2VEC_RUNNER}" \
    --datasets apibank --data-root "${REALLY_ROOT}/data" \
    --model "qwen=${BASE_MODEL}" --output-dir "${TOOL2VEC_OUTPUT}" \
    --top-k "${TOP_K_ARRAY[@]}" --batch-size "${EVAL_BATCH_SIZE}" \
    --max-seq-length "${MAX_SEQ_LENGTH}" --gpu "${GPU_ID}"

run_stage "TGR graph propagation (${TGR_ROUNDS} rounds)" \
  python "${TGR_RUNNER}" \
    --split-dir "${DATA_DIR}" --model "qwen=${BASE_MODEL}" \
    --output-dir "${TGR_OUTPUT}" --rounds "${TGR_ROUNDS}" \
    --top-k "${TOP_K_ARRAY[@]}" --batch-size "${EVAL_BATCH_SIZE}" \
    --max-seq-length "${MAX_SEQ_LENGTH}" --device cuda:0

run_stage "COLT semantic + collaborative training (${SEMANTIC_EPOCHS} + ${COLT_EPOCHS} epochs)" \
  python "${COLT_RUNNER}" \
    --split-dir "${DATA_DIR}" --base-model "${BASE_MODEL}" \
    --output-dir "${COLT_OUTPUT}" --backbone qwen --gpu "${GPU_ID}" --mode "${COLT_MODE}" \
    --semantic-epochs "${SEMANTIC_EPOCHS}" --semantic-lr 2e-5 --semantic-batch "${BATCH_SIZE}" \
    --epochs "${COLT_EPOCHS}" --lr 1e-4 --collab-batch "${COLLAB_BATCH}" --patience 99 \
    --encode-batch "${EVAL_BATCH_SIZE}" --max-seq-length "${MAX_SEQ_LENGTH}" \
    --top-k "${TOP_K_ARRAY[@]}" --seed "${SEED}"

model_args=(
  --model "Zero-shot=${BASE_MODEL}"
  --model "ToolRetriever=${TOOLRETRIEVER_MODEL}"
  --model "DyGTR=${DYGTR_MODEL}"
)
metric_args=(
  --metrics "Tool2Vec=${TOOL2VEC_OUTPUT}/apibank/qwen/tool2vec_metrics.json"
  --metrics "COLT=${COLT_OUTPUT}/training_summary.json"
  --metrics "TGR=${TGR_OUTPUT}/qwen/tgr_metrics.json"
)

run_stage "Unified MRR evaluation and bar chart" \
  python "${MRR_SCRIPT}" \
    --data-dir "${DATA_DIR}" --output-dir "${CHART_DIR}" \
    --title "API-Bank MRR Comparison" \
    --device cuda:0 --encode-batch-size "${EVAL_BATCH_SIZE}" \
    --max-seq-length "${MAX_SEQ_LENGTH}" \
    --top-k "${TOP_K_ARRAY[@]}" "${model_args[@]}" "${metric_args[@]}"

{
  echo "experiment_id=${EXPERIMENT_ID}"
  echo "gpu=${GPU_ID}"
  echo "seed=${SEED}"
  echo "epochs=${EPOCHS}"
  echo "batch_size=${BATCH_SIZE}"
  echo "grad_accum=${GRAD_ACCUM}"
  echo "effective_batch=$((BATCH_SIZE * GRAD_ACCUM))"
  echo "top_k=${TOP_K}"
  echo "colt_mode=${COLT_MODE}"
  echo "collab_batch=${COLLAB_BATCH}"
  echo "dygtr_beta=${DYGTR_BETA}"
  echo "dygtr_lr=${DYGTR_LR}"
  echo "dygtr_temperature=${DYGTR_TEMPERATURE}"
  echo "dygtr_hard_neg_per_anchor=${DYGTR_HARD_NEG}"
  echo "dygtr_refresh_start=${DYGTR_REFRESH_START}"
  echo "dygtr_pos_topk=${DYGTR_POS_TOPK}"
  echo "dygtr_pos_threshold=${DYGTR_POS_THRESHOLD}"
  echo "pytorch_cuda_alloc_conf=${PYTORCH_CUDA_ALLOC_CONF}"
} > "${RUN_DIR}/command.txt"

echo "=============================================================="
echo "MRR chart      : ${CHART_DIR}"
echo "Experiment log : ${LOG_FILE}"
echo "Models         : ${MODEL_ROOT}"
echo "Finished       : $(date '+%F %T') | total $(format_seconds "$(($(date +%s) - PIPELINE_START))")"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu \
  --format=csv,noheader,nounits -i "${GPU_ID}" || true
echo "=============================================================="
