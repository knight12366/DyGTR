#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REALLY_ROOT="${REALLY_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
GPU_ID="${GPU_ID:-1}"
SEED="${SEED:-42}"
TIMESTAMP="$(date +%Y%m%d-%H%M%S)"
EXPERIMENT_ID="four_datasets__six_methods__3epochs__${TIMESTAMP}__seed${SEED}"
BASE_MODEL="${REALLY_ROOT}/model/Qwen3-Embedding/Qwen3-Embedding-0.6B"
RUN_ROOT="${REALLY_ROOT}/result/MRRRecall100FourDatasets/${EXPERIMENT_ID}"
MODEL_ROOT="${REALLY_ROOT}/model/MRRRecall100FourDatasets/${EXPERIMENT_ID}"

TOOLRETRIEVER_TRAIN="${REALLY_ROOT}/src/ToolRetriever/train_query_tool.py"
DYGTR_TRAIN="${REALLY_ROOT}/src/DyGTR/train_dynamic_sdd.py"
TOOL2VEC_RUNNER="${REALLY_ROOT}/src/tool2Vec/run_tool2vec.py"
COLT_TRAIN="${REALLY_ROOT}/src/colt/train.py"
TGR_RUNNER="${REALLY_ROOT}/src/tool2Vec/run_tgr.py"
SIX_EVAL="${SCRIPT_DIR}/evaluate_six_method_metrics.py"

DATASET_LABELS=("Toolbench" "ToolHop" "ToolRet" "API-Bank")
DATASET_DIRS=("Toolbench" "ToolHop" "toolret" "apibank")
DATASET_KEYS=("toolbench" "toolhop" "toolret" "apibank")
mapfile -t ALL_KS < <(seq 1 100)

required_paths=(
  "${BASE_MODEL}" "${TOOLRETRIEVER_TRAIN}" "${DYGTR_TRAIN}"
  "${TOOL2VEC_RUNNER}" "${COLT_TRAIN}" "${TGR_RUNNER}" "${SIX_EVAL}"
)
for data_dir in "${DATASET_DIRS[@]}"; do
  required_paths+=(
    "${REALLY_ROOT}/data/${data_dir}/train_question_set.json"
    "${REALLY_ROOT}/data/${data_dir}/train_tool_set.json"
    "${REALLY_ROOT}/data/${data_dir}/test_question_set.json"
    "${REALLY_ROOT}/data/${data_dir}/test_tool_set.json"
    "${REALLY_ROOT}/data/${data_dir}/graphe_data/tool_tool_graph2"
    "${REALLY_ROOT}/data/${data_dir}/graphe_data/history_graph/history_graph_edges.jsonl"
  )
done
for path in "${required_paths[@]}"; do
  [[ -e "${path}" ]] || { echo "Missing required path: ${path}" >&2; exit 1; }
done
[[ ! -e "${RUN_ROOT}" && ! -e "${MODEL_ROOT}" ]] || {
  echo "Experiment output already exists: ${EXPERIMENT_ID}" >&2
  exit 1
}
mkdir -p "${RUN_ROOT}" "${MODEL_ROOT}"

format_seconds() {
  local seconds="$1"
  printf '%02d:%02d:%02d' "$((seconds / 3600))" "$(((seconds % 3600) / 60))" "$((seconds % 60))"
}

run_stage() {
  local label="$1"
  shift
  local started now elapsed pid status
  started="$(date +%s)"
  echo "[$(date '+%F %T')] ${label} started | physical GPU ${GPU_ID}"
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

dygtr_args_for() {
  local key="$1"
  DYGTR_ARGS=()
  case "${key}" in
    toolbench)
      DYGTR_ARGS=(--beta 0.2)
      ;;
    toolhop)
      DYGTR_ARGS=(
        --beta 0.234 --lr 3.36e-5 --temperature 0.093
        --hard-neg-per-anchor 1 --refresh-start 3 --pos-topk 6
        --pos-threshold 0.801
      )
      ;;
    toolret)
      DYGTR_ARGS=(
        --beta 0.434 --lr 2.30e-5 --temperature 0.065
        --hard-neg-per-anchor 2 --refresh-start 2 --pos-topk 6
        --pos-threshold 0.67
      )
      ;;
    apibank)
      DYGTR_ARGS=(
        --beta 0.162 --lr 2.12e-5
        --temperature 0.068 --hard-neg-per-anchor 2
        --refresh-start 1 --pos-topk 8 --pos-threshold 0.626
      )
      ;;
    *) echo "Unknown dataset key: ${key}" >&2; return 1 ;;
  esac
}

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:128}"

echo "Experiment: ${EXPERIMENT_ID}"
echo "Results:    ${RUN_ROOT}"
echo "Models:     ${MODEL_ROOT}"
echo "GPU:        ${GPU_ID}"
echo "Protocol:   3 training epochs/propagation rounds; Recall@1..100 + full-rank MRR"

overall_started="$(date +%s)"
for index in "${!DATASET_LABELS[@]}"; do
  label="${DATASET_LABELS[$index]}"
  data_name="${DATASET_DIRS[$index]}"
  key="${DATASET_KEYS[$index]}"
  data_dir="${REALLY_ROOT}/data/${data_name}"
  result_dir="${RUN_ROOT}/${data_name}"
  model_dir="${MODEL_ROOT}/${data_name}"
  toolretriever_model="${model_dir}/${data_name}__ToolRetriever__best_recall5"
  dygtr_model="${model_dir}/${data_name}__DyGTR__best_recall5"
  colt_model="${model_dir}/${data_name}__COLT__best_recall5"
  mkdir -p "${result_dir}" "${model_dir}"

  echo "========== Dataset $((index + 1))/${#DATASET_LABELS[@]}: ${label} =========="

  run_stage "${label} | ToolRetriever | 3 epochs" \
    python "${TOOLRETRIEVER_TRAIN}" \
      --question-file "${data_dir}/train_question_set.json" \
      --tool-file "${data_dir}/train_tool_set.json" \
      --test-question-file "${data_dir}/test_question_set.json" \
      --test-tool-file "${data_dir}/test_tool_set.json" \
      --base-model-path "${BASE_MODEL}" --output-dir "${toolretriever_model}" \
      --device cuda:0 --epochs 3 --batch-size 4 --grad-accum 32 \
      --eval-batch-size 16 --patience 99 --seed "${SEED}" \
      --gradient-checkpointing --log-every 10 --early-stop-metric recall@5

  dygtr_args_for "${key}"
  run_stage "${label} | DyGTR | 3 epochs" \
    python "${DYGTR_TRAIN}" \
      --question-file "${data_dir}/train_question_set.json" \
      --tool-file "${data_dir}/train_tool_set.json" \
      --test-question-file "${data_dir}/test_question_set.json" \
      --test-tool-file "${data_dir}/test_tool_set.json" \
      --seed-tool-tool-dir "${data_dir}/graphe_data/tool_tool_graph2" \
      --edges-file "${data_dir}/graphe_data/history_graph/history_graph_edges.jsonl" \
      --base-model-path "${BASE_MODEL}" \
      --output-dir "${result_dir}/dygtr_training" \
      --graph-dump-dir "${result_dir}/dygtr_graphs" \
      --best-model-dir "${dygtr_model}" \
      --epochs 3 --refresh-every 1 "${DYGTR_ARGS[@]}" \
      --batch-size 4 --tool-pair-batch-size 4 --grad-accum 32 \
      --eval-batch-size 16 --encode-chunk-size 4 --patience 99 \
      --seed "${SEED}" --gradient-checkpointing --dump-graphs \
      --early-stop-metric recall@5

  run_stage "${label} | Tool2Vec | training-free evaluation" \
    python "${TOOL2VEC_RUNNER}" \
      --datasets "${key}" --data-root "${REALLY_ROOT}/data" \
      --model "qwen=${BASE_MODEL}" --output-dir "${result_dir}/tool2vec" \
      --top-k "${ALL_KS[@]}" --batch-size 16 --max-seq-length 512 \
      --gpu "${GPU_ID}"

  run_stage "${label} | COLT | 3 semantic + 3 collaborative epochs" \
    python "${COLT_TRAIN}" \
      --split-dir "${data_dir}" --base-model "${BASE_MODEL}" \
      --output-dir "${colt_model}" --backbone qwen --gpu "${GPU_ID}" --mode paper \
      --semantic-epochs 3 --semantic-lr 2e-5 --semantic-batch 4 \
      --epochs 3 --lr 1e-4 --collab-batch 512 --patience 99 \
      --encode-batch 16 --max-seq-length 512 \
      --top-k "${ALL_KS[@]}" --selection-k 5 --seed "${SEED}"

  run_stage "${label} | TGR | 3 propagation rounds" \
    python "${TGR_RUNNER}" \
      --datasets "${key}" --data-root "${REALLY_ROOT}/data" \
      --model "qwen=${BASE_MODEL}" --output-dir "${result_dir}/tgr" \
      --rounds 3 --top-k "${ALL_KS[@]}" --batch-size 16 \
      --max-seq-length 512 --gpu "${GPU_ID}"

  run_stage "${label} | unified Recall@1..100 and MRR" \
    python "${SIX_EVAL}" \
      --data-dir "${data_dir}" --output-dir "${result_dir}/six_method_metrics" \
      --device cuda:0 --encode-batch-size 16 --score-batch-size 128 \
      --model "Zero-shot=${BASE_MODEL}" \
      --model "ToolRetriever=${toolretriever_model}" \
      --metrics "Tool2Vec=${result_dir}/tool2vec/${key}/qwen/tool2vec_metrics.json" \
      --metrics "COLT=${colt_model}/training_summary.json" \
      --metrics "TGR=${result_dir}/tgr/${key}/qwen/tgr_metrics.json" \
      --model "DyGTR=${dygtr_model}"

  echo "${label} completed"
  echo "  table: ${result_dir}/six_method_metrics/six_method_metrics.csv"
  echo "  ToolRetriever best: ${toolretriever_model}"
  echo "  COLT best:          ${colt_model}"
  echo "  DyGTR best:         ${dygtr_model}"
done

echo "All four datasets completed in $(format_seconds "$(($(date +%s) - overall_started))")"
echo "Results: ${RUN_ROOT}"
echo "Best models: ${MODEL_ROOT}"
