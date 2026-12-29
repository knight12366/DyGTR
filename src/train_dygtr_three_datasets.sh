#!/usr/bin/env bash
# DyGTR on the three non-Toolbench datasets, in this order:
#     API-Bank  ->  ToolHop  ->  ToolRet
# Each dataset uses ITS OWN tuned hyper-parameters (rule/script_rule.text item 4).
#
# Best model naming follows rule/script_rule.text item 2:
#     model/DyGTR/<Dataset>/<Dataset>_DyGTR_rcall3_<recall@3>_recall5_<recall@5>
# The trainer keeps the best-recall@5 checkpoint; this script renames that dir to
# the required pattern once the recall values are known, and records which run of
# a dataset is the best so far in model/DyGTR/<Dataset>/BEST.txt.
#
# Progress: every stage prints a heartbeat with elapsed time + GPU state each 60s.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REALLY_ROOT="${REALLY_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
GPU_ID="${GPU_ID:-1}"
SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-3}"
DATASETS="${DATASETS:-apibank ToolHop toolret}"
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-1}"   # 1 = a failed dataset does not stop the rest

# shared/memory knobs (the tuned values below are per-dataset)
BATCH_SIZE="${BATCH_SIZE:-32}"
TOOL_PAIR_BATCH_SIZE="${TOOL_PAIR_BATCH_SIZE:-32}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
ENCODE_CHUNK_SIZE="${ENCODE_CHUNK_SIZE:-32}"
MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-512}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-32}"
LOG_EVERY="${LOG_EVERY:-20}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

TRAIN_SCRIPT="${REALLY_ROOT}/src/DyGTR/train_dynamic_sdd.py"
BASE_MODEL="${BASE_MODEL:-${REALLY_ROOT}/model/Qwen3-Embedding/Qwen3-Embedding-0.6B}"
BATCH_TIMESTAMP="$(date +%Y%m%d-%H%M%S)"
BATCH_LOG_DIR="${REALLY_ROOT}/result/DyGTR_multi/${BATCH_TIMESTAMP}"
SUMMARY_FILE="${BATCH_LOG_DIR}/summary.tsv"

# --------------------------------------------------------------------------- #
# Per-dataset tuned hyper-parameters (rule/script_rule.text item 4)
#   fields: label|data_dir|beta|lr|temperature|hard_neg|refresh_start|pos_topk|pos_threshold
# --------------------------------------------------------------------------- #
dataset_config() {
  case "$1" in
    apibank)
      echo "APIBank|apibank|0.162|2.12e-5|0.068|2|1|8|0.626" ;;
    ToolHop)
      echo "ToolHop|ToolHop|0.234|3.36e-5|0.093|1|3|6|0.801" ;;
    toolret)
      echo "ToolRet|toolret|0.434|2.30e-5|0.065|2|2|6|0.67" ;;
    Toolbench)
      echo "Toolbench|Toolbench|0.2|2e-5|0.05|4|2|10|0.5" ;;
    *)
      echo "" ;;
  esac
}

format_seconds() {
  local seconds="$1"
  printf '%02d:%02d:%02d' "$((seconds / 3600))" "$(((seconds % 3600) / 60))" "$((seconds % 60))"
}

# Run a command with a 60s heartbeat (elapsed + GPU memory/util), like the
# classic-three rerun script.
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

# Read best recall@3 / recall@5 out of a finished run (best epoch = max recall@5).
read_best_recalls() {
  python - "$1" <<'PYEOF'
import json, sys
from pathlib import Path
history = Path(sys.argv[1]) / "artifacts" / "training_history.json"
rows = json.loads(history.read_text(encoding="utf-8")) if history.exists() else []
rows = [r for r in rows if r.get("recall@5") is not None]
if not rows:
    print("NA NA NA")
else:
    best = max(rows, key=lambda r: r["recall@5"])
    print(f"{best.get('recall@3', 0.0):.4f} {best['recall@5']:.4f} {best['epoch']}")
PYEOF
}

mkdir -p "${BATCH_LOG_DIR}"
printf 'dataset\tstatus\trecall@3\trecall@5\tbest_epoch\telapsed\tmodel_dir\n' > "${SUMMARY_FILE}"

for required_path in "${TRAIN_SCRIPT}" "${BASE_MODEL}"; do
  [[ -e "${required_path}" ]] || { echo "Missing required path: ${required_path}" >&2; exit 1; }
done

echo "==============================================================="
echo "DyGTR multi-dataset run"
echo "  order:      ${DATASETS}"
echo "  GPU:        ${GPU_ID} (physical)"
echo "  epochs:     ${EPOCHS} | seed ${SEED}"
echo "  batch:      ${BATCH_SIZE} x ${GRAD_ACCUM} accum | encode chunk ${ENCODE_CHUNK_SIZE}"
echo "  batch log:  ${BATCH_LOG_DIR}"
echo "  start:      $(date '+%F %T')"
echo "==============================================================="
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader -i "${GPU_ID}" || true

BATCH_STARTED="$(date +%s)"
overall_status=0

for dataset in ${DATASETS}; do
  config="$(dataset_config "${dataset}")"
  if [[ -z "${config}" ]]; then
    echo "Unknown dataset '${dataset}' (expected one of: apibank ToolHop toolret Toolbench)" >&2
    overall_status=1
    continue
  fi
  IFS='|' read -r LABEL DATA_NAME BETA LR TEMPERATURE HARD_NEG REFRESH_START POS_TOPK POS_THRESHOLD <<<"${config}"

  DATA_DIR="${REALLY_ROOT}/data/${DATA_NAME}"
  EXPERIMENT_ID="${LABEL}__dygtr__tuned__${BATCH_TIMESTAMP}__seed${SEED}"
  RUN_DIR="${REALLY_ROOT}/result/${LABEL}/DyGTR/${EXPERIMENT_ID}"
  STAGING_MODEL_DIR="${REALLY_ROOT}/model/DyGTR/${LABEL}/_staging__${EXPERIMENT_ID}"
  LOG_FILE="${RUN_DIR}/training.log"

  echo
  echo "---------------------------------------------------------------"
  echo "[$(date '+%F %T')] ${LABEL}: beta=${BETA} lr=${LR} temp=${TEMPERATURE} "\
"hard_neg=${HARD_NEG} refresh_start=${REFRESH_START} pos_topk=${POS_TOPK} pos_threshold=${POS_THRESHOLD}"
  echo "  data:   ${DATA_DIR}"
  echo "  result: ${RUN_DIR}"
  echo "---------------------------------------------------------------"

  missing=0
  for required_path in \
    "${DATA_DIR}/train_question_set.json" "${DATA_DIR}/train_tool_set.json" \
    "${DATA_DIR}/test_question_set.json" "${DATA_DIR}/test_tool_set.json" \
    "${DATA_DIR}/graphe_data/tool_tool_graph2" \
    "${DATA_DIR}/graphe_data/history_graph/history_graph_edges.jsonl"; do
    if [[ ! -e "${required_path}" ]]; then
      echo "  [skip] missing ${required_path}" >&2
      missing=1
    fi
  done
  if [[ "${missing}" -eq 1 ]]; then
    printf '%s\tmissing_data\t-\t-\t-\t-\t-\n' "${LABEL}" >> "${SUMMARY_FILE}"
    overall_status=1
    continue
  fi
  if [[ -e "${RUN_DIR}" ]]; then
    echo "  [skip] result dir already exists: ${RUN_DIR}" >&2
    printf '%s\toutput_exists\t-\t-\t-\t-\t-\n' "${LABEL}" >> "${SUMMARY_FILE}"
    overall_status=1
    continue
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
    --output-dir "${RUN_DIR}/artifacts"
    --graph-dump-dir "${RUN_DIR}/graphs"
    --best-model-dir "${STAGING_MODEL_DIR}"
    --beta "${BETA}"
    --lr "${LR}"
    --temperature "${TEMPERATURE}"
    --hard-neg-per-anchor "${HARD_NEG}"
    --refresh-every 1
    --refresh-start "${REFRESH_START}"
    --pos-topk "${POS_TOPK}"
    --pos-threshold "${POS_THRESHOLD}"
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

  {
    printf '%q ' PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF}" \
      CUDA_VISIBLE_DEVICES="${GPU_ID}" "${command[@]}"
    printf '\n'
  } > "${RUN_DIR}/command.txt"

  dataset_started="$(date +%s)"
  set +e
  run_stage "${LABEL} DyGTR (${EPOCHS} epochs)" "${command[@]}" 2>&1 | tee "${LOG_FILE}"
  status="${PIPESTATUS[0]}"
  set -e
  dataset_elapsed="$(($(date +%s) - dataset_started))"

  if [[ "${status}" -ne 0 ]]; then
    echo "[$(date '+%F %T')] ${LABEL} FAILED (status ${status}); see ${LOG_FILE}" >&2
    printf '%s\tfailed(%s)\t-\t-\t-\t%s\t-\n' \
      "${LABEL}" "${status}" "$(format_seconds "${dataset_elapsed}")" >> "${SUMMARY_FILE}"
    overall_status="${status}"
    [[ "${CONTINUE_ON_ERROR}" -eq 1 ]] || exit "${status}"
    continue
  fi

  # ---- rename the best checkpoint to the required naming convention ----
  read -r R3 R5 BEST_EPOCH <<<"$(read_best_recalls "${RUN_DIR}")"
  FINAL_MODEL_DIR="${REALLY_ROOT}/model/DyGTR/${LABEL}/${LABEL}_DyGTR_rcall3_${R3}_recall5_${R5}"
  if [[ "${R5}" == "NA" ]]; then
    echo "[warn] no recall in history; best model stays at ${STAGING_MODEL_DIR}" >&2
    FINAL_MODEL_DIR="${STAGING_MODEL_DIR}"
  else
    if [[ -e "${FINAL_MODEL_DIR}" ]]; then
      FINAL_MODEL_DIR="${FINAL_MODEL_DIR}__${BATCH_TIMESTAMP}"
    fi
    mkdir -p "$(dirname "${FINAL_MODEL_DIR}")"
    mv "${STAGING_MODEL_DIR}" "${FINAL_MODEL_DIR}"
    {
      echo "experiment_id=${EXPERIMENT_ID}"
      echo "dataset=${LABEL}"
      echo "best_epoch=${BEST_EPOCH}"
      echo "recall@3=${R3}"
      echo "recall@5=${R5}"
      echo "result_dir=${RUN_DIR}"
      echo "beta=${BETA} lr=${LR} temperature=${TEMPERATURE} hard_neg=${HARD_NEG}"
      echo "refresh_start=${REFRESH_START} pos_topk=${POS_TOPK} pos_threshold=${POS_THRESHOLD}"
      echo "epochs=${EPOCHS} seed=${SEED} batch=${BATCH_SIZE}x${GRAD_ACCUM}"
    } > "${FINAL_MODEL_DIR}/best_params.txt"

    # keep a pointer to the highest-recall@5 model of this dataset so far
    python - "${REALLY_ROOT}/model/DyGTR/${LABEL}" <<'PYEOF'
import re, sys
from pathlib import Path
root = Path(sys.argv[1])
pattern = re.compile(r"_rcall3_([0-9.]+)_recall5_([0-9.]+)")
best = None
for d in sorted(root.iterdir()):
    if not d.is_dir():
        continue
    m = pattern.search(d.name)
    if not m:
        continue
    r5 = float(m.group(2))
    if best is None or r5 > best[0]:
        best = (r5, float(m.group(1)), d.name)
if best:
    (root / "BEST.txt").write_text(
        f"best_model={best[2]}\nrecall@5={best[0]:.4f}\nrecall@3={best[1]:.4f}\n",
        encoding="utf-8")
    print(f"  BEST so far for this dataset: {best[2]} (recall@5={best[0]:.4f})")
PYEOF
  fi

  echo "[$(date '+%F %T')] ${LABEL} done | recall@3=${R3} recall@5=${R5} (epoch ${BEST_EPOCH}) "\
"| elapsed $(format_seconds "${dataset_elapsed}")"
  echo "  model: ${FINAL_MODEL_DIR}"
  printf '%s\tok\t%s\t%s\t%s\t%s\t%s\n' \
    "${LABEL}" "${R3}" "${R5}" "${BEST_EPOCH}" \
    "$(format_seconds "${dataset_elapsed}")" "${FINAL_MODEL_DIR}" >> "${SUMMARY_FILE}"
done

BATCH_ELAPSED="$(($(date +%s) - BATCH_STARTED))"
echo
echo "==============================================================="
echo "All datasets finished | total $(format_seconds "${BATCH_ELAPSED}") | $(date '+%F %T')"
echo "==============================================================="
column -t -s $'\t' "${SUMMARY_FILE}" 2>/dev/null || cat "${SUMMARY_FILE}"
echo
echo "Summary: ${SUMMARY_FILE}"
exit "${overall_status}"
