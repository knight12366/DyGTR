#!/usr/bin/env bash
# One-click reproduction entry point.
#
#   bash run.sh check        verify the package layout, data files, and backbone
#   bash run.sh preprocess   rebuild the graph inputs from the training splits
#   bash run.sh train        train DyGTR on one dataset  (DATASETS, default ToolHop)
#   bash run.sh train-all    train DyGTR on all four datasets
#   bash run.sh compare      train + evaluate six methods (requires baseline sources)
#   bash run.sh evaluate     the evaluation entry point on its own
#   bash run.sh visualize    figures (requires the optional visualize/ directory)
#   bash run.sh all          check -> train-all -> compare
#
# Environment variables honoured by every stage:
#   GPU_ID      physical GPU to expose            (default 0)
#   SEED        random seed                       (default 42)
#   EPOCHS      training epochs                   (default 3)
#   DATASETS    space-separated dataset dirs      (Toolbench ToolHop toolret apibank)
#   BASE_MODEL  path to the Qwen3-Embedding-0.6B directory
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export REALLY_ROOT="${REALLY_ROOT:-${PROJECT_ROOT}}"
export BASE_MODEL="${BASE_MODEL:-${REALLY_ROOT}/model/Qwen3-Embedding/Qwen3-Embedding-0.6B}"
export GPU_ID="${GPU_ID:-0}"
export SEED="${SEED:-42}"
export EPOCHS="${EPOCHS:-3}"

usage() {
  awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "${BASH_SOURCE[0]}"
}

check_package() {
  local failed=0
  local required=(
    "README.md" "requirements.txt" "run.sh"
    "config/dygtr.yaml" "config/baselines.yaml" "config/preprocess.yaml"
    "src/DyGTR/train_dynamic_sdd.py" "src/train_dygtr_three_datasets.sh"
    "data_preprocess/build_history_graph.py" "data_preprocess/build_tool_tool_graph.py"
    "eval/evaluate.sh" "eval/evaluate_six_method_metrics.py"
  )
  for path in "${required[@]}"; do
    if [[ ! -e "${REALLY_ROOT}/${path}" ]]; then
      echo "Missing: ${path}" >&2
      failed=1
    fi
  done
  if [[ "${failed}" -ne 0 ]]; then
    return 1
  fi
  echo "Package structure: OK"

  local optional=(
    "src/ToolRetriever/train_query_tool.py"
    "src/tool2Vec/run_tool2vec.py"
    "src/colt/train.py"
    "src/TGR/run_toolhop_tgr.py"
    "visualize/viz_dygtr_toolhop.sh"
  )
  local missing_optional=0
  for path in "${optional[@]}"; do
    if [[ ! -e "${REALLY_ROOT}/${path}" ]]; then
      echo "Optional component not included: ${path}"
      missing_optional=1
    fi
  done
  if [[ "${missing_optional}" -ne 0 ]]; then
    echo "Optional components: incomplete (compare/visualize may be unavailable)"
  else
    echo "Optional components: OK"
  fi

  local missing_data=0
  for dataset in Toolbench ToolHop toolret apibank; do
    for name in train_question_set.json train_tool_set.json \
                test_question_set.json test_tool_set.json \
                graphe_data/tool_tool_graph2 \
                graphe_data/history_graph/history_graph_edges.jsonl; do
      if [[ ! -e "${REALLY_ROOT}/data/${dataset}/${name}" ]]; then
        echo "Missing: data/${dataset}/${name}" >&2
        missing_data=1
      fi
    done
  done
  if [[ "${missing_data}" -ne 0 ]]; then
    echo "Datasets: not included; place them under data/ as documented in README.md." >&2
    failed=1
  else
    echo "Datasets: OK (Toolbench, ToolHop, toolret, apibank)"
  fi
  if [[ -d "${BASE_MODEL}" ]]; then
    echo "Base model: OK (${BASE_MODEL})"
  else
    echo "Base model: not found (${BASE_MODEL}); see MODEL.md before training." >&2
    failed=1
  fi
  echo "Seed: ${SEED} | epochs: ${EPOCHS} | GPU: ${GPU_ID}"
  return "${failed}"
}

case "${1:-}" in
  check)
    check_package
    ;;
  preprocess)
    bash "${REALLY_ROOT}/data_preprocess/build_graphs.sh"
    ;;
  train)
    export DATASETS="${DATASETS:-ToolHop}"
    bash "${REALLY_ROOT}/src/train_dygtr_three_datasets.sh"
    ;;
  train-all)
    export DATASETS="${DATASETS:-apibank ToolHop toolret Toolbench}"
    bash "${REALLY_ROOT}/src/train_dygtr_three_datasets.sh"
    ;;
  compare)
    bash "${REALLY_ROOT}/eval/run_four_datasets_six_methods_mrr_recall100.sh"
    ;;
  evaluate)
    shift
    bash "${REALLY_ROOT}/eval/evaluate.sh" "${1:-all}"
    ;;
  visualize)
    viz_script="${REALLY_ROOT}/visualize/viz_dygtr_toolhop.sh"
    [[ -e "${viz_script}" ]] || {
      echo "Visualization sources are not included in this snapshot: ${viz_script}" >&2
      exit 1
    }
    bash "${viz_script}"
    ;;
  all)
    check_package
    export DATASETS="${DATASETS:-apibank ToolHop toolret Toolbench}"
    bash "${REALLY_ROOT}/src/train_dygtr_three_datasets.sh"
    bash "${REALLY_ROOT}/eval/run_four_datasets_six_methods_mrr_recall100.sh"
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac
