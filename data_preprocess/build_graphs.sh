#!/usr/bin/env bash
# Rebuild the graph inputs DyGTR trains on, from the training split only.
#
#   history graph      data/<dataset>/graphe_data/history_graph/
#   seed tool-tool     data/<dataset>/graphe_data/tool_tool_graph2/
#
# The datasets record trajectories differently, so the transition mode and the
# positive lexical floor are per-dataset; the values below are the ones recorded
# in the shipped graph summaries.
#
#   DATASETS  which datasets to rebuild (default: all four)
#   OUT_ROOT  where to write (default: data/, i.e. in place)
#   SEED      negative-sampling seed (default 42)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DATASETS="${DATASETS:-Toolbench ToolHop toolret apibank}"
DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/data}"
OUT_ROOT="${OUT_ROOT:-${DATA_ROOT}}"
SEED="${SEED:-42}"

settings_for() {
  case "$1" in
    Toolbench) TRANSITION_MODE="last_to_gt"; MIN_POS_LEXICAL="0.1" ;;
    ToolHop)   TRANSITION_MODE="last_to_gt"; MIN_POS_LEXICAL="0.1" ;;
    apibank)   TRANSITION_MODE="last_to_gt"; MIN_POS_LEXICAL="0.0" ;;
    toolret)   TRANSITION_MODE="cooc";       MIN_POS_LEXICAL="0.0" ;;
    *) echo "Unknown dataset: $1" >&2; return 1 ;;
  esac
}

for dataset in ${DATASETS}; do
  settings_for "${dataset}"
  data_dir="${DATA_ROOT}/${dataset}"
  out_dir="${OUT_ROOT}/${dataset}/graphe_data"
  for name in train_question_set.json train_tool_set.json; do
    [[ -f "${data_dir}/${name}" ]] || { echo "Missing ${data_dir}/${name}" >&2; exit 1; }
  done

  echo "========== ${dataset} | transition ${TRANSITION_MODE} | pos lexical floor ${MIN_POS_LEXICAL}"

  python "${SCRIPT_DIR}/build_history_graph.py" \
    --question-file "${data_dir}/train_question_set.json" \
    --tool-file "${data_dir}/train_tool_set.json" \
    --out-dir "${out_dir}/history_graph" \
    --transition-mode "${TRANSITION_MODE}"

  python "${SCRIPT_DIR}/build_tool_tool_graph.py" \
    --edges-file "${out_dir}/history_graph/history_graph_edges.jsonl" \
    --tool-file "${data_dir}/train_tool_set.json" \
    --out-dir "${out_dir}/tool_tool_graph2" \
    --min-positive-lexical-overlap "${MIN_POS_LEXICAL}" \
    --seed "${SEED}"
done

echo "Graph inputs written under ${OUT_ROOT}"
