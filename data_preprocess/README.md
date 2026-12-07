# Data preprocessing

Everything here reads a training split and writes graph inputs. No script reads a
test split. Settings are recorded in `config/preprocess.yaml`.

| Script | Purpose |
|---|---|
| `build_history_graph.py` | trajectory graph from `train_question_set.json` |
| `build_tool_tool_graph.py` | seed tool-tool graph from the history graph |
| `build_graphs.sh` | both of the above, per dataset, with the right settings |
| `build_ood_splits.py` | the strict ToolBench OOD split |
| `build_toolbench_ood.sh` | launcher for the split builder |
| `build_tool_tool_dataset.py` | similarity-thresholded tool-tool pairs (ToolACE-style; not used by the DyGTR launchers) |

## Rebuilding the graphs

```bash
bash run.sh preprocess                      # all four datasets, in place
DATASETS="ToolHop" OUT_ROOT=/tmp/graphs bash data_preprocess/build_graphs.sh
```

Output layout per dataset:

```text
data/<dataset>/graphe_data/
  history_graph/     history_graph_edges.jsonl (read by the trainer), nodes,
                     successors, predecessors, per-step evidence, summary
  tool_tool_graph2/  tool_tool_positive_pairs.jsonl (read by the trainer),
                     negative pairs, both in one file, summary
```

The trainer reads only `src_tool` / `dst_tool` from the edge file and
`tool_id_a` / `tool_id_b` from the positive-pair file; the remaining fields exist
so the graphs can be audited.

## What a rebuild reproduces

The graph inputs used for the reported experiments are not included in this
snapshot. When they are available, this rebuild procedure can be compared with
the reference files. The original package audit recorded the following:

* **History graph — identical on all four datasets.** Edge sets, edge counts,
  transition probabilities, node statistics, and the per-step allowed-tool sets
  all match exactly (ToolHop 1034 edges, Toolbench 6803, ToolRet 5314,
  API-Bank 59).
* **Seed tool-tool graph — same graph, and pair selection identical on API-Bank
  only.** Node count, undirected edge count, and component count match exactly on
  every dataset (ToolHop 425 / 860 / 3, API-Bank 27 / 31 / 1). API-Bank's pair
  files reproduce exactly (31 positives, 108 negatives). On the other datasets the
  pair *selection* differs by a small margin — ToolHop yields 536 positives against
  the reference 543, sharing 517 of them, and negative sampling draws a different
  sample of the same disconnected pairs — because the original run's exact
  tokenizer variant and RNG stream were not recorded, and only the procedure and
  its settings were. For results that must match the reported numbers exactly,
  train on the original reference pair files rather than rebuilt ones.
