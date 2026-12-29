# Experiment configurations

`config/` is the source of record for every hyperparameter in the package.

| File | Contents |
|---|---|
| `dygtr.yaml` | DyGTR on the Qwen3-Embedding-0.6B backbone, per dataset |
| `baselines.yaml` | the five baselines of the six-method comparison |
| `preprocess.yaml` | graph construction and the ToolBench OOD split |

## DyGTR

Parameters are grouped by dataset and method variant.

- `dynamic` is the dynamic-graph configuration used by the launchers.
- `sdd` is the separately tuned multi-evidence SDD configuration.
- `positive_threshold` is the canonical name for notes previously written as
  `pos-sim-thr`, `pos-sim`, or `pos-thr`; the trainer flag is `--pos-threshold`.

The common trainer is `src/DyGTR/train_dynamic_sdd.py`. Underscored keys map to
its command line by replacing underscores with hyphens, except for these:

| Configuration key | Trainer flag |
|---|---|
| `learning_rate` | `--lr` |
| `hard_negatives_per_anchor` | `--hard-neg-per-anchor` |
| `positive_top_k` | `--pos-topk` |
| `positive_threshold` | `--pos-threshold` |
| `negative_threshold` | `--neg-threshold` |
| `positive_per_tool_cap` | `--pos-per-tool-cap` |
| `negative_per_anchor` | `--neg-per-anchor` |
| `similarity_midpoint` | `--sim-mid` |
| `similarity_scale` | `--sim-scale` |

Values that came out of a hyperparameter search are reported to three decimals,
and the launchers pass exactly these rounded values. The original search returned
them at full float precision; rounding shifts them by at most 5e-4, which is well
inside run-to-run variance but means a rerun is not bit-identical to the numbers
reported in the paper.

The ToolBench `dynamic` block records the effective values of its launcher,
including trainer defaults the launcher does not spell out. A separately
validated ToolBench `sdd` configuration was not supplied and is recorded as
`null` rather than inferred from another dataset.

## Baselines

`baselines.yaml` lists the effective values used by
`eval/run_four_datasets_six_methods_mrr_recall100.sh`. They are identical across
the four datasets — only DyGTR is tuned per dataset — and share the backbone, the
candidate pool, three epochs or propagation rounds, and seed 42.

## Preprocessing

`preprocess.yaml` records how `data_preprocess/` turns a training split into the
two graph inputs, including the per-dataset transition mode and positive lexical
floor. `data_preprocess/build_graphs.sh` applies exactly these values.
