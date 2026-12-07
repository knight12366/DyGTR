# Evaluation

All metrics come from one protocol: a shared candidate pool per dataset (training
tools plus test tools, deduplicated by `tool_id`), full-ranking MRR (never
truncated to top-K), and Recall@K over the same pool for every method.

| Entry point | Produces |
|---|---|
| `evaluate.sh {all\|toolhop-recall\|apibank-mrr}` | dispatches the launchers below |
| `run_four_datasets_six_methods_mrr_recall100.sh` | four datasets x six methods, MRR and Recall@1..100 |
| `run_toolhop_recall_curve.sh` | the ToolHop Recall@K curve |
| `run_apibank_mrr_compare.sh` | the API-Bank MRR comparison |

| Script | Role |
|---|---|
| `evaluate_six_method_metrics.py` | builds the unified MRR / Recall@1..100 table |
| `recall_curve.py` | scores shared Top-K values and plots the Recall@K curve |
| `mrr_compare.py` | full-rank MRR bar chart across the six methods |
| `evaluate_toolhop_mrr.py` | MRR for one or more ToolHop checkpoints |
| `show_all_dygtr_runs.py` | lists every DyGTR run under `result/` with its metrics |

Two input kinds are accepted and are held to the same protocol:
`--model NAME=/path/to/sentence_transformer` for methods scored directly, and
`--metrics NAME=/path/to/metrics.json` for methods that report through their own
runner. Each method's reported pool size is compared against the shared pool and
any mismatch is written into the output, because a smaller pool inflates MRR.

Outputs are written under `result/`, as CSV, JSON, and figures.
