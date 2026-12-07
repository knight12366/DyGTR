# Table 1 — main comparison (Recall@3 / Recall@5, %)

Strict out-of-distribution splits; every test target tool is unseen at training time.
Candidate pool is the deduplicated union of the train and test tool sets. Seed 42,
three epochs (or three propagation rounds for the training-free methods).

`w/o training` is the frozen backbone (zero-shot). `w/o multi-evidence` and
`w/o dynamic graph` are the two DyGTR ablations. BM25 is lexical and therefore
shared by both backbone blocks.

| Backbone | Framework | ToolBench R@3 | ToolBench R@5 | ToolHop R@3 | ToolHop R@5 | ToolRet R@3 | ToolRet R@5 | API-Bank R@3 | API-Bank R@5 | Avg R@3 | Avg R@5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| – | BM25 | 22.92 | 31.35 | 28.74 | 36.57 | 19.85 | 24.51 | 70.93 | 78.70 | 35.61 | 42.78 |
| BGE-M3 0.6B | w/o training | 32.00 | 41.40 | 26.09 | 34.63 | 29.24 | 34.01 | 61.39 | 67.15 | 37.18 | 44.30 |
| BGE-M3 0.6B | ToolRetriever | 47.70 | 57.10 | 55.24 | 65.78 | 38.27 | 44.78 | 68.59 | 79.42 | 52.45 | 61.77 |
| BGE-M3 0.6B | Tool2Vec | 33.25 | 43.65 | **58.72** | 65.27 | 37.62 | 44.10 | 62.27 | 72.02 | 47.97 | 56.26 |
| BGE-M3 0.6B | COLT | 44.55 | 54.45 | 41.08 | 46.63 | **40.90** | 43.80 | 64.08 | 74.19 | 47.65 | 54.77 |
| BGE-M3 0.6B | TGR | 34.83 | 44.47 | 25.06 | 30.49 | 33.96 | 41.64 | 63.36 | 78.34 | 39.30 | 48.74 |
| BGE-M3 0.6B | **DyGTR (Ours)** | **53.40** | **63.90** | 55.39 | **67.57** | 40.44 | **48.37** | **74.01** | 80.69 | **55.81** | **65.13** |
| BGE-M3 0.6B | w/o multi-evidence | 52.10 | 62.00 | 53.96 | 66.29 | 39.81 | 47.90 | 70.94 | **81.05** | 54.20 | 64.31 |
| BGE-M3 0.6B | w/o dynamic graph | 49.50 | 59.70 | 53.50 | 63.48 | 38.24 | 45.25 | 70.76 | 77.26 | 53.00 | 61.42 |
| Qwen3-Emb 0.6B | w/o training | 28.60 | 38.60 | 27.37 | 38.62 | 27.43 | 32.65 | 57.00 | 69.50 | 35.10 | 44.84 |
| Qwen3-Emb 0.6B | ToolRetriever | 54.20 | 63.77 | 57.49 | 67.88 | 44.51 | 51.99 | 79.60 | 83.20 | 58.95 | 66.71 |
| Qwen3-Emb 0.6B | Tool2Vec | 42.56 | 52.38 | 55.80 | 65.26 | 46.02 | 52.86 | 57.22 | 73.47 | 50.40 | 60.99 |
| Qwen3-Emb 0.6B | COLT | 48.42 | 58.63 | **60.25** | 63.58 | 41.78 | 45.36 | 81.91 | 83.27 | 58.09 | 62.71 |
| Qwen3-Emb 0.6B | TGR | 43.07 | 52.92 | 26.04 | 32.17 | 40.94 | 49.39 | 73.10 | 88.99 | 45.79 | 55.87 |
| Qwen3-Emb 0.6B | **DyGTR (Ours)** | **59.11** | **68.48** | 60.05 | 70.79 | **47.11** | **55.99** | **85.90** | **89.20** | **63.04** | **71.12** |
| Qwen3-Emb 0.6B | w/o multi-evidence | 58.07 | 67.32 | 57.24 | **70.84** | 46.23 | 54.65 | 84.70 | **89.20** | 61.56 | 70.50 |
| Qwen3-Emb 0.6B | w/o dynamic graph | 55.08 | 64.81 | 56.68 | 68.80 | 44.40 | 53.23 | 78.30 | 82.70 | 58.62 | 67.39 |

Bold marks the best value in each column within a backbone block. `Avg` is the
unweighted mean over the four datasets; each row's averages were re-derived from
its four dataset columns and agree to 0.01.

The same numbers in machine-readable form: [`table1.csv`](table1.csv).
