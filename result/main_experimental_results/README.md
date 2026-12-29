# Main Experimental Results

![Table 3. Main experimental results](../../assets/main-results.png)

Strict out-of-distribution splits; every test target tool is unseen at training time.
Candidate pool is the deduplicated union of the train and test tool sets. Seed 42,
three epochs (or three propagation rounds for the training-free methods).

`w/o training` is the frozen backbone (zero-shot). `w/o multi-evidence` and
`w/o dynamic graph` are the two DyGTR ablations. BM25 is lexical and therefore
shared by both backbone blocks.

| Backbone | Framework | ToolBench R@3 | ToolBench R@5 | ToolHop R@3 | ToolHop R@5 | ToolRet R@3 | ToolRet R@5 | API-Bank R@3 | API-Bank R@5 | Avg R@3 | Avg R@5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| - | BM25 | 22.9 | 31.3 | 28.7 | 36.6 | 19.9 | 24.5 | 70.9 | 78.7 | 35.6 | 42.8 |
| BGE-M3-0.6B | w/o training | 32.0 | 41.4 | 26.1 | 34.6 | 29.2 | 34.0 | 61.4 | 67.1 | 37.2 | 44.3 |
| BGE-M3-0.6B | ToolRetriever | 47.7 | 57.1 | 55.2 | 65.8 | 38.3 | 44.8 | 68.6 | 79.4 | 52.5 | 61.8 |
| BGE-M3-0.6B | Tool2Vec | 33.2 | 43.6 | 58.7 | 65.3 | 37.6 | 44.1 | 62.3 | 72.0 | 48.0 | 56.3 |
| BGE-M3-0.6B | COLT | 44.6 | 54.5 | 41.1 | 46.6 | 40.9 | 43.8 | 64.1 | 74.2 | 47.7 | 54.8 |
| BGE-M3-0.6B | TGR | 34.8 | 44.5 | 25.1 | 30.5 | 34.0 | 41.6 | 63.4 | 78.3 | 39.3 | 48.7 |
| BGE-M3-0.6B | DyGTR (Ours) | 53.4 | 63.9 | 55.4 | 67.6 | 40.4 | 48.4 | 74.0 | 80.7 | 55.8 | 65.2 |
| BGE-M3-0.6B | w/o multi-evidence | 52.1 | 62.0 | 54.0 | 66.3 | 39.8 | 47.9 | 70.9 | 81.0 | 54.2 | 64.3 |
| BGE-M3-0.6B | w/o dynamic graph | 49.5 | 59.7 | 53.5 | 63.5 | 38.2 | 45.3 | 70.8 | 77.3 | 53.0 | 61.5 |
| Qwen3-Embedding-0.6B | w/o training | 28.6 | 38.6 | 27.4 | 38.6 | 27.4 | 32.6 | 57.0 | 69.5 | 35.1 | 44.8 |
| Qwen3-Embedding-0.6B | ToolRetriever | 54.2 | 63.8 | 57.5 | 67.9 | 44.5 | 52.0 | 79.6 | 83.2 | 59.0 | 66.7 |
| Qwen3-Embedding-0.6B | Tool2Vec | 42.6 | 52.4 | 55.8 | 65.3 | 46.0 | 52.9 | 57.2 | 73.5 | 50.4 | 61.0 |
| Qwen3-Embedding-0.6B | COLT | 48.4 | 58.6 | 60.3 | 63.6 | 41.8 | 45.4 | 81.9 | 83.2 | 58.1 | 62.7 |
| Qwen3-Embedding-0.6B | TGR | 43.1 | 52.9 | 26.0 | 32.2 | 40.9 | 49.4 | 73.1 | 89.0 | 45.8 | 55.9 |
| Qwen3-Embedding-0.6B | DyGTR (Ours) | 59.1 | 68.5 | 60.1 | 70.8 | 47.1 | 56.0 | 85.9 | 89.2 | 63.1 | 71.1 |
| Qwen3-Embedding-0.6B | w/o multi-evidence | 58.1 | 67.3 | 57.2 | 70.8 | 46.2 | 54.7 | 84.7 | 89.2 | 61.6 | 70.5 |
| Qwen3-Embedding-0.6B | w/o dynamic graph | 55.1 | 64.8 | 56.7 | 68.8 | 44.4 | 45.2 | 78.3 | 82.7 | 58.6 | 67.4 |

[Download CSV](main_results.csv).
