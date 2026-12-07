# DyGTR: Dynamic Graph-Guided Embedding Learning for Tool Retrieval in LLM Agents

**AAAI 2027 · Main Technical Track**

Lin Ren, Chenghang Zhang, ZouZongpeng, Yongbin Liu, Chunping Ouyang, Ying Yu, Yishuai Geng, Guohui Xiao

---

## Overview

DyGTR learns tool embeddings with a dynamic tool graph. A shared encoder is trained with context-to-tool and tool-to-tool objectives, while the graph is updated from the current embeddings and filtered with multiple evidence signals. At inference time, retrieval uses embedding similarity.

The paper evaluates DyGTR on ToolBench, ToolHop, ToolRet, and API-Bank with BGE-M3 and Qwen3-Embedding, under a split where every test target tool is unseen during training.

![DyGTR framework overview](assets/dygtr-overview.png)

*Overview of DyGTR (Figure 2 in the paper).*

---

## Benchmark Statistics

The train/test split keeps semantic task clusters together. Each retained test target tool is unseen in the training labels and call histories. Table 2 of the paper reports the following retrieval instance counts.

| Benchmark | Train instances | Test instances |
|---|---:|---:|
| ToolBench | 9,499 | 9,474 |
| ToolHop | 1,954 | 1,955 |
| ToolRet | 4,625 | 4,426 |
| API-Bank | 471 | 554 |

---

## Main Experimental Results

Average Recall (%) over the four benchmarks, as reported in the paper.

| Backbone | Method | Recall@3 | Recall@5 |
|---|---|---:|---:|
| BGE-M3 | ToolRetriever | 52.45 | 61.77 |
| BGE-M3 | **DyGTR** | **55.81** | **65.13** |
| Qwen3-Embedding | ToolRetriever | 58.95 | 66.71 |
| Qwen3-Embedding | **DyGTR** | **63.04** | **71.12** |

Full comparison tables are available in [result/table1_main_recall](result/table1_main_recall).
