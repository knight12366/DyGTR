<h1 align="center">DyGTR: Dynamic Graph-Guided Embedding Learning for Tool Retrieval in LLM Agents</h1>

<p align="center"><strong>AAAI 2027</strong></p>

<p align="center">Lin Ren<sup>1</sup>, Chenghang Zhang<sup>2</sup>, ZouZongpeng<sup>2</sup>, Yongbin Liu<sup>2</sup>, Chunping Ouyang<sup>2</sup>, Ying Yu<sup>2</sup>, Yishuai Geng<sup>2</sup>, Guohui Xiao<sup>1</sup></p>

<p align="center"><sup>1</sup> Southeast University &nbsp;&middot;&nbsp; <sup>2</sup> University of South China</p>

<p align="center">
  <img alt="AAAI 2027" src="https://img.shields.io/badge/AAAI-2027-a51c30">
  <a href="result/table1_main_recall/table1.md"><img alt="Results: Recall@3 and Recall@5" src="https://img.shields.io/badge/Results-Recall%403%20%2F%20Recall%405-286090"></a>
  <a href="requirements.txt"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776ab"></a>
  <a href="https://huggingface.co/Qwen/Qwen3-Embedding-0.6B"><img alt="Backbone: Qwen3-Embedding-0.6B" src="https://img.shields.io/badge/Backbone-Qwen3--Embedding--0.6B-6750a4"></a>
  <a href="https://huggingface.co/BAAI/bge-m3"><img alt="Backbone: BGE-M3" src="https://img.shields.io/badge/Backbone-BGE--M3-286090"></a>
</p>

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
