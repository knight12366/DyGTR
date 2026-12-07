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

## Main Results

Average Recall (%) over the four benchmarks, as reported in the paper.

| Backbone | Method | Recall@3 | Recall@5 |
|---|---|---:|---:|
| BGE-M3 | ToolRetriever | 52.45 | 61.77 |
| BGE-M3 | **DyGTR** | **55.81** | **65.13** |
| Qwen3-Embedding | ToolRetriever | 58.95 | 66.71 |
| Qwen3-Embedding | **DyGTR** | **63.04** | **71.12** |

Full comparison tables are available in [result/table1_main_recall](result/table1_main_recall).

---

## Quick Start

Use Python 3.10+, a CUDA-capable NVIDIA GPU, and a Linux/Bash environment.

```bash
pip install -r requirements.txt
```

Place the processed datasets under `data/` and prepare the backbone model following [MODEL.md](MODEL.md). See [data_preprocess/README.md](data_preprocess/README.md) for input formats.

Run from the repository root:

```bash
bash run.sh check
bash run.sh preprocess
DATASETS="ToolHop" GPU_ID=0 bash run.sh train
bash run.sh evaluate
```

Supported dataset keys: `Toolbench`, `ToolHop`, `toolret`, and `apibank`. Configurable parameters are documented in [config/README.md](config/README.md).

---

## Repository Structure

```text
config/             Training and preprocessing configurations
data_preprocess/    Data preparation and graph construction
src/DyGTR/          DyGTR training implementation
eval/               Retrieval evaluation
result/             Result tables and examples
```
