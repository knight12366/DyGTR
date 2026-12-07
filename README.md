<h1 align="center">DyGTR: Dynamic Graph-Guided Embedding Learning for Tool Retrieval in LLM Agents</h1>

<p align="center"><strong>AAAI 2027</strong></p>

<p align="center">Lin Ren<sup>1</sup>, Chenghang Zhang<sup>2</sup>, ZouZongpeng<sup>2</sup>, Yongbin Liu<sup>2</sup>, Chunping Ouyang<sup>2</sup>, Ying Yu<sup>2</sup>, Yishuai Geng<sup>2</sup>, Guohui Xiao<sup>1</sup></p>

<p align="center"><sup>1</sup> Southeast University &nbsp;&middot;&nbsp; <sup>2</sup> University of South China</p>

<p align="center">
  <img alt="AAAI 2027" src="https://img.shields.io/badge/AAAI-2027-a51c30" title="Accepted to the AAAI 2027 Main Technical Track">
  <a href="result/table1_main_recall/table1.md"><img alt="Results: Recall@3 and Recall@5" src="https://img.shields.io/badge/Results-Recall%403%20%2F%20Recall%405-286090" title="Recall results across all four benchmarks"></a>
  <a href="requirements.txt"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776ab" title="Python version for running the code"></a>
  <a href="https://huggingface.co/Qwen/Qwen3-Embedding-0.6B"><img alt="Backbone: Qwen3-Embedding-0.6B" src="https://img.shields.io/badge/Backbone-Qwen3--Embedding--0.6B-6750a4" title="Qwen embedding backbone used in the experiments"></a>
  <a href="https://huggingface.co/BAAI/bge-m3"><img alt="Backbone: BGE-M3" src="https://img.shields.io/badge/Backbone-BGE--M3-286090" title="BGE embedding backbone used in the experiments"></a>
</p>

---

## Overview

DyGTR learns tool embeddings with a dynamic tool graph. A shared encoder is trained with context-to-tool and tool-to-tool objectives, while the graph is updated from the current embeddings and filtered with multiple evidence signals. At inference time, retrieval uses embedding similarity.

The paper evaluates DyGTR on ToolBench, ToolHop, ToolRet, and API-Bank with BGE-M3 and Qwen3-Embedding, under a split where every test target tool is unseen during training.

<p align="center"><img src="assets/usage-graph.png" alt="Tool trajectories and the observed usage graph"></p>

*Figure 1. Tool-call histories connect tools used in sequence, leaving unseen tools outside the observed graph.*

### DyGTR Framework

<p align="center"><img src="assets/dygtr-overview.png" alt="DyGTR framework overview"></p>

*During training, tool embeddings update the graph, and the resulting tool pairs train the encoder for the next epoch.*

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

**Table 3.** Each cell shows Recall@3 / Recall@5 (%).

| Backbone | Method | ToolBench | ToolHop | ToolRet | API-Bank | Average |
|---|---|---:|---:|---:|---:|---:|
| — | BM25 | 22.92 / 31.35 | 28.74 / 36.57 | 19.85 / 24.51 | 70.93 / 78.70 | 35.61 / 42.78 |
| BGE-M3 | w/o training | 32.00 / 41.40 | 26.09 / 34.63 | 29.24 / 34.01 | 61.39 / 67.15 | 37.18 / 44.30 |
|  | ToolRetriever | 47.70 / 57.10 | 55.24 / 65.78 | 38.27 / 44.78 | 68.59 / 79.42 | 52.45 / 61.77 |
|  | Tool2Vec | 33.25 / 43.65 | 58.72 / 65.27 | 37.62 / 44.10 | 62.27 / 72.02 | 47.97 / 56.26 |
|  | COLT | 44.55 / 54.45 | 41.08 / 46.63 | 40.90 / 43.80 | 64.08 / 74.19 | 47.65 / 54.77 |
|  | TGR | 34.83 / 44.47 | 25.06 / 30.49 | 33.96 / 41.64 | 63.36 / 78.34 | 39.30 / 48.74 |
|  | **DyGTR (Ours)** | 53.40 / 63.90 | 55.39 / 67.57 | 40.44 / 48.37 | 74.01 / 80.69 | **55.81 / 65.13** |
|  | w/o multi-evidence | 52.10 / 62.00 | 53.96 / 66.29 | 39.81 / 47.90 | 70.94 / 81.05 | 54.20 / 64.31 |
|  | w/o dynamic graph | 49.50 / 59.70 | 53.50 / 63.48 | 38.24 / 45.25 | 70.76 / 77.26 | 53.00 / 61.42 |
| Qwen3-Embedding | w/o training | 28.60 / 38.60 | 27.37 / 38.62 | 27.43 / 32.65 | 57.00 / 69.50 | 35.10 / 44.84 |
|  | ToolRetriever | 54.20 / 63.77 | 57.49 / 67.88 | 44.51 / 51.99 | 79.60 / 83.20 | 58.95 / 66.71 |
|  | Tool2Vec | 42.56 / 52.38 | 55.80 / 65.26 | 46.02 / 52.86 | 57.22 / 73.47 | 50.40 / 60.99 |
|  | COLT | 48.42 / 58.63 | 60.25 / 63.58 | 41.78 / 45.36 | 81.91 / 83.27 | 58.09 / 62.71 |
|  | TGR | 43.07 / 52.92 | 26.04 / 32.17 | 40.94 / 49.39 | 73.10 / 88.99 | 45.79 / 55.87 |
|  | **DyGTR (Ours)** | 59.11 / 68.48 | 60.05 / 70.79 | 47.11 / 55.99 | 85.90 / 89.20 | **63.04 / 71.12** |
|  | w/o multi-evidence | 58.07 / 67.32 | 57.24 / 70.84 | 46.23 / 54.65 | 84.70 / 89.20 | 61.56 / 70.50 |
|  | w/o dynamic graph | 55.08 / 64.81 | 56.68 / 68.80 | 44.40 / 53.23 | 78.30 / 82.70 | 58.62 / 67.39 |

### Cross-Dataset Transfer

<p align="center"><img src="assets/transfer-recall.png" alt="Average recall across six source-to-target transfers"></p>

*Figure 3. With Qwen3-Embedding, DyGTR averages 41.7% Recall@3 and 51.7% Recall@5 across the six transfer directions among ToolBench, ToolHop, and ToolRet.*

### Graph Dynamics

<p align="center"><img src="assets/graph-coverage.png" alt="Number of tools covered by the dynamic graph across refresh epochs"></p>

*Figure 4. The first refresh expands tool coverage on both ToolBench and ToolRet. Later refreshes continue to add and remove tools while total coverage stays relatively stable.*

---

## Setup

### 1. Install dependencies

Run the commands from the repository root on Linux with Bash and Python 3.10+. Training uses a CUDA-capable NVIDIA GPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Prepare the dataset

Place the processed splits under `data/<dataset>/`. The dataset keys are `Toolbench`, `ToolHop`, `toolret`, and `apibank`. For example, the ToolHop directory should contain:

```text
data/ToolHop/
├── train_question_set.json
├── train_tool_set.json
├── test_question_set.json
└── test_tool_set.json
```

Build the history graph and seed tool pairs from the training split:

```bash
DATASETS=ToolHop bash run.sh preprocess
```

See the [preprocessing guide](data_preprocess/README.md) for graph formats and settings.

### 3. Prepare the backbone

Download [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) to `model/Qwen3-Embedding/Qwen3-Embedding-0.6B/`, or set `BASE_MODEL` to the local model directory. The paper also evaluates [BGE-M3](https://huggingface.co/BAAI/bge-m3).

## Training and Running Baselines

Train DyGTR on ToolHop using GPU 0:

```bash
DATASETS=ToolHop GPU_ID=0 bash run.sh train
```

The comparison launcher evaluates six methods. Its baseline runners must be available at the paths below for the full comparison.

| Method | Runner or model |
|---|---|
| Zero-shot | Frozen embedding backbone |
| ToolRetriever | `src/ToolRetriever/train_query_tool.py` |
| Tool2Vec | `src/tool2Vec/run_tool2vec.py` |
| COLT | `src/colt/train.py` |
| TGR | `src/TGR/run_toolhop_tgr.py` |
| DyGTR | `src/DyGTR/train_dynamic_sdd.py` |

With the four datasets, graphs, backbone, and baseline runners in place, run the comparison for MRR and Recall@1 through Recall@100:

```bash
bash run.sh compare
```

See the [evaluation guide](eval/README.md) for the individual evaluation commands.

## Repository Structure

```text
.
├── assets/             # Paper figures and results table
├── config/             # Training and preprocessing settings
├── data_preprocess/    # Split preparation and graph construction
├── eval/               # Retrieval metrics and comparison launchers
├── result/             # Experiment tables and examples
├── src/DyGTR/          # DyGTR training and graph updates
├── MODEL.md            # Backbone setup
├── requirements.txt    # Python dependencies
└── run.sh              # Preprocessing, training, and evaluation entry point
```

## Setup Check

After preparing all four datasets and graphs, check the file layout and backbone path:

```bash
bash run.sh check
```

## Citation

```bibtex
@inproceedings{ren2027dygtr,
  title     = {{DyGTR}: Dynamic Graph-Guided Embedding Learning for Tool Retrieval in {LLM} Agents},
  author    = {Ren, Lin and Zhang, Chenghang and {ZouZongpeng} and Liu, Yongbin and Ouyang, Chunping and Yu, Ying and Geng, Yishuai and Xiao, Guohui},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
