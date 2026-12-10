<h1 align="center">DyGTR: Dynamic Graph-Guided Embedding Learning for Tool Retrieval in LLM Agents</h1>

<p align="center"><strong>AAAI 2027</strong></p>

<p align="center">Lin Ren<sup>1</sup>, Chenghang Zhang<sup>2</sup>, ZouZongpeng<sup>2</sup>, Yongbin Liu<sup>2</sup>, Chunping Ouyang<sup>2</sup>, Ying Yu<sup>2</sup>, Yishuai Geng<sup>2</sup>, Guohui Xiao<sup>1</sup></p>

<p align="center"><sup>1</sup> Southeast University &nbsp;&middot;&nbsp; <sup>2</sup> University of South China</p>

<p align="center">
  <img alt="AAAI 2027" src="https://img.shields.io/badge/AAAI-2027-a51c30" title="Accepted to the AAAI 2027 Main Technical Track">
  <a href="result/main_experimental_results/README.md"><img alt="Results: Recall@3 and Recall@5" src="https://img.shields.io/badge/Results-Recall%403%20%2F%20Recall%405-286090" title="Recall results across all four benchmarks"></a>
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

<p align="center"><img width="100%" src="assets/main-results.png" alt="Recall at 3 and 5 across four benchmarks for both backbones"></p>

*Table 3. Across four benchmarks, DyGTR improves average Recall@5 over ToolRetriever from 61.8% to 65.2% with BGE-M3 and from 66.7% to 71.1% with Qwen3-Embedding.* [View the results as a text table](result/main_experimental_results/README.md).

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
