# DyGTR

Implementation of **DyGTR: Dynamic Graph-Guided Embedding Learning for Tool Retrieval in LLM Agents**.

DyGTR trains a shared text encoder with context-to-tool and tool-to-tool objectives, guided by a dynamic tool graph.

## Setup

Use Python 3.10+ and a CUDA-capable NVIDIA GPU. Run the shell scripts in a Linux/Bash environment.

```bash
pip install -r requirements.txt
```

Place the processed datasets under `data/` and prepare the backbone model as described in [MODEL.md](MODEL.md).

## Usage

Run from the repository root:

```bash
bash run.sh check
bash run.sh preprocess
DATASETS="ToolHop" GPU_ID=0 bash run.sh train
bash run.sh evaluate
```

Supported dataset keys: `Toolbench`, `ToolHop`, `toolret`, and `apibank`.

## Files

- `src/DyGTR/`: model training and dynamic graph construction.
- `data_preprocess/`: data and graph preprocessing.
- `config/`: configurable training and preprocessing parameters.
- `eval/`: retrieval evaluation.
- `result/`: result tables and examples.

See the subdirectory READMEs for input formats and configuration details.
