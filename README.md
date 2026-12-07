# DyGTR: Dynamic Graph-Guided Embedding Learning for Tool Retrieval in LLM Agents

This repository contains the DyGTR implementation,
data-preprocessing pipeline, evaluation utilities, configurations, and reported
result artifacts.

## Package layout

```text
README.md            this file: environment, seeds, hyperparameters, reproduction
run.sh               one-click reproduction entry point
config/              all hyperparameters, as yaml
data/                dataset splits and graph inputs (user-provided; not included)
data_preprocess/     trajectory and graph construction, and the OOD split builder
src/                 DyGTR training code (src/DyGTR/)
eval/                Recall@K and MRR evaluation, plus the comparison launchers
visualize/           optional figure/report scripts
model/               local backbone/checkpoints (user-provided or generated)
result/              included tables/figures; new runtime outputs are ignored
```

## The method

DyGTR (Dynamic Graph-guided Tool Retrieval) trains one shared encoder for
retrieval contexts and tool cards. A context contains the user request and the
ordered history of previously called tools; for datasets without call order,
the context is the request alone. The graph supplies training pairs only.
Inference encodes tool cards and ranks them by cosine similarity to the context,
without graph traversal or graph convolution.

### 1. Usage graph

The usage graph is constructed from training tasks only. For ordered trajectories,
each step contributes `last(history_track) -> gt_tool`; an empty history uses a
virtual `__START__` node. Dropping the direction gives undirected usage edges.
For ToolRet, tools associated with the same context are connected pairwise instead.
These edges represent observed workflow relations and remain fixed.

The preprocessing entry points are `data_preprocess/build_history_graph.py` and
`data_preprocess/build_tool_tool_graph.py`, with settings in
`config/preprocess.yaml`.

### 2. Similarity graph and dynamic graph

In the paper, all training tools are re-encoded at the start of each epoch.
Each tool selects its top-k cosine neighbors; these pairs are made undirected
and deduplicated. The dynamic graph merges usage and similarity edges:

```text
E = E_usage union E_similarity
```

The paper uses top-10 outgoing candidates per tool. Incoming selections can give
a tool more than ten candidate edges. At most five dynamically mined positive
edges are retained per tool; seed positive edges are preserved outside this cap.
The implementation is in `src/DyGTR/dynamic_graph_sdd.py`.

### 3. Multi-evidence filter

Candidate pairs are evaluated using five training-side signals:

| Signal | Evidence |
|---|---|
| `sim` | Sigmoid-transformed embedding cosine similarity |
| `cooc` | Consecutive calls in training trajectories |
| `lex` | Jaccard overlap between tool texts |
| `cat` | Shared name prefix or namespace parent |
| `near` | Adjacency or a shared neighbor in the graph |

The paper defines the soft scores as:

```text
S_pos = sim * (1 - (1 - cooc) * (1 - lex) * (1 - cat))
S_neg = (1 - sim) * (1 - cooc) * (1 - cat) * (1 - near)
```

Similarity therefore requires additional evidence to admit a dynamically mined
positive. Thresholded positive pairs and negative pools supply the tool-to-tool
objective. `src/DyGTR/sdd_scorer.py` evaluates the rules by exact weighted model
counting. No test trajectories or test labels contribute positive or negative
tool-tool edges.

### 4. Joint training

Both objectives update the shared encoder:

```text
L_total = alpha * L_context_to_tool + beta * L_tool_to_tool
```

The context-to-tool contrastive objective aligns each context with its gold tool,
using the other gold tools in the batch as negatives. The tool-to-tool InfoNCE
objective contrasts positive tool pairs against sampled negatives. The paper
sets `alpha = 1.0`, with `beta` controlling the auxiliary graph signal.
The learned mapping also embeds unseen tool cards into the same space.

### 5. Evaluation protocol

The paper evaluates ToolBench, ToolHop, ToolRet, and API-Bank with BGE-M3 and
Qwen3-Embedding backbones. Complete tasks or dialogues are grouped into TF-IDF
semantic clusters, and whole clusters are assigned to train or test. Test
instances whose target tools occur as training labels or in training histories
are removed. Every retained test target is therefore unseen in training-side
supervision. Evaluation ranks the full candidate tool pool and reports Recall@3
and Recall@5. The repository also provides MRR evaluation utilities.

### 6. Paper settings and executable configuration

The paper reports a single V100, context-tool and tool-pair batch sizes of 16,
up to three epochs, FP16 mixed precision, gradient checkpointing, and per-epoch
graph rebuilding. The repository exposes these controls as command-line options.
Its current presets include batch sizes of 32, dataset-specific top-k values,
and delayed refresh starts; these presets should not be read as the paper's
reported settings. Use batch sizes of 16, `--pos-topk 10`, `--refresh-start 1`,
`--refresh-every 1`, and `--gradient-checkpointing` when configuring these aspects
to match the paper. FP16 is enabled on CUDA unless `--no-fp16` is passed.
The trainer also supports extra query-side hard negatives and selects checkpoints
by test Recall@5; these are implementation behaviors, not protocol details
specified in the paper.

## Environment

Linux, Bash, Python 3.10 or newer, and one NVIDIA GPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Provide the four dataset directories under `data/`, each containing the train/test
question and tool JSON files described in `data_preprocess/README.md`.

Download `Qwen/Qwen3-Embedding-0.6B` and place it at
`model/Qwen3-Embedding/Qwen3-Embedding-0.6B`, or point `BASE_MODEL` at it; see
[MODEL.md](MODEL.md). The scripts never download models or datasets implicitly.

The launchers assume a CUDA GPU with roughly 32 GB of memory. On smaller devices
reduce `ENCODE_CHUNK_SIZE` first, then reduce `BATCH_SIZE` and raise `GRAD_ACCUM`
by the same factor to keep the effective batch size unchanged. Runtime depends
strongly on dataset size: at three epochs, API-Bank takes minutes, ToolHop about
half an hour, ToolRet a few hours.

## Random seeds

Every launcher and every script defaults to **seed 42**, overridden as `SEED=<n>`
for shell entry points and `--seed <n>` for Python entry points. The trainers
apply it to Python `random`, NumPy, and PyTorch (CPU and CUDA), and it is recorded
in each run's experiment id and `best_params.txt`. The same seed controls negative
sampling in `data_preprocess/build_tool_tool_graph.py` and the cluster split in
`data_preprocess/build_ood_splits.py`.

Two things stay outside seed control. cuDNN is not forced into deterministic
mode, and `--skip-oom-steps` (on by default) drops a micro-batch that runs out of
memory, so a differently-sized GPU can produce slightly different metrics. Pass
`--no-skip-oom-steps` for a strict rerun.

## Hyperparameters

`config/` is the source of record:

| File | Contents |
|---|---|
| `config/dygtr.yaml` | DyGTR per dataset, in a `dynamic` and an `sdd` variant |
| `config/baselines.yaml` | the five baselines of the comparison table |
| `config/preprocess.yaml` | graph construction and OOD split settings |

[config/README.md](config/README.md) maps every configuration key to its trainer
flag. The dataset-sensitive DyGTR values are `beta`, `learning_rate`,
`temperature`, `refresh_start`, `positive_top_k`, `positive_threshold`, and
`hard_negatives_per_anchor`; shared values are stored under
`training_defaults`. The launchers use the `dynamic` variant. These executable
presets are configurable; see the paper settings above for the reported setup.

## Reproduction

Run everything from the repository root.

```bash
bash run.sh check        # verify layout, data, and backbone, without a GPU
bash run.sh preprocess   # rebuild the graph inputs from the training splits
bash run.sh train        # DyGTR on one dataset (DATASETS, default ToolHop)
bash run.sh train-all    # DyGTR on all four datasets
bash run.sh evaluate     # evaluate available checkpoints or metric files
bash run.sh compare      # run comparison methods
bash run.sh visualize    # requires the optional visualize/ sources
bash run.sh all          # run the full pipeline
```

`GPU_ID`, `SEED`, `EPOCHS`, `DATASETS`, and `BASE_MODEL` are honoured by every
stage:

```bash
DATASETS="ToolHop" GPU_ID=0 EPOCHS=3 SEED=42 bash run.sh train
```

Supported dataset keys are `Toolbench`, `ToolHop`, `toolret`, and `apibank`.
Results are written under `result/`, checkpoints under `model/`.
The [result index](result/README.md) describes the included tables and figures
and provides real test samples from all four datasets with their ground-truth
tools and an explicit prediction-availability status.

`bash run.sh preprocess` builds graph inputs after the raw training splits have
been placed under `data/`. [data_preprocess/README.md](data_preprocess/README.md)
documents the generated layout and the known reproducibility limits.
