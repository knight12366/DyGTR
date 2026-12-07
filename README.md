# DyGTR: dynamic-graph tool retrieval

Anonymous supplementary material. This snapshot contains the DyGTR implementation,
data-preprocessing pipeline, evaluation utilities, configurations, and reported
result artifacts. Datasets, model weights, baseline implementations, and the
scripts that generated the figures are not included.

## Package layout

```text
README.md            this file: environment, seeds, hyperparameters, reproduction
run.sh               one-click reproduction entry point
config/              all hyperparameters, as yaml
data/                dataset splits and graph inputs (user-provided; not included)
data_preprocess/     trajectory and graph construction, and the OOD split builder
src/                 DyGTR (src/DyGTR/) and all baseline training code
eval/                Recall@K and MRR evaluation, plus the comparison launchers
visualize/           optional figure/report scripts (not included in this snapshot)
model/               local backbone/checkpoints (user-provided or generated)
result/              included tables/figures; new runtime outputs are ignored
```

## The method

DyGTR retrieves tools for a query with a single text encoder, but trains that
encoder against a **tool-tool graph that is rebuilt from the encoder itself once
per epoch**. The graph carries workflow evidence — which tools are actually used
together — so the retriever is shaped by tool relations, not by query-tool
similarity alone.

### 1. Graph inputs, built from the training split only

Two graphs are derived from `train_question_set.json`; no test trajectory is ever
read (code in `data_preprocess/`, settings in `config/preprocess.yaml`).

* **History graph** (`build_history_graph.py`) — the trajectory graph. For
  stepwise datasets every retrieval step contributes one directed edge
  `last(history_track) -> gt_tool`, with a virtual `__START__` node carrying the
  first-step prior. ToolRet has no step order, so the gold tools of one query are
  joined pairwise instead. An edge means "used together in one workflow", never
  "similar text".
* **Seed tool-tool graph** (`build_tool_tool_graph.py`) — the *route A purified*
  seed positives: pairs adjacent in the history graph, held to a lexical floor.
  Negatives are sampled from tools unreachable in the graph, rejecting partners
  whose lexical overlap is too high to be a safe negative.

### 2. Two training objectives

Per step the loss is `alpha * L_query2tool + beta * L_tool2tool`
(`src/DyGTR/train_dynamic_sdd.py`):

* `L_query2tool` — InfoNCE between a query and its gold tool, with in-batch
  negatives plus `--hard-neg-per-anchor` mined hard negatives.
* `L_tool2tool` — InfoNCE over the current graph's tool pairs, pulling co-used
  tools together and pushing graph-disconnected tools apart.

`beta` is the one dataset-sensitive weight: it decides how much workflow
structure is allowed to reshape the space. The two terms are back-propagated
separately — mathematically equivalent to one summed backward pass, at about half
the peak memory; `--fused-backward` restores the single-pass behaviour.

### 3. Per-epoch graph refresh

From epoch `--refresh-start` onward, every `--refresh-every` epochs the graph is
rebuilt with the *current* encoder (`src/DyGTR/dynamic_graph_sdd.py`):

1. Candidate positives are each tool's `--pos-topk` nearest neighbours under the
   current embeddings, plus the seed pairs.
2. Every candidate is scored by weighted model counting over five boolean cues
   (`src/DyGTR/sdd_scorer.py`) — `sim` from the current cosine, `cooc` 1-hop
   co-occurrence, `lex` name-plus-description Jaccard, `cat` shared parent tool,
   `near` graph proximity — under the rule base

   ```text
   positive(a,b) <=>  sim AND (cooc OR lex OR cat)
   negative(a,b) <=> ~sim AND ~cooc AND ~cat AND ~near
   ```

   so a pair needs similarity *and* independent support to become a positive, and
   must be unrelated on every axis to become a negative. Cosine alone decides
   nothing.
3. Pairs scoring above `--pos-threshold` become positives, capped at
   `--pos-per-tool-cap` per tool; pairs above the negative score's
   `--neg-threshold` become that anchor's hard negatives, capped at
   `--neg-per-anchor`.

Each epoch's positives, negatives, refresh statistics, and the added / removed /
retained edge counts and Jaccard similarity against the previous epoch are dumped
under the run's graph directory. The included graph-evolution outputs can be found
under `result/figure/`; their original visualization script is not in this snapshot.

### 4. Evaluation protocol

One shared candidate pool per dataset — training tools plus test tools,
deduplicated by `tool_id` — is used for every method. MRR uses the **full** rank
of the gold tool in that pool, never a rank truncated to top-K, so a query whose
gold tool ranks deep still contributes `1/rank`. Checkpoint selection is by
Recall@5 on the test split; each run records its command, log, per-epoch history,
and the selected epoch.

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
`hard_negatives_per_anchor`; everything else is shared under
`training_defaults`. The launchers use the `dynamic` variant.

## Reproduction

Run everything from the repository root.

```bash
bash run.sh check        # verify layout, data, and backbone, without a GPU
bash run.sh preprocess   # rebuild the graph inputs from the training splits
bash run.sh train        # DyGTR on one dataset (DATASETS, default ToolHop)
bash run.sh train-all    # DyGTR on all four datasets
bash run.sh evaluate     # evaluate available checkpoints or metric files
bash run.sh compare      # requires baseline source directories not included here
bash run.sh visualize    # requires the optional visualize/ sources
bash run.sh all          # also requires the omitted baseline sources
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

Baseline settings are recorded in `config/baselines.yaml`, but their implementations
are not part of this snapshot. Consequently, the six-method launchers validate and
then stop with a missing-path error unless those sources are restored under `src/`.

## Submission packaging

Do not include `.venv*`, downloaded model weights, generated results, caches, or
logs in the supplementary archive; the root `.gitignore` lists these paths.
Before uploading, search the archive for author names, affiliations, emails,
usernames, and machine-specific absolute paths.
