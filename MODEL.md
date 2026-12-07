# Base model

DyGTR initializes its text encoder from `Qwen/Qwen3-Embedding-0.6B`.

Download the model from its official distribution page and place the complete
directory at:

```text
model/Qwen3-Embedding/Qwen3-Embedding-0.6B/
```

The directory must include the model weights, configuration, and tokenizer
files required by `sentence-transformers`. Model weights are deliberately
excluded from the supplementary archive because of their size and licensing.

For a model stored elsewhere, set an environment variable before launching:

```bash
BASE_MODEL=/absolute/path/to/Qwen3-Embedding-0.6B \
  bash run.sh train
```

The upstream model license and usage conditions apply.

