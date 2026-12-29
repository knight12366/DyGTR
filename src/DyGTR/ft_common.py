#!/usr/bin/env python3
"""Shared helpers for tool->tool-only full fine-tuning of Qwen3-Embedding.

Text/prefix construction is kept byte-for-byte compatible with the existing
embedding pipeline and the sibling qwen_Full_fine_tunning package so retrieval
metrics stay comparable:
  - tool text  -> build_tool_text()
  - query text -> "Query: <q>" with the Qwen query instruction prepended
                  (used only at eval time; training here has no query loss).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

QUERY_PROMPT = (
    "Instruct: Given a web search query, retrieve relevant passages that "
    "answer the query\nQuery:"
)


# --------------------------------------------------------------------------- #
# IO helpers
# --------------------------------------------------------------------------- #
def load_json(path: Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_json(path: Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            f.write("\n")


# --------------------------------------------------------------------------- #
# Tool / query text construction (mirrors main/qwen/embed_tools.py)
# --------------------------------------------------------------------------- #
def parse_documentation(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def format_parameters(documentation: Any) -> list[str]:
    doc = parse_documentation(documentation)
    if not isinstance(doc, dict):
        return []

    params = doc.get("parameters")
    if not isinstance(params, dict):
        return []

    properties = params.get("properties")
    if not isinstance(properties, dict):
        return []

    required = params.get("required") or []
    if not isinstance(required, list):
        required = []
    required = {str(name) for name in required}

    lines: list[str] = []
    for name, schema in properties.items():
        if not isinstance(schema, dict):
            lines.append(f"- {name}")
            continue

        pieces = [f"- {name}"]
        if schema.get("type"):
            pieces.append(f"type: {schema['type']}")
        if name in required:
            pieces.append("required")
        if schema.get("description"):
            pieces.append(f"description: {schema['description']}")
        if schema.get("enum"):
            pieces.append("enum: " + ", ".join(str(v) for v in schema["enum"]))
        if "default" in schema:
            pieces.append(f"default: {schema['default']}")
        lines.append("; ".join(pieces))

    return lines


def build_tool_text(tool: dict[str, Any]) -> str:
    """Build the exact text embedded for a tool."""
    name = str(tool.get("tool_name") or "").strip()
    description = str(tool.get("tool_description") or "").strip()
    documentation = parse_documentation(tool.get("documentation"))

    parts: list[str] = []
    if name:
        parts.append(f"Tool name: {name}")
    if description:
        parts.append(f"Description: {description}")

    if isinstance(documentation, dict):
        doc_description = str(documentation.get("description") or "").strip()
        if doc_description and doc_description != description:
            parts.append(f"Documentation description: {doc_description}")
    elif isinstance(documentation, str) and documentation.strip():
        parts.append(f"Documentation: {documentation.strip()}")

    parameter_lines = format_parameters(tool.get("documentation"))
    if parameter_lines:
        parts.append("Parameters:\n" + "\n".join(parameter_lines))
    elif tool.get("parameter_names"):
        names = [str(n) for n in tool["parameter_names"]]
        if names:
            parts.append("Parameters: " + ", ".join(names))

    return "\n".join(parts).strip()


def build_query_text(question: dict[str, Any]) -> str:
    """Query body (without the instruction prefix), matching eval convention."""
    return f"Query: {str(question.get('query') or '').strip()}"


def apply_query_prompt(text: str) -> str:
    """Prepend the Qwen query instruction, reproducing prompt_name='query'."""
    return f"{QUERY_PROMPT}{text}"


# --------------------------------------------------------------------------- #
# Encoding
# --------------------------------------------------------------------------- #
def encode_with_grad(
    model: Any,
    texts: list[str],
    *,
    is_query: bool,
    device: torch.device,
    max_seq_length: int | None = None,
) -> torch.Tensor:
    """Encode texts through the SentenceTransformer keeping gradients.

    Returns L2-normalized sentence embeddings (B, d).
    """
    if is_query:
        texts = [apply_query_prompt(t) for t in texts]
    if max_seq_length is not None:
        model.max_seq_length = max_seq_length

    features = model.tokenize(texts)
    features = {
        k: (v.to(device) if isinstance(v, torch.Tensor) else v)
        for k, v in features.items()
    }
    out = model(features)
    return out["sentence_embedding"]


def encode_with_grad_chunked(
    model: Any,
    texts: list[str],
    *,
    is_query: bool,
    device: torch.device,
    max_seq_length: int | None = None,
    chunk_size: int | None = None,
) -> torch.Tensor:
    """Same result as encode_with_grad(), but forwards the batch in small chunks.

    The autograd graph is kept for every chunk and the chunk embeddings are
    concatenated in the original order, so the loss/gradients are unchanged.
    What drops is peak memory: (1) the transient attention buffers (and the
    activations recomputed by gradient checkpointing on the backward pass) are
    sized by the chunk, not by the whole batch, and (2) padding is to the longest
    text inside a chunk instead of the longest text in the batch.
    """
    if not chunk_size or chunk_size <= 0 or len(texts) <= chunk_size:
        return encode_with_grad(model, texts, is_query=is_query, device=device,
                                max_seq_length=max_seq_length)
    parts = [
        encode_with_grad(model, texts[start : start + chunk_size], is_query=is_query,
                         device=device, max_seq_length=max_seq_length)
        for start in range(0, len(texts), chunk_size)
    ]
    return torch.cat(parts, dim=0)


@torch.no_grad()
def encode_no_grad(
    model: Any,
    texts: list[str],
    *,
    is_query: bool,
    device: torch.device,
    batch_size: int = 64,
    max_seq_length: int | None = None,
    use_fp16: bool = True,
) -> torch.Tensor:
    """Batched no-grad encoding for evaluation. Returns (N, d) on `device`."""
    model.eval()
    if max_seq_length is not None:
        model.max_seq_length = max_seq_length

    chunks: list[torch.Tensor] = []
    autocast = torch.cuda.amp.autocast(enabled=use_fp16 and device.type == "cuda",
                                       dtype=torch.float16)
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        if is_query:
            batch = [apply_query_prompt(t) for t in batch]
        features = model.tokenize(batch)
        features = {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in features.items()
        }
        with autocast:
            emb = model(features)["sentence_embedding"]
        chunks.append(emb.float())
    return torch.cat(chunks, dim=0)
