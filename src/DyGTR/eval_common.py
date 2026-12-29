#!/usr/bin/env python3
"""Query->tool recall evaluation (shared-encoder). Same protocol as the other
packages: test queries scored against the (train+test deduped) tool pool."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from ft_common import build_query_text, build_tool_text, encode_no_grad, load_json


def build_combined_pool(
    train_tool_file: Path, test_tool_file: Path
) -> tuple[list[str], list[str], dict[str, dict[str, Any]]]:
    lookup: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for path in (train_tool_file, test_tool_file):
        rows = load_json(path)
        if not isinstance(rows, list):
            raise ValueError(f"Expected JSON array: {path}")
        for row in rows:
            tid = str(row["tool_id"])
            if tid not in lookup:
                lookup[tid] = row
                order.append(tid)
    texts = [build_tool_text(lookup[tid]) for tid in order]
    return order, texts, lookup


def evaluate_recall(
    model: Any,
    *,
    tool_ids: list[str],
    tool_texts: list[str],
    test_questions: list[dict[str, Any]],
    ks: list[int],
    device: torch.device,
    encode_batch_size: int = 64,
    score_batch_size: int = 512,
    max_seq_length: int | None = None,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    ks = sorted(set(ks))
    # A K larger than the pool is meaningless and torch.topk raises on it, which
    # matters on small pools (API-Bank has 68 deduped tools).
    max_k = min(max(ks), len(tool_ids))

    tool_emb = encode_no_grad(model, tool_texts, is_query=False, device=device,
                              batch_size=encode_batch_size, max_seq_length=max_seq_length)
    query_texts = [build_query_text(q) for q in test_questions]
    query_emb = encode_no_grad(model, query_texts, is_query=True, device=device,
                               batch_size=encode_batch_size, max_seq_length=max_seq_length)

    id_to_index = {tid: i for i, tid in enumerate(tool_ids)}
    hits = {k: 0 for k in ks}
    reciprocal_ranks: list[float] = []
    for start in range(0, query_emb.size(0), score_batch_size):
        q_chunk = query_emb[start : start + score_batch_size]
        scores = q_chunk @ tool_emb.T
        top = torch.topk(scores, k=max_k, dim=1).indices.cpu().tolist()

        # MRR needs the FULL rank, not the position inside top_ids: a gt tool that
        # falls outside max_k still has a finite reciprocal rank. Truncating here
        # would silently score those queries as 0 and depress MRR.
        chunk_questions = test_questions[start : start + q_chunk.size(0)]
        gt_columns = [id_to_index.get(str(q["gt_tool"]), -1) for q in chunk_questions]
        present = [column >= 0 for column in gt_columns]
        safe_columns = torch.tensor([max(column, 0) for column in gt_columns], device=scores.device)
        gt_scores = scores.gather(1, safe_columns.unsqueeze(1))
        full_ranks = ((scores > gt_scores).sum(dim=1) + 1).cpu().tolist()
        for offset, rank in enumerate(full_ranks):
            if present[offset]:
                reciprocal_ranks.append(1.0 / rank)

        for offset, top_row in enumerate(top):
            gt_tool = str(test_questions[start + offset]["gt_tool"])
            top_ids = [tool_ids[idx] for idx in top_row]
            for k in ks:
                if gt_tool in top_ids[:k]:
                    hits[k] += 1

    total = len(test_questions)
    metrics: dict[str, float] = {
        "num_questions": total,
        "num_tools": len(tool_ids),
        "num_ranked": len(reciprocal_ranks),
        "mrr": sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else 0.0,
    }
    for k in ks:
        metrics[f"hits@{k}"] = hits[k]
        metrics[f"recall@{k}"] = hits[k] / total if total else 0.0
    return metrics, []
