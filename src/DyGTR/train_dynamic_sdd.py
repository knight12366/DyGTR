#!/usr/bin/env python3
"""Dynamic-graph dual-loss fine-tuning of Qwen3-Embedding-0.6B (shared encoder).

Same shared-encoder dual loss as the best static run (query->tool + beta*tool->tool,
beta=0.1 -> 0.872), BUT the tool->tool positives/negatives are RE-MINED from the
current model each epoch instead of being fixed:

    L = alpha * L_q2t + beta * L_tool(P_t, N_t)

  P_t  = seed positives (history ∩ similar, tool_tool_graph2)  ∪  dynamic positives
         (mutual k-NN above a cosine threshold, per-tool capped) mined from the
         current encoder each refresh.
  N_t  = negatives rebuilt each refresh (easy random, or optional semi-hard).

The query->tool main loss is the external anchor that keeps the self-mined
positives from drifting; seed positives are always retained. See dynamic_graph.py
for the mining + guardrails.

Metric: query->tool recall@3/5 on the test set, comparable to all other runs.
Hardware: Tesla V100 -> fp16 AMP + GradScaler, gradient checkpointing, sdpa.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from dynamic_graph_sdd import load_seed_positives, refresh_graph
from eval_common import build_combined_pool, evaluate_recall
from ft_common import (
    build_query_text,
    build_tool_text,
    encode_with_grad_chunked,
    load_json,
    load_jsonl,
    write_json,
    write_jsonl,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPLIT_DIR = PROJECT_ROOT / "data" / "Toolbench"
DEFAULT_TRAIN_QUESTION_FILE = DEFAULT_SPLIT_DIR / "train_question_set.json"
DEFAULT_TRAIN_TOOL_FILE = DEFAULT_SPLIT_DIR / "train_tool_set.json"
DEFAULT_TEST_TOOL_FILE = DEFAULT_SPLIT_DIR / "test_tool_set.json"
DEFAULT_TEST_QUESTION_FILE = DEFAULT_SPLIT_DIR / "test_question_set.json"
DEFAULT_SEED_TOOL_TOOL_DIR = DEFAULT_SPLIT_DIR / "graphe_data" / "tool_tool_graph2"
DEFAULT_BASE_MODEL_PATH = PROJECT_ROOT / "model" / "Qwen3-Embedding" / "Qwen3-Embedding-0.6B"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "result" / "Toolbench" / "DyGTR" / "default" / "artifacts"
DEFAULT_BEST_MODEL_DIR = PROJECT_ROOT / "model" / "DyGTR" / "Toolbench" / "default"
# Per-epoch refreshed graphs (the training data used each round) are dumped here.
DEFAULT_GRAPH_DUMP_DIR = PROJECT_ROOT / "result" / "Toolbench" / "DyGTR" / "default" / "graphs"


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #
class QueryToolDataset(Dataset):
    def __init__(self, samples): self.samples = samples
    def __len__(self): return len(self.samples)
    def __getitem__(self, i): return self.samples[i]


class ToolPairDataset(Dataset):
    def __init__(self, pairs): self.pairs = pairs
    def __len__(self): return len(self.pairs)
    def __getitem__(self, i): return self.pairs[i]


def identity_collate(batch): return batch


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def build_tool_text_lookup(tool_file: Path) -> dict[str, str]:
    rows = load_json(tool_file)
    return {str(r["tool_id"]): build_tool_text(r) for r in rows}


def load_query_samples(question_file, tool_text_by_id):
    rows = load_json(question_file)
    samples, missing = [], 0
    for row in rows:
        gt = str(row["gt_tool"])
        if gt not in tool_text_by_id:
            missing += 1
            continue
        samples.append((build_query_text(row), gt))
    if missing:
        print(f"[warn] {missing} query rows dropped (gt_tool not in tool set)")
    return samples


def load_seed_negatives(seed_dir, tool_text_by_id):
    """Per-tool hard-negative index from the seed dir's negative pairs."""
    canonical = seed_dir / "tool_tool_negative_pairs.jsonl"
    if not canonical.exists():
        cands = sorted(p for p in seed_dir.glob("*.jsonl") if "negative" in p.name.lower())
        canonical = cands[0] if cands else None
    hard_neg: dict[str, list[str]] = {}
    if canonical is None:
        return hard_neg
    for r in load_jsonl(canonical):
        a, b = str(r["tool_id_a"]), str(r["tool_id_b"])
        if a in tool_text_by_id and b in tool_text_by_id:
            hard_neg.setdefault(a, []).append(b)
            hard_neg.setdefault(b, []).append(a)
    return hard_neg


def _edge_change(current, previous):
    """Summarize how an edge set changed from the previous epoch."""
    if previous is None:
        return {
            "previous_count": None,
            "current_count": len(current),
            "added": len(current),
            "removed": 0,
            "retained": 0,
            "jaccard": None,
        }
    union = current | previous
    return {
        "previous_count": len(previous),
        "current_count": len(current),
        "added": len(current - previous),
        "removed": len(previous - current),
        "retained": len(current & previous),
        "jaccard": len(current & previous) / len(union) if union else 1.0,
    }


def dump_epoch_graph(dump_dir, epoch, tool_pairs, hard_neg, seed_set, tool_name_by_id,
                     refresh_stats, previous_positive_edges=None, previous_negative_edges=None):
    """Persist the graph used this epoch and return edge sets plus change stats."""
    ep = dump_dir / f"epoch_{epoch:02d}"
    pos_rows = []
    for a, b in tool_pairs:
        key = (a, b) if a < b else (b, a)
        pos_rows.append({
            "tool_id_a": a, "tool_id_b": b,
            "source": "seed" if key in seed_set else "dynamic",
            "tool_name_a": tool_name_by_id.get(a, ""),
            "tool_name_b": tool_name_by_id.get(b, ""),
        })
    write_jsonl(ep / "positives.jsonl", pos_rows)
    negative_rows = [{"tool_id": k, "negatives": v} for k, v in hard_neg.items()]
    write_jsonl(ep / "negatives.jsonl", negative_rows)

    positive_edges = {
        tuple(sorted((str(a), str(b)))) for a, b in tool_pairs
    }
    negative_edges = {
        tuple(sorted((str(anchor), str(negative))))
        for anchor, negatives in hard_neg.items()
        for negative in negatives
    }
    change = {
        "compared_with_epoch": epoch - 1 if previous_positive_edges is not None else None,
        "positive_edges": _edge_change(positive_edges, previous_positive_edges),
        "negative_edges": _edge_change(negative_edges, previous_negative_edges),
    }
    stats = {
        "epoch": epoch,
        "num_positives": len(tool_pairs),
        "num_seed": sum(1 for r in pos_rows if r["source"] == "seed"),
        "num_dynamic": sum(1 for r in pos_rows if r["source"] == "dynamic"),
        "tools_with_neg": len(hard_neg),
        "refresh": refresh_stats,
        "change_from_previous_epoch": change,
    }
    write_json(ep / "stats.json", stats)
    return positive_edges, negative_edges, stats


def fmt_hms(seconds: float) -> str:
    """Seconds -> H:MM:SS for the progress lines."""
    total = int(max(0.0, seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:d}:{minutes:02d}:{secs:02d}"


def gpu_mem_note(device) -> str:
    """Current / peak allocated GPU memory, for the progress lines."""
    if device.type != "cuda":
        return ""
    gib = 1024 ** 3
    return (f" | gpu {torch.cuda.memory_allocated(device)/gib:.1f}G"
            f" peak {torch.cuda.max_memory_allocated(device)/gib:.1f}G"
            f" resv {torch.cuda.memory_reserved(device)/gib:.1f}G")


def info_nce_with_ids(anchors, candidates, anchor_ids, candidate_ids, positive_index, temperature):
    logits = (anchors @ candidates.T) / temperature
    device = logits.device
    cand_ids_arr = np.asarray(candidate_ids)
    for i in range(logits.size(0)):
        same = torch.from_numpy(cand_ids_arr == anchor_ids[i]).to(device)
        same[positive_index[i]] = False
        logits[i, same] = float("-inf")
    return F.cross_entropy(logits, positive_index.to(device))


# --------------------------------------------------------------------------- #
# Args
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description="Dynamic-graph dual-loss fine-tune (shared encoder).")
    p.add_argument("--question-file", type=Path, default=DEFAULT_TRAIN_QUESTION_FILE)
    p.add_argument("--tool-file", type=Path, default=DEFAULT_TRAIN_TOOL_FILE)
    p.add_argument("--test-tool-file", type=Path, default=DEFAULT_TEST_TOOL_FILE)
    p.add_argument("--test-question-file", type=Path, default=DEFAULT_TEST_QUESTION_FILE)
    p.add_argument("--seed-tool-tool-dir", type=Path, default=DEFAULT_SEED_TOOL_TOOL_DIR)
    p.add_argument("--base-model-path", type=Path, default=DEFAULT_BASE_MODEL_PATH)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--best-model-dir", type=Path, default=DEFAULT_BEST_MODEL_DIR,
                   help="Where to save the best independently loadable model.")
    p.add_argument("--graph-dump-dir", type=Path, default=DEFAULT_GRAPH_DUMP_DIR,
                   help="Where to dump each epoch's refreshed graph (positives/negatives).")
    p.add_argument("--dump-graphs", action=argparse.BooleanOptionalAction, default=True,
                   help="Save the graph used each epoch under --graph-dump-dir.")

    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=0.1)

    # dynamic-graph controls (positives/negatives chosen by WMC rule scoring)
    p.add_argument("--refresh-every", type=int, default=1, help="Refresh the graph every N epochs.")
    p.add_argument("--refresh-start", type=int, default=2,
                   help="First epoch to start refreshing (earlier epochs use seed only).")
    p.add_argument("--edges-file", type=Path, default=None,
                   help="history_graph_edges.jsonl for cooc/near features. "
                        "Default: <seed-dir>/../history_graph/history_graph_edges.jsonl")
    p.add_argument("--pos-topk", type=int, default=10, help="kNN candidates per tool.")
    p.add_argument("--pos-threshold", type=float, default=0.5, help="WMC P(positive) cutoff.")
    p.add_argument("--neg-threshold", type=float, default=0.5, help="WMC P(negative) cutoff.")
    p.add_argument("--pos-per-tool-cap", type=int, default=5)
    p.add_argument("--neg-per-anchor", type=int, default=8)
    p.add_argument("--sim-mid", type=float, default=0.55, help="logistic center for P(sim).")
    p.add_argument("--sim-scale", type=float, default=0.08, help="logistic scale for P(sim).")

    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--tool-pair-batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--temperature", type=float, default=0.05)
    p.add_argument("--hard-neg-per-anchor", type=int, default=4)
    p.add_argument("--max-seq-length", type=int, default=512)

    # ---- memory controls (do NOT change the loss, only the peak GPU usage) ----
    p.add_argument("--encode-chunk-size", type=int, default=8,
                   help="Forward the training texts through the encoder in chunks of "
                        "this size (0 = one shot). Gradients are identical; peak memory "
                        "and padding waste drop a lot. Lower this first on OOM.")
    p.add_argument("--fused-backward", action="store_true",
                   help="Backward alpha*L_q2t + beta*L_tool in one call (old behaviour, "
                        "keeps both graphs alive at once). Default is to backward each "
                        "loss separately, which is equivalent but ~halves peak memory.")
    p.add_argument("--skip-oom-steps", action=argparse.BooleanOptionalAction, default=True,
                   help="On CUDA OOM, drop that micro-batch and keep training instead of crashing.")
    p.add_argument("--empty-cache-every", type=int, default=0,
                   help="torch.cuda.empty_cache() every N micro-steps (0 = only at epoch/eval boundaries).")

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--attn-implementation", default="sdpa", choices=("sdpa", "eager", "flash_attention_2"))
    p.add_argument("--no-fp16", action="store_true")

    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--early-stop-metric", choices=("recall@5", "recall@3"), default="recall@5")
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--min-delta", type=float, default=0.001)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    from sentence_transformers import SentenceTransformer

    args = parse_args()
    set_seed(args.seed)
    rng = random.Random(args.seed)

    # default edges file (for cooc/near features) sits next to the seed dir
    if args.edges_file is None:
        args.edges_file = args.seed_tool_tool_dir.parent / "history_graph" / "history_graph_edges.jsonl"

    for destination in (args.output_dir, args.best_model_dir, args.graph_dump_dir):
        if destination.exists() and any(destination.iterdir()) and not args.overwrite and not args.dry_run:
            raise FileExistsError(f"Output exists, use --overwrite: {destination}")

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    use_fp16 = (not args.no_fp16) and device.type == "cuda"

    # ---- data ----
    tool_text_by_id = build_tool_text_lookup(args.tool_file)
    tool_name_by_id = {str(r["tool_id"]): str(r.get("tool_name") or "")
                       for r in load_json(args.tool_file)}
    all_tool_ids = list(tool_text_by_id.keys())
    query_samples = load_query_samples(args.question_file, tool_text_by_id)
    seed_positives = load_seed_positives(args.seed_tool_tool_dir, tool_text_by_id)
    seed_set = {(a, b) if a < b else (b, a) for a, b in seed_positives}
    seed_hard_neg = load_seed_negatives(args.seed_tool_tool_dir, tool_text_by_id)
    test_questions = load_json(args.test_question_file)
    eval_tool_ids, eval_tool_texts, _ = build_combined_pool(args.tool_file, args.test_tool_file)

    print(f"Query->tool samples : {len(query_samples)}")
    print(f"Seed tool positives : {len(seed_positives)} | seed tools-with-neg: {len(seed_hard_neg)}")
    print(f"All training tools  : {len(all_tool_ids)}")
    print(f"Eval pool tools     : {len(eval_tool_ids)} | eval questions: {len(test_questions)}")
    print(f"Device: {device} | fp16: {use_fp16} | alpha={args.alpha} beta={args.beta} "
          f"| refresh_every={args.refresh_every} start={args.refresh_start}")

    if args.dry_run:
        return

    # ---- model ----
    model = SentenceTransformer(str(args.base_model_path), device=str(device),
                                model_kwargs={"attn_implementation": args.attn_implementation})
    model.max_seq_length = args.max_seq_length
    if args.gradient_checkpointing:
        model[0].auto_model.gradient_checkpointing_enable()
        model[0].auto_model.config.use_cache = False

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)

    query_loader = DataLoader(QueryToolDataset(query_samples), batch_size=args.batch_size,
                              shuffle=True, drop_last=True, collate_fn=identity_collate)
    steps_per_epoch = len(query_loader)
    total_optim_steps = max(1, (steps_per_epoch * args.epochs) // args.grad_accum)
    warmup_steps = int(total_optim_steps * args.warmup_ratio)

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_optim_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    autocast = torch.cuda.amp.autocast(enabled=use_fp16, dtype=torch.float16)

    # initial graph = seed
    tool_pairs = [(a, b) for a, b in seed_positives]
    hard_neg = seed_hard_neg

    best_metric, best_epoch, patience_counter = float("-inf"), 0, 0
    stop_reason = "max_epochs_reached"
    history: list[dict[str, Any]] = []
    graph_evolution: list[dict[str, Any]] = []
    previous_positive_edges = None
    previous_negative_edges = None
    run_start = time.time()
    print(f"Run start: {time.strftime('%Y-%m-%d %H:%M:%S')} | steps/epoch={steps_per_epoch} "
          f"| batch={args.batch_size} tool_pairs={args.tool_pair_batch_size} "
          f"grad_accum={args.grad_accum} encode_chunk={args.encode_chunk_size} "
          f"max_seq={args.max_seq_length} fused_backward={args.fused_backward}", flush=True)

    for epoch in range(1, args.epochs + 1):
        # ---- refresh the dynamic graph (from epoch >= refresh_start) ----
        refresh_stats = None
        if epoch >= args.refresh_start and ((epoch - args.refresh_start) % args.refresh_every == 0):
            if device.type == "cuda":
                torch.cuda.empty_cache()
            refresh_start_time = time.time()
            tool_pairs, hard_neg, refresh_stats = refresh_graph(
                model, tool_ids=all_tool_ids, tool_text_by_id=tool_text_by_id,
                tool_name_by_id=tool_name_by_id, seed_positives=seed_positives,
                edges_file=args.edges_file, device=device,
                knn=args.pos_topk, pos_threshold=args.pos_threshold,
                neg_threshold=args.neg_threshold, pos_per_tool_cap=args.pos_per_tool_cap,
                neg_per_anchor=args.neg_per_anchor, rng=rng,
                sim_mid=args.sim_mid, sim_scale=args.sim_scale,
                encode_batch_size=args.eval_batch_size, max_seq_length=args.max_seq_length,
            )
            print(f"  [refresh @ epoch {epoch}] took {fmt_hms(time.time() - refresh_start_time)}"
                  f"{gpu_mem_note(device)} {json.dumps(refresh_stats)}", flush=True)

        # Small datasets (API-Bank has 31 seed pairs) can have fewer positives than
        # tool_pair_batch_size; with drop_last=True that yields ZERO batches and the
        # tool-loss iterator dies on StopIteration. Shrink the batch instead.
        tool_pair_bs = max(1, min(args.tool_pair_batch_size, len(tool_pairs)))
        if tool_pair_bs < args.tool_pair_batch_size:
            print(f"  [warn] only {len(tool_pairs)} tool positives -> tool_pair_batch_size "
                  f"{args.tool_pair_batch_size} -> {tool_pair_bs}", flush=True)
        tool_loader = DataLoader(ToolPairDataset(tool_pairs), batch_size=tool_pair_bs,
                                 shuffle=True, drop_last=len(tool_pairs) >= tool_pair_bs,
                                 collate_fn=identity_collate)
        has_tool_loss = len(tool_pairs) > 0 and args.beta != 0.0

        # persist the graph used this epoch (positives/negatives + stats)
        if args.dump_graphs:
            previous_positive_edges, previous_negative_edges, graph_stats = dump_epoch_graph(
                args.graph_dump_dir, epoch, tool_pairs, hard_neg, seed_set,
                tool_name_by_id, refresh_stats, previous_positive_edges,
                previous_negative_edges,
            )
            graph_evolution.append(graph_stats)
            write_json(args.graph_dump_dir / "graph_evolution.json", graph_evolution)

        model.train()
        tool_iter = iter(tool_loader)
        totals = {"q2t": 0.0, "tool": 0.0, "total": 0.0}
        step_count = 0
        oom_skipped = 0
        pending_micro = 0  # micro-batches accumulated into the current optimizer step
        optimizer.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        epoch_start = time.time()
        print(f"[epoch {epoch}/{args.epochs}] train start {time.strftime('%Y-%m-%d %H:%M:%S')} "
              f"| {steps_per_epoch} steps | tool positives {len(tool_pairs)}"
              f" | elapsed total {fmt_hms(time.time() - run_start)}", flush=True)

        for micro_step, q_batch in enumerate(query_loader, start=1):
            # ---- the tool pair batch for this micro-step ----
            pair_batch: list = []
            if has_tool_loss:
                try:
                    pair_batch = next(tool_iter)
                except StopIteration:
                    tool_iter = iter(tool_loader)
                    pair_batch = next(tool_iter)

            q_emb = qt_emb = loss_q2t = a_emb = cand_emb = loss_tool = loss = None
            try:
                # ---- L_q2t ----
                q_texts = [q for q, _ in q_batch]
                q_tool_ids = [t for _, t in q_batch]
                q_tool_texts = [tool_text_by_id[t] for t in q_tool_ids]
                with autocast:
                    q_emb = encode_with_grad_chunked(model, q_texts, is_query=True, device=device,
                                                     max_seq_length=args.max_seq_length,
                                                     chunk_size=args.encode_chunk_size)
                    qt_emb = encode_with_grad_chunked(model, q_tool_texts, is_query=False, device=device,
                                                      max_seq_length=args.max_seq_length,
                                                      chunk_size=args.encode_chunk_size)
                    loss_q2t = info_nce_with_ids(q_emb, qt_emb, q_tool_ids, q_tool_ids,
                                                 torch.arange(len(q_batch)), args.temperature)
                loss_q2t_value = float(loss_q2t.detach())
                if not args.fused_backward:
                    # Backward now so the query graph is freed before the tool forward
                    # runs. Summing the two backward passes == backward of the sum.
                    scaler.scale(args.alpha * loss_q2t / args.grad_accum).backward()
                    del q_emb, qt_emb, loss_q2t

                # ---- L_tool (skipped when beta=0 or the graph has no pairs) ----
                loss_tool_value = 0.0
                if pair_batch:
                    a_ids = [a for a, _ in pair_batch]
                    b_ids = [b for _, b in pair_batch]
                    hn_ids: list[str] = []
                    for a in a_ids:
                        cands = hard_neg.get(a, [])
                        if cands:
                            hn_ids.extend(rng.sample(cands, min(args.hard_neg_per_anchor, len(cands))))
                    cand_ids = b_ids + hn_ids
                    with autocast:
                        a_emb = encode_with_grad_chunked(model, [tool_text_by_id[i] for i in a_ids],
                                                         is_query=False, device=device,
                                                         max_seq_length=args.max_seq_length,
                                                         chunk_size=args.encode_chunk_size)
                        cand_emb = encode_with_grad_chunked(model, [tool_text_by_id[i] for i in cand_ids],
                                                            is_query=False, device=device,
                                                            max_seq_length=args.max_seq_length,
                                                            chunk_size=args.encode_chunk_size)
                        loss_tool = info_nce_with_ids(a_emb, cand_emb, a_ids, cand_ids,
                                                      torch.arange(len(a_ids)), args.temperature)
                    loss_tool_value = float(loss_tool.detach())
                    if args.fused_backward:
                        loss = args.alpha * loss_q2t + args.beta * loss_tool
                        scaler.scale(loss / args.grad_accum).backward()
                    else:
                        scaler.scale(args.beta * loss_tool / args.grad_accum).backward()
                    del a_emb, cand_emb, loss_tool
                elif args.fused_backward:
                    # no tool batch -> the query loss still has to be backwarded
                    scaler.scale(args.alpha * loss_q2t / args.grad_accum).backward()
                    del q_emb, qt_emb, loss_q2t

            except torch.cuda.OutOfMemoryError as exc:
                if not args.skip_oom_steps:
                    raise
                # Drop this micro-batch: partial grads from it are discarded so the
                # next optimizer step only sees complete micro-batches.
                oom_skipped += 1
                optimizer.zero_grad(set_to_none=True)
                pending_micro = 0
                q_emb = qt_emb = loss_q2t = a_emb = cand_emb = loss_tool = loss = None
                torch.cuda.empty_cache()
                print(f"  [oom] epoch {epoch} step {micro_step} skipped "
                      f"({oom_skipped} so far): {str(exc).splitlines()[0]}"
                      f"{gpu_mem_note(device)}", flush=True)
                continue

            totals["q2t"] += loss_q2t_value
            totals["tool"] += loss_tool_value
            totals["total"] += args.alpha * loss_q2t_value + args.beta * loss_tool_value
            step_count += 1
            pending_micro += 1

            # Always log the first few steps (and the last one) so the per-epoch
            # ETA shows up immediately instead of only at step log_every.
            should_log = bool(args.log_every) and (
                micro_step % args.log_every == 0
                or micro_step in (1, 2, 5, 10)
                or micro_step == steps_per_epoch
            )
            if should_log:
                elapsed = time.time() - epoch_start
                rate = micro_step / max(1e-9, elapsed)
                eta = (steps_per_epoch - micro_step) / max(1e-9, rate)
                print(f"  epoch {epoch} step {micro_step}/{steps_per_epoch} "
                      f"({100.0 * micro_step / steps_per_epoch:5.1f}%) "
                      f"loss={totals['total']/max(1, step_count):.4f} q2t={totals['q2t']/max(1, step_count):.4f} "
                      f"tool={totals['tool']/max(1, step_count):.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                      f"| {fmt_hms(elapsed)}<{fmt_hms(eta)} {rate:.2f} it/s"
                      f"{gpu_mem_note(device)}", flush=True)
                if micro_step == 1:
                    # First step also covers warmup/cudnn autotune, so this is an
                    # upper-bound sketch of the epoch + whole-run cost.
                    print(f"  [estimate] ~{fmt_hms(elapsed * steps_per_epoch)} per train epoch, "
                          f"~{fmt_hms(elapsed * steps_per_epoch * args.epochs)} for {args.epochs} epochs "
                          f"(excl. eval/refresh); refined at the next steps", flush=True)

            # pending_micro (not micro_step) so an OOM-skipped batch cannot leave the
            # window empty -> scaler.step() always sees real gradients.
            if pending_micro >= args.grad_accum:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scaler.step(optimizer); scaler.update()
                optimizer.zero_grad(set_to_none=True); scheduler.step()
                pending_micro = 0

            if args.empty_cache_every and micro_step % args.empty_cache_every == 0 and device.type == "cuda":
                torch.cuda.empty_cache()

        if pending_micro > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            scaler.step(optimizer); scaler.update()
            optimizer.zero_grad(set_to_none=True); scheduler.step()
            pending_micro = 0

        train_seconds = time.time() - epoch_start
        peak_gib = (torch.cuda.max_memory_allocated(device) / 1024 ** 3
                    if device.type == "cuda" else None)
        row: dict[str, Any] = {
            "epoch": epoch,
            "avg_loss_q2t": totals["q2t"] / max(1, step_count),
            "avg_loss_tool": totals["tool"] / max(1, step_count),
            "avg_loss_total": totals["total"] / max(1, step_count),
            "lr": scheduler.get_last_lr()[0],
            "num_tool_positives": len(tool_pairs),
            "train_seconds": round(train_seconds, 1),
            "oom_skipped_steps": oom_skipped,
            "peak_gpu_gib": round(peak_gib, 2) if peak_gib is not None else None,
        }
        if refresh_stats:
            row["refresh"] = refresh_stats
        if args.dump_graphs:
            row["graph_change"] = graph_stats["change_from_previous_epoch"]

        # Release the training-step blocks before the eval pass allocates its own.
        optimizer.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[epoch {epoch}/{args.epochs}] train done in {fmt_hms(train_seconds)} "
              f"({oom_skipped} oom-skipped) -> evaluating {len(test_questions)} questions "
              f"over {len(eval_tool_ids)} tools{gpu_mem_note(device)}", flush=True)

        eval_start = time.time()
        metrics, _ = evaluate_recall(model, tool_ids=eval_tool_ids, tool_texts=eval_tool_texts,
                                     test_questions=test_questions, ks=[3, 5], device=device,
                                     encode_batch_size=args.eval_batch_size, max_seq_length=args.max_seq_length)
        model.train()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        row["eval_seconds"] = round(time.time() - eval_start, 1)
        row["elapsed_seconds"] = round(time.time() - run_start, 1)
        row.update({k: v for k, v in metrics.items() if k.startswith(("recall@", "hits@"))})
        history.append(row)
        write_json(args.output_dir / "training_history.json", history)  # survive a mid-run crash
        print(json.dumps(row, ensure_ascii=False), flush=True)
        done_epochs = len(history)
        eta_total = (time.time() - run_start) / done_epochs * (args.epochs - done_epochs)
        print(f"[epoch {epoch}/{args.epochs}] elapsed {fmt_hms(time.time() - run_start)} "
              f"| eta to epoch {args.epochs}: {fmt_hms(eta_total)}", flush=True)

        current = row[args.early_stop_metric]
        if current > best_metric + args.min_delta:
            best_metric, best_epoch, patience_counter = current, epoch, 0
            args.best_model_dir.mkdir(parents=True, exist_ok=True)
            model.save(str(args.best_model_dir))
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                stop_reason = f"early_stopped_on_{args.early_stop_metric}_after_{args.patience}_non_improving"
                break

    if best_epoch == 0:
        args.best_model_dir.mkdir(parents=True, exist_ok=True)
        model.save(str(args.best_model_dir))
        best_epoch = history[-1]["epoch"] if history else 0

    metadata = {
        "arch": "shared_encoder_dual_loss__dynamic_tool_tool_graph",
        "loss": "alpha*L_q2t + beta*L_tool(dynamic P_t, N_t)",
        "base_model_path": str(args.base_model_path),
        "result_dir": str(args.output_dir),
        "best_model_dir": str(args.best_model_dir),
        "graph_dump_dir": str(args.graph_dump_dir),
        "seed_tool_tool_dir": str(args.seed_tool_tool_dir),
        "alpha": args.alpha, "beta": args.beta,
        "refresh_every": args.refresh_every, "refresh_start": args.refresh_start,
        "selection": "WMC rule scoring (sim/cooc/lex/cat/near)",
        "pos_topk": args.pos_topk, "pos_threshold": args.pos_threshold,
        "neg_threshold": args.neg_threshold, "pos_per_tool_cap": args.pos_per_tool_cap,
        "neg_per_anchor": args.neg_per_anchor,
        "sim_mid": args.sim_mid, "sim_scale": args.sim_scale,
        "epochs": args.epochs, "batch_size": args.batch_size,
        "tool_pair_batch_size": args.tool_pair_batch_size, "grad_accum": args.grad_accum,
        "lr": args.lr, "temperature": args.temperature,
        "hard_neg_per_anchor": args.hard_neg_per_anchor, "max_seq_length": args.max_seq_length,
        "encode_chunk_size": args.encode_chunk_size, "fused_backward": args.fused_backward,
        "eval_batch_size": args.eval_batch_size,
        "total_seconds": round(time.time() - run_start, 1),
        "total_oom_skipped_steps": sum(r.get("oom_skipped_steps", 0) for r in history),
        "peak_gpu_gib": max((r.get("peak_gpu_gib") or 0.0) for r in history) if history else None,
        "seed": args.seed, "early_stop_metric": args.early_stop_metric,
        "patience": args.patience, "min_delta": args.min_delta,
        "created_at_unix": int(time.time()),
        "best_epoch": best_epoch,
        "best_metric_value": best_metric if best_metric != float("-inf") else None,
        "stop_reason": stop_reason,
        "counts": {"query_tool_samples": len(query_samples),
                   "seed_tool_positives": len(seed_positives),
                   "eval_pool_tools": len(eval_tool_ids), "eval_questions": len(test_questions)},
    }
    write_json(args.output_dir / "training_history.json", history)
    write_json(args.output_dir / "training_summary.json", metadata)
    write_json(args.best_model_dir / "training_summary.json", metadata)
    (args.best_model_dir / "source.txt").write_text(
        f"result_dir={args.output_dir}\nbest_epoch={best_epoch}\n"
        f"metric={args.early_stop_metric}\nvalue={metadata['best_metric_value']}\n",
        encoding="utf-8",
    )
    print(f"Saved results to {args.output_dir}", flush=True)
    print(f"Saved best model to {args.best_model_dir} (best epoch {best_epoch})", flush=True)
    print(f"Total time: {fmt_hms(time.time() - run_start)} | finished "
          f"{time.strftime('%Y-%m-%d %H:%M:%S')} | stop_reason={stop_reason}", flush=True)


if __name__ == "__main__":
    main()
