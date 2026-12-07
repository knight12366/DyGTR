#!/usr/bin/env python3
"""Create one MRR and Recall@1..100 table from model and metric inputs."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

METHOD_ORDER = ["Zero-shot", "ToolRetriever", "Tool2Vec", "COLT", "TGR", "DyGTR"]


def named_path(value: str) -> tuple[str, Path]:
    name, separator, raw_path = value.partition("=")
    if not separator or not name.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("Expected NAME=/absolute/path")
    return name.strip(), Path(raw_path).expanduser()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", action="append", type=named_path, default=[])
    parser.add_argument("--metrics", action="append", type=named_path, default=[])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--encode-batch-size", type=int, default=16)
    parser.add_argument("--score-batch-size", type=int, default=128)
    parser.add_argument("--max-seq-length", type=int, default=512)
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def metric_payload(path: Path) -> dict[str, Any]:
    payload = load_json(path)
    if "best" in payload and isinstance(payload["best"], dict):
        payload = payload["best"]
    required = ["mrr", *[f"recall@{k}" for k in range(1, 101)]]
    missing = [key for key in required if key not in payload]
    if missing:
        raise KeyError(f"{path} is missing: {', '.join(missing)}")
    return {key: payload[key] for key in required}


def write_outputs(output_dir: Path, rows: dict[str, dict[str, Any]], metadata: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    ordered = {name: rows[name] for name in METHOD_ORDER}
    payload = {**metadata, "methods": ordered}
    with (output_dir / "six_method_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    columns = ["method", "mrr", *[f"recall@{k}" for k in range(1, 101)]]
    with (output_dir / "six_method_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for name, metrics in ordered.items():
            writer.writerow({"method": name, **{key: metrics[key] for key in columns[1:]}})


def main() -> None:
    args = parse_args()
    provided = [name for name, _ in args.model] + [name for name, _ in args.metrics]
    if sorted(provided) != sorted(METHOD_ORDER) or len(set(provided)) != len(METHOD_ORDER):
        raise ValueError(f"Provide each method exactly once: {', '.join(METHOD_ORDER)}")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.output_dir}")

    import torch
    from sentence_transformers import SentenceTransformer

    retriever_dir = Path(__file__).resolve().parents[1] / "src" / "ToolRetriever"
    sys.path.insert(0, str(retriever_dir))
    from eval_query_tool import build_combined_pool, evaluate_recall

    train_tools = args.data_dir / "train_tool_set.json"
    test_tools = args.data_dir / "test_tool_set.json"
    test_questions_path = args.data_dir / "test_question_set.json"
    tool_ids, tool_texts, _ = build_combined_pool(train_tools, test_tools)
    test_questions = load_json(test_questions_path)
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    ks = list(range(1, 101))
    rows: dict[str, dict[str, Any]] = {}

    for name, path in args.metrics:
        rows[name] = metric_payload(path)
        print(f"[metrics] {name}: {path}", flush=True)

    for index, (name, path) in enumerate(args.model, start=1):
        started = time.time()
        print(f"[model {index}/{len(args.model)}] {name}: {path}", flush=True)
        model = SentenceTransformer(
            str(path), device=str(device), model_kwargs={"attn_implementation": "sdpa"}
        )
        metrics, _ = evaluate_recall(
            model, tool_ids=tool_ids, tool_texts=tool_texts,
            test_questions=test_questions, ks=ks, device=device,
            encode_batch_size=args.encode_batch_size,
            score_batch_size=args.score_batch_size,
            max_seq_length=args.max_seq_length,
        )
        rows[name] = {"mrr": metrics["mrr"], **{
            f"recall@{k}": metrics[f"recall@{k}"] for k in ks
        }}
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[model] {name} done in {time.time() - started:.1f}s | MRR={metrics['mrr']:.6f}", flush=True)

    write_outputs(args.output_dir, rows, {
        "data_dir": str(args.data_dir), "num_questions": len(test_questions),
        "num_tools": len(tool_ids), "recall_k": [1, 100],
        "selection_metric": "recall@5", "device": str(device),
        "model_inputs": {name: str(path) for name, path in args.model},
        "metric_inputs": {name: str(path) for name, path in args.metrics},
        "created_at_unix": int(time.time()),
    })
    print(f"Saved six-method table: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
