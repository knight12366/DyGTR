#!/usr/bin/env python3
"""Evaluate MRR for one or more ToolHop retrieval models."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "ToolHop"


def named_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Expected NAME=/absolute/model/path")
    name, path = value.split("=", 1)
    return name.strip(), Path(path).expanduser()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--model", action="append", type=named_path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--encode-batch-size", type=int, default=16)
    parser.add_argument("--score-batch-size", type=int, default=256)
    parser.add_argument("--max-seq-length", type=int, default=512)
    return parser.parse_args()


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    args = parse_args()
    retriever_dir = Path(__file__).resolve().parents[1] / "src" / "ToolRetriever"
    sys.path.insert(0, str(retriever_dir))
    from eval_query_tool import build_combined_pool, evaluate_recall

    train_tools = args.data_dir / "train_tool_set.json"
    test_tools = args.data_dir / "test_tool_set.json"
    test_questions_path = args.data_dir / "test_question_set.json"
    for path in (train_tools, test_tools, test_questions_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    tool_ids, tool_texts, _ = build_combined_pool(train_tools, test_tools)
    test_questions = load_json(test_questions_path)
    results = {
        "num_questions": len(test_questions),
        "num_tools": len(tool_ids),
        "device": str(device),
        "methods": {},
    }

    for index, (name, model_path) in enumerate(args.model, start=1):
        started = time.time()
        print(f"[{index}/{len(args.model)}] {name}: loading {model_path}", flush=True)
        model = SentenceTransformer(
            str(model_path), device=str(device),
            model_kwargs={"attn_implementation": "sdpa"},
        )
        metrics, _ = evaluate_recall(
            model,
            tool_ids=tool_ids,
            tool_texts=tool_texts,
            test_questions=test_questions,
            ks=[1],
            device=device,
            encode_batch_size=args.encode_batch_size,
            score_batch_size=args.score_batch_size,
            max_seq_length=args.max_seq_length,
        )
        results["methods"][name] = {
            "mrr": float(metrics["mrr"]),
            "num_ranked": int(metrics["num_ranked"]),
            "elapsed_seconds": round(time.time() - started, 2),
        }
        print(f"[{name}] MRR={metrics['mrr']:.8f}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, ensure_ascii=False, indent=2)
    print(f"Saved: {args.output}", flush=True)


if __name__ == "__main__":
    main()
