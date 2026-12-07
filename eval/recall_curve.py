#!/usr/bin/env python3
"""Evaluate retrieval models at shared Top-K values and plot Recall@K curves."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "ToolHop"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "result" / "RecallCurve" / "ToolHop"
DEFAULT_KS = [1, 3, 5, 10, 20, 50, 100]
METHOD_ORDER = ["Zero-shot", "ToolRetriever", "Tool2Vec", "COLT", "TGR", "DyGTR"]


def parse_named_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Expected NAME=/absolute/path")
    name, raw_path = value.split("=", 1)
    if not name.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("Expected non-empty NAME=/absolute/path")
    return name.strip(), Path(raw_path).expanduser()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model", action="append", type=parse_named_path, default=[],
                        metavar="NAME=PATH", help="SentenceTransformer model to evaluate; repeatable.")
    parser.add_argument("--metrics", action="append", type=parse_named_path, default=[],
                        metavar="NAME=PATH", help="Existing same-protocol metrics JSON; repeatable.")
    parser.add_argument("--top-k", nargs="+", type=int, default=DEFAULT_KS)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--encode-batch-size", type=int, default=16)
    parser.add_argument("--score-batch-size", type=int, default=256)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--example-data", action="store_true",
                        help="Plot the user-provided illustrative values; never label them as results.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def import_retrieval_helpers():
    tool_retriever_dir = Path(__file__).resolve().parents[1] / "src" / "ToolRetriever"
    sys.path.insert(0, str(tool_retriever_dir))
    from eval_query_tool import build_combined_pool, evaluate_recall  # type: ignore
    return build_combined_pool, evaluate_recall


def validate_data(data_dir: Path) -> dict[str, Path]:
    paths = {
        "train_tools": data_dir / "train_tool_set.json",
        "test_tools": data_dir / "test_tool_set.json",
        "test_questions": data_dir / "test_question_set.json",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing ToolHop file(s):\n  " + "\n  ".join(missing))
    return paths


def read_metric_curve(path: Path, ks: list[int]) -> dict[int, float]:
    payload = load_json(path)
    if "best" in payload and isinstance(payload["best"], dict):
        payload = payload["best"]
    curve: dict[int, float] = {}
    for k in ks:
        key = f"recall@{k}"
        if key not in payload:
            raise KeyError(f"{path} does not contain {key}")
        value = float(payload[key])
        curve[k] = value / 100.0 if value > 1.0 else value
    return curve


def example_curves() -> dict[str, dict[int, float]]:
    rows = {
        "Zero-shot": [31.2, 50.6, 58.1, 66.3, 74.1, 84.2, 90.4],
        "ToolRetriever": [42.8, 63.7, 69.2, 76.4, 82.7, 90.8, 95.0],
        "Tool2Vec": [43.5, 64.5, 70.0, 77.5, 83.5, 91.2, 95.3],
        "COLT": [45.4, 66.4, 72.6, 79.8, 85.2, 92.5, 96.0],
        "TGR": [46.2, 67.8, 73.8, 81.0, 86.0, 93.0, 96.4],
        "DyGTR": [49.8, 71.6, 77.4, 84.5, 89.2, 95.0, 97.8],
    }
    return {
        name: {k: value / 100.0 for k, value in zip(DEFAULT_KS, values)}
        for name, values in rows.items()
    }


def save_table(output_dir: Path, ks: list[int], curves: dict[str, dict[int, float]],
               illustrative: bool) -> None:
    payload = {
        "top_k": ks,
        "illustrative_only": illustrative,
        "methods": {
            name: {f"recall@{k}": curve[k] for k in ks} for name, curve in curves.items()
        },
    }
    write_json(output_dir / "recall_at_k.json", payload)
    with (output_dir / "recall_at_k.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["K", *curves.keys()])
        for k in ks:
            writer.writerow([k, *[f"{100.0 * curve[k]:.4f}" for curve in curves.values()]])


def plot_curves(output_dir: Path, ks: list[int], curves: dict[str, dict[int, float]],
                illustrative: bool) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {
        "Zero-shot": "#777777", "ToolRetriever": "#377eb8", "Tool2Vec": "#4daf4a",
        "COLT": "#984ea3", "TGR": "#ff7f00", "DyGTR": "#d62728",
    }
    markers = ["o", "s", "^", "D", "v", "P"]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    x = list(range(len(ks)))
    for index, (name, curve) in enumerate(curves.items()):
        ax.plot(x, [100.0 * curve[k] for k in ks], label=name,
                color=colors.get(name), marker=markers[index % len(markers)],
                linewidth=2.0, markersize=5.5)
    ax.set_xticks(x, [str(k) for k in ks])
    ax.set_xlabel("Top-K")
    ax.set_ylabel("Recall (%)")
    minimum = min(100.0 * value for curve in curves.values() for value in curve.values())
    ax.set_ylim(max(0, 5 * math.floor((minimum - 5) / 5)), 100)
    ax.set_yticks(range(int(ax.get_ylim()[0] // 10 * 10), 101, 10))
    ax.grid(axis="both", linestyle="--", linewidth=0.6, alpha=0.35)
    ax.legend(ncol=2, frameon=False, loc="lower right")
    if illustrative:
        ax.set_title("Illustrative Recall@K (Not Experimental Results)")
        ax.text(0.5, 0.5, "ILLUSTRATIVE", transform=ax.transAxes, ha="center", va="center",
                fontsize=24, color="gray", alpha=0.14, rotation=25)
    else:
        ax.set_title("ToolHop Recall@K")
    fig.tight_layout()
    stem = "recall_at_k_illustrative" if illustrative else "recall_at_k"
    fig.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    ks = sorted(set(args.top_k))
    if not ks or ks[0] < 1:
        raise ValueError("All Top-K values must be positive")
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output directory is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.example_data:
        if ks != DEFAULT_KS:
            raise ValueError("Illustrative data is defined only for K=1,3,5,10,20,50,100")
        curves = example_curves()
        save_table(args.output_dir, ks, curves, illustrative=True)
        plot_curves(args.output_dir, ks, curves, illustrative=True)
        print(f"Saved clearly marked illustrative outputs to {args.output_dir}")
        return

    if not args.model and not args.metrics:
        raise ValueError("Provide at least one --model or --metrics input")
    import torch

    data_paths = validate_data(args.data_dir)
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    curves: dict[str, dict[int, float]] = {}

    for name, metrics_path in args.metrics:
        curves[name] = read_metric_curve(metrics_path, ks)
        print(f"[metrics] {name}: loaded {metrics_path}", flush=True)

    build_combined_pool, evaluate_recall = import_retrieval_helpers()
    tool_ids, tool_texts, _ = build_combined_pool(data_paths["train_tools"], data_paths["test_tools"])
    test_questions = load_json(data_paths["test_questions"])
    from sentence_transformers import SentenceTransformer

    total_models = len(args.model)
    for index, (name, model_path) in enumerate(args.model, start=1):
        started = time.time()
        print(f"[model {index}/{total_models}] {name} start: {model_path}", flush=True)
        model = SentenceTransformer(str(model_path), device=str(device),
                                    model_kwargs={"attn_implementation": "sdpa"})
        metrics, _ = evaluate_recall(
            model, tool_ids=tool_ids, tool_texts=tool_texts,
            test_questions=test_questions, ks=ks, device=device,
            encode_batch_size=args.encode_batch_size,
            score_batch_size=args.score_batch_size,
            max_seq_length=args.max_seq_length,
        )
        curves[name] = {k: float(metrics[f"recall@{k}"]) for k in ks}
        write_json(args.output_dir / "metrics" / f"{name.lower().replace('-', '_')}.json", metrics)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[model {index}/{total_models}] {name} done in {time.time() - started:.1f}s", flush=True)

    curves = {name: curves[name] for name in METHOD_ORDER if name in curves} | {
        name: curve for name, curve in curves.items() if name not in METHOD_ORDER
    }
    save_table(args.output_dir, ks, curves, illustrative=False)
    plot_curves(args.output_dir, ks, curves, illustrative=False)
    print(f"Saved real Recall@K results to {args.output_dir}")


if __name__ == "__main__":
    main()
