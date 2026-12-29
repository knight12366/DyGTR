#!/usr/bin/env python3
"""Unified MRR comparison across the six tool-retrieval methods, as a bar chart.

Protocol: one shared set of test queries scored against one shared candidate pool
(train tools + test tools, deduped by tool_id). MRR uses the FULL rank of the ground
truth tool in that pool -- never a rank truncated to top-K -- so a query whose gt
falls deep in the ranking still contributes 1/rank instead of 0.

Two input kinds, both required to be on that same protocol:
  --model  NAME=/path/to/sentence_transformer   (Zero-shot, ToolRetriever, DyGTR)
  --metrics NAME=/path/to/metrics.json          (Tool2Vec, TGR, COLT)

For --metrics inputs the `mrr` field is read as produced by that method's own runner.
The pool size each method reports is recorded and compared against the shared pool;
any mismatch is written into the output JSON and printed, because a smaller candidate
pool inflates MRR and would make the bars incomparable.

Outputs: mrr_comparison.json, mrr_comparison.csv, mrr_comparison.png/.pdf, and an
ASCII bar chart on stdout (also saved as mrr_comparison.txt).
"""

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
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "apibank"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "result" / "MRRCompare" / "apibank"
METHOD_ORDER = ["Zero-shot", "ToolRetriever", "Tool2Vec", "COLT", "TGR", "DyGTR"]
SHORT_LABEL = {
    "Zero-shot": "Zero", "ToolRetriever": "TR", "Tool2Vec": "T2V",
    "COLT": "COLT", "TGR": "TGR", "DyGTR": "DyGTR",
}
# DyGTR is the proposed method, so it gets the one saturated colour; the five
# baselines stay muted so the comparison reads at a glance.
COLORS = {
    "Zero-shot": "#9e9e9e", "ToolRetriever": "#7fa8c9", "Tool2Vec": "#8fbf8c",
    "COLT": "#b394c4", "TGR": "#e8a860", "DyGTR": "#d62728",
}
POOL_KEYS = ("num_tools", "num_cand", "num_candidates", "tool_pool_size")


def parse_named_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Expected NAME=/absolute/path")
    name, raw_path = value.split("=", 1)
    if not name.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("Expected non-empty NAME=/absolute/path")
    return name.strip(), Path(raw_path).expanduser()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model", action="append", type=parse_named_path, default=[],
                        metavar="NAME=PATH", help="SentenceTransformer to evaluate; repeatable.")
    parser.add_argument("--metrics", action="append", type=parse_named_path, default=[],
                        metavar="NAME=PATH", help="Same-protocol metrics JSON with an `mrr` field; repeatable.")
    parser.add_argument("--title", default="API-Bank MRR Comparison")
    parser.add_argument("--top-k", nargs="+", type=int, default=[1, 3, 5, 10],
                        help="Also report Recall@K next to MRR for the --model inputs.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--encode-batch-size", type=int, default=16)
    parser.add_argument("--score-batch-size", type=int, default=256)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle, strict=False)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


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
        raise FileNotFoundError("Missing split file(s):\n  " + "\n  ".join(missing))
    return paths


def read_metrics_file(path: Path) -> dict[str, Any]:
    """Pull `mrr` (and the pool size, when present) out of a method's metrics JSON."""
    payload = load_json(path)
    # COLT's training_summary.json nests the selected epoch's metrics under "best".
    if "mrr" not in payload and isinstance(payload.get("best"), dict):
        payload = payload["best"]
    if "mrr" not in payload:
        raise KeyError(
            f"{path} has no `mrr` field. This method's runner must be re-run after the "
            f"MRR patch, or it is not on the shared protocol."
        )
    value = float(payload["mrr"])
    if value > 1.0:  # some runners report percentages
        value /= 100.0
    pool = next((int(payload[key]) for key in POOL_KEYS if key in payload), None)
    return {"mrr": value, "pool": pool, "source": str(path)}


NICE_STEPS = (0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001)


def pick_step(values: list[float]) -> float:
    """Smallest nice step that keeps the chart under ~9 rows.

    Fixing the step at 0.05 flattens the chart whenever the six methods land in a
    narrow band, which is the normal outcome on a shared candidate pool.
    """
    spread = max(values) - min(values)
    if spread <= 0:
        return NICE_STEPS[3]
    for step in NICE_STEPS:
        if spread / step >= 4:
            return step
    return NICE_STEPS[-1]


def ascii_chart(rows: list[tuple[str, float]], *, step: float | None = None) -> str:
    """Terminal bar chart on a fixed-step axis, so the ranking is readable in a log."""
    if not rows:
        return "(no data)"
    values = [value for _, value in rows]
    if step is None:
        step = pick_step(values)
    # One empty tick above the tallest bar for headroom; the lowest tick sits just
    # under the smallest bar so every method still shows at least one block.
    top = min(1.0, (int(max(values) / step) + 1) * step)
    bottom = max(0.0, int(min(values) / step) * step)
    if top <= bottom:
        top = bottom + step
    ticks: list[float] = []
    tick = top
    while tick > bottom - 1e-9:
        ticks.append(round(tick, 4))
        tick -= step
    column = max(max(len(SHORT_LABEL.get(name, name)) for name, _ in rows) + 2, 7)
    # Tick labels must resolve the step, otherwise a 0.001 step prints the same
    # number on consecutive rows.
    decimals = max(2, -int(math.floor(math.log10(step))))
    gutter = decimals + 3
    pad = " " * (gutter + 2)

    lines = ["MRR", ""]
    for tick in ticks:
        cells = ["█".center(column) if value >= tick - 1e-9 else " " * column
                 for _, value in rows]
        lines.append(f"{tick:>{gutter}.{decimals}f} |" + "".join(cells).rstrip())
    lines.append(pad + "-" * (len(rows) * column + 2))
    lines.append(pad + "".join(SHORT_LABEL.get(name, name).center(column) for name, _ in rows))
    lines.append(pad + "".join(f"{value:.4f}".center(column) for _, value in rows))
    return "\n".join(lines)


def plot_bars(output_dir: Path, rows: list[tuple[str, float]], title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [name for name, _ in rows]
    values = [value for _, value in rows]
    best = max(values)

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    positions = range(len(names))
    bars = ax.bar(positions, values, width=0.62,
                  color=[COLORS.get(name, "#777777") for name in names],
                  edgecolor="white", linewidth=0.8, zorder=3)
    for bar, value in zip(bars, values):
        weight = "bold" if value >= best - 1e-12 else "normal"
        ax.text(bar.get_x() + bar.get_width() / 2, value + best * 0.012,
                f"{value:.4f}", ha="center", va="bottom", fontsize=9.5, fontweight=weight)

    ax.set_xticks(list(positions), names, fontsize=9.5)
    ax.set_ylabel("MRR")
    ax.set_title(title)
    # Start the axis below the smallest bar rather than at 0: on a shared pool the six
    # methods sit in a narrow band, and a 0-based axis hides the differences.
    floor = max(0.0, min(values) - (best - min(values)) * 0.6 - 0.02)
    ax.set_ylim(floor, min(1.0, best + (best - floor) * 0.16))
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_dir / "mrr_comparison.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / "mrr_comparison.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    ks = sorted(set(args.top_k))
    if not ks or ks[0] < 1:
        raise ValueError("All Top-K values must be positive")
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output directory is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.model and not args.metrics:
        raise ValueError("Provide at least one --model or --metrics input")

    import torch

    data_paths = validate_data(args.data_dir)
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    build_combined_pool, evaluate_recall = import_retrieval_helpers()
    tool_ids, tool_texts, _ = build_combined_pool(data_paths["train_tools"], data_paths["test_tools"])
    test_questions = load_json(data_paths["test_questions"])
    shared_pool = len(tool_ids)
    print(f"Shared pool: {shared_pool} tools | test questions: {len(test_questions)}", flush=True)

    ks = [k for k in ks if k <= shared_pool] or [1]
    if ks != sorted(set(args.top_k)):
        print(f"Top-K clipped to the pool size: {ks}", flush=True)

    records: dict[str, dict[str, Any]] = {}
    pool_warnings: list[str] = []

    for name, metrics_path in args.metrics:
        record = read_metrics_file(metrics_path)
        if record["pool"] is not None and record["pool"] != shared_pool:
            warning = (f"{name} scored over {record['pool']} candidates but the shared pool is "
                       f"{shared_pool}; a smaller pool inflates MRR, so this bar is not comparable.")
            pool_warnings.append(warning)
            print(f"[WARNING] {warning}", flush=True)
        records[name] = record
        print(f"[metrics] {name}: mrr={record['mrr']:.4f} <- {metrics_path}", flush=True)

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
        if "mrr" not in metrics:
            raise KeyError("evaluate_recall returned no `mrr`; the eval helper is not patched.")
        records[name] = {"mrr": float(metrics["mrr"]), "pool": shared_pool,
                         "source": str(model_path),
                         "recall": {f"recall@{k}": float(metrics[f"recall@{k}"]) for k in ks}}
        write_json(args.output_dir / "metrics" / f"{name.lower().replace('-', '_')}.json", metrics)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[model {index}/{total_models}] {name} mrr={records[name]['mrr']:.4f} "
              f"in {time.time() - started:.1f}s", flush=True)

    ordered = [name for name in METHOD_ORDER if name in records]
    ordered += [name for name in records if name not in METHOD_ORDER]
    rows = [(name, records[name]["mrr"]) for name in ordered]

    best_name = max(rows, key=lambda item: item[1])[0]
    payload = {
        "title": args.title,
        "data_dir": str(args.data_dir),
        "shared_pool_tools": shared_pool,
        "num_test_questions": len(test_questions),
        "top_k": ks,
        "best_method": best_name,
        "pool_warnings": pool_warnings,
        "methods": {name: records[name] for name in ordered},
        "created_at_unix": int(time.time()),
    }
    write_json(args.output_dir / "mrr_comparison.json", payload)

    with (args.output_dir / "mrr_comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "mrr", "candidate_pool", "source"])
        for name in ordered:
            writer.writerow([name, f"{records[name]['mrr']:.6f}",
                             records[name]["pool"] if records[name]["pool"] is not None else "",
                             records[name]["source"]])

    chart = ascii_chart(rows)
    (args.output_dir / "mrr_comparison.txt").write_text(chart + "\n", encoding="utf-8")
    plot_bars(args.output_dir, rows, args.title)

    print()
    print(chart)
    print()
    print(f"Best: {best_name} (MRR {records[best_name]['mrr']:.4f})")
    if pool_warnings:
        print("Comparability warnings:")
        for warning in pool_warnings:
            print(f"  - {warning}")
    print(f"Saved MRR comparison to {args.output_dir}")


if __name__ == "__main__":
    main()
