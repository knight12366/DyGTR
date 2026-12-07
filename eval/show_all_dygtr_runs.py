#!/usr/bin/env python3
"""One-shot status board for every DyGTR run under result/<dataset>/DyGTR/.

Pure stdlib, no GPU, safe to run while training. Shows for each run how many
epochs finished, the best recall@3/@5 and which epoch it came from, whether the
run is still alive, plus the saved models and each dataset's BEST.txt.

    python eval/show_all_dygtr_runs.py
    python eval/show_all_dygtr_runs.py --root /path/to/DyGTR
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

STALE_SECONDS = 600  # no history update for this long -> probably dead, not running


def load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def fmt_hms(seconds: float) -> str:
    total = int(max(0.0, seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:d}:{minutes:02d}:{secs:02d}"


def collect_runs(root: Path) -> list[dict]:
    runs = []
    for run_dir in sorted(root.glob("result/*/DyGTR/*")):
        if not run_dir.is_dir():
            continue
        history = load_json(run_dir / "artifacts" / "training_history.json") or []
        summary = load_json(run_dir / "artifacts" / "training_summary.json")
        scored = [r for r in history if r.get("recall@5") is not None]
        best = max(scored, key=lambda r: r["recall@5"]) if scored else None

        history_file = run_dir / "artifacts" / "training_history.json"
        graphs = sorted(run_dir.glob("graphs/epoch_*"))
        touched = max(
            [p.stat().st_mtime for p in (history_file, run_dir / "training.log") if p.exists()]
            + [g.stat().st_mtime for g in graphs[-1:]] + [0.0]
        )

        if summary:
            status = "finished"
        elif touched and time.time() - touched < STALE_SECONDS:
            status = "RUNNING"
        else:
            status = "stopped?"

        runs.append({
            "dataset": run_dir.parent.parent.name,
            "run": run_dir.name,
            "epochs_done": len(scored),
            "epochs_dumped": len(graphs),
            "best_epoch": best["epoch"] if best else None,
            "best_r3": best.get("recall@3") if best else None,
            "best_r5": best.get("recall@5") if best else None,
            "last_r5": scored[-1]["recall@5"] if scored else None,
            "elapsed": (scored[-1].get("elapsed_seconds") if scored else None),
            "oom": sum(r.get("oom_skipped_steps") or 0 for r in history),
            "status": status,
            "touched": touched,
            "stop_reason": (summary or {}).get("stop_reason"),
            "path": run_dir,
        })
    return runs


def print_runs(runs: list[dict]) -> None:
    print("=== DyGTR runs ===")
    if not runs:
        print("  (none found under result/*/DyGTR/)")
        return
    header = (f"{'dataset':<10} {'ep':>3} {'dump':>4} {'best':>4} {'R@3':>7} {'R@5':>7} "
              f"{'lastR@5':>8} {'oom':>4} {'elapsed':>8} {'status':<9} {'updated':<8} run")
    print(header)
    print("-" * len(header))
    for r in sorted(runs, key=lambda x: x["touched"], reverse=True):
        num = lambda v, s="{:.4f}": (s.format(v) if isinstance(v, (int, float)) else "-")
        print(f"{r['dataset']:<10} {r['epochs_done']:>3} {r['epochs_dumped']:>4} "
              f"{(r['best_epoch'] if r['best_epoch'] is not None else '-'):>4} "
              f"{num(r['best_r3']):>7} {num(r['best_r5']):>7} {num(r['last_r5']):>8} "
              f"{r['oom']:>4} "
              f"{(fmt_hms(r['elapsed']) if r['elapsed'] else '-'):>8} "
              f"{r['status']:<9} "
              f"{(time.strftime('%H:%M:%S', time.localtime(r['touched'])) if r['touched'] else '-'):<8} "
              f"{r['run']}")
        if r["stop_reason"]:
            print(f"{'':<10} └─ stop_reason: {r['stop_reason']}")


def print_models(root: Path) -> None:
    print("\n=== saved models (model/DyGTR/<dataset>/) ===")
    pattern = re.compile(r"_rcall3_([0-9.]+)_recall5_([0-9.]+)")
    model_root = root / "model" / "DyGTR"
    if not model_root.exists():
        print("  (no model/DyGTR yet)")
        return
    for dataset_dir in sorted(p for p in model_root.iterdir() if p.is_dir()):
        best_txt = dataset_dir / "BEST.txt"
        best_name = None
        if best_txt.exists():
            for line in best_txt.read_text(encoding="utf-8").splitlines():
                if line.startswith("best_model="):
                    best_name = line.split("=", 1)[1].strip()
        entries = sorted(p for p in dataset_dir.iterdir() if p.is_dir())
        if not entries:
            print(f"  {dataset_dir.name}: (empty)")
            continue
        print(f"  {dataset_dir.name}:")
        for entry in entries:
            match = pattern.search(entry.name)
            tag = ""
            if entry.name.startswith("_staging__"):
                tag = "  <- staging (run unfinished / rename failed)"
            elif best_name and entry.name == best_name:
                tag = "  <- BEST"
            elif not match:
                tag = "  <- name does not follow the rcall3/recall5 convention"
            print(f"    {entry.name}{tag}")


def print_batches(root: Path) -> None:
    tsvs = sorted((root / "result" / "DyGTR_multi").glob("*/summary.tsv"))
    if not tsvs:
        return
    print("\n=== multi-dataset batch summaries ===")
    for tsv in tsvs:
        print(f"  {tsv.parent.name}/")
        for line in tsv.read_text(encoding="utf-8").splitlines():
            print("    " + "  ".join(field[:44] for field in line.split("\t")))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(f"root: {args.root}   now: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    print_runs(collect_runs(args.root))
    print_models(args.root)
    print_batches(args.root)


if __name__ == "__main__":
    main()
