#!/usr/bin/env python3
"""Build a conservative tool-tool contrastive dataset for ToolACE.

Positive pairs:
  same tool_name and cosine similarity >= positive threshold

Negative pairs:
  same tool_name and cosine similarity <= negative threshold

Ambiguous pairs between the thresholds are skipped.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPLIT_DIR = (
    REPO_ROOT
    / "datasets"
    / "ToolACE"
    / "output"
    / "splits"
    / "train_90_test_10"
)
DEFAULT_TOOL_FILE = DEFAULT_SPLIT_DIR / "train_tool_set.json"
DEFAULT_EMBEDDING_DIR = DEFAULT_SPLIT_DIR / "qwen_tool_embeddings" / "train"
DEFAULT_OUTPUT_DIR = DEFAULT_SPLIT_DIR / "contrastive_data" / "tool_tool"


@dataclass(frozen=True)
class ToolRow:
    tool_id: str
    tool_name: str
    tool_description: str


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_tool_rows(path: Path) -> list[ToolRow]:
    data = load_json(path)
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON array: {path}")

    rows: list[ToolRow] = []
    for row in data:
        if not isinstance(row, dict):
            raise ValueError(f"Expected object rows in {path}")
        rows.append(
            ToolRow(
                tool_id=str(row["tool_id"]),
                tool_name=str(row.get("tool_name") or "").strip(),
                tool_description=str(row.get("tool_description") or "").strip(),
            )
        )
    return rows


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            f.write("\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build tool-tool contrastive pairs from ToolACE train tools."
    )
    parser.add_argument("--tool-file", type=Path, default=DEFAULT_TOOL_FILE)
    parser.add_argument("--embedding-dir", type=Path, default=DEFAULT_EMBEDDING_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--positive-threshold",
        type=float,
        default=0.85,
        help="Same-name pairs with cosine >= this threshold become positive pairs.",
    )
    parser.add_argument(
        "--negative-threshold",
        type=float,
        default=0.70,
        help="Same-name pairs with cosine <= this threshold become negative pairs.",
    )
    parser.add_argument(
        "--min-group-size",
        type=int,
        default=2,
        help="Only inspect tool_name groups with at least this many tools.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing outputs.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print counts only, do not write files.",
    )
    return parser.parse_args()


def main() -> None:
    import numpy as np

    args = parse_args()
    if args.negative_threshold > args.positive_threshold:
        raise ValueError("negative threshold must be <= positive threshold")

    rows = load_tool_rows(args.tool_file)
    tool_ids = load_json(args.embedding_dir / "tool_ids.json")
    if not isinstance(tool_ids, list):
        raise ValueError("tool_ids.json must be a JSON array")
    tool_ids = [str(tool_id) for tool_id in tool_ids]
    embeddings = np.asarray(np.load(args.embedding_dir / "tool_embeddings.npy"), dtype="float32")
    if embeddings.shape[0] != len(tool_ids):
        raise ValueError(
            f"Embedding rows {embeddings.shape[0]} do not match tool_ids {len(tool_ids)}"
        )

    row_by_id = {row.tool_id: row for row in rows}
    missing = [tool_id for tool_id in tool_ids if tool_id not in row_by_id]
    if missing:
        preview = ", ".join(missing[:10])
        raise ValueError(f"tool_ids.json contains IDs missing from tool file: {preview}")

    index_by_id = {tool_id: idx for idx, tool_id in enumerate(tool_ids)}
    groups: dict[str, list[ToolRow]] = defaultdict(list)
    for row in rows:
        if row.tool_name:
            groups[row.tool_name].append(row)

    positive_pairs: list[dict[str, Any]] = []
    negative_pairs: list[dict[str, Any]] = []
    skipped_pairs: list[dict[str, Any]] = []
    group_stats: list[dict[str, Any]] = []

    for tool_name, group_rows in groups.items():
        if len(group_rows) < args.min_group_size:
            continue

        group_positive = 0
        group_negative = 0
        group_skipped = 0
        cosine_values: list[float] = []

        for left, right in combinations(group_rows, 2):
            left_idx = index_by_id[left.tool_id]
            right_idx = index_by_id[right.tool_id]
            cosine = float(np.dot(embeddings[left_idx], embeddings[right_idx]))
            cosine_values.append(cosine)

            pair_row = {
                "tool_id_a": left.tool_id,
                "tool_id_b": right.tool_id,
                "tool_name": tool_name,
                "tool_description_a": left.tool_description,
                "tool_description_b": right.tool_description,
                "cosine_similarity": cosine,
            }

            if cosine >= args.positive_threshold:
                positive_pairs.append(
                    {
                        **pair_row,
                        "label": 1,
                        "rule": "same_name_high_similarity",
                    }
                )
                group_positive += 1
            elif cosine <= args.negative_threshold:
                negative_pairs.append(
                    {
                        **pair_row,
                        "label": 0,
                        "rule": "same_name_low_similarity",
                    }
                )
                group_negative += 1
            else:
                skipped_pairs.append(
                    {
                        **pair_row,
                        "rule": "same_name_ambiguous_similarity",
                    }
                )
                group_skipped += 1

        group_stats.append(
            {
                "tool_name": tool_name,
                "group_size": len(group_rows),
                "pair_count": len(cosine_values),
                "positive_pair_count": group_positive,
                "negative_pair_count": group_negative,
                "skipped_pair_count": group_skipped,
                "min_cosine": min(cosine_values),
                "avg_cosine": sum(cosine_values) / len(cosine_values),
                "max_cosine": max(cosine_values),
                "tool_ids": [row.tool_id for row in group_rows],
            }
        )

    group_stats.sort(key=lambda row: (-row["positive_pair_count"], row["tool_name"]))
    positive_tool_ids = sorted(
        {row["tool_id_a"] for row in positive_pairs} | {row["tool_id_b"] for row in positive_pairs}
    )
    negative_tool_ids = sorted(
        {row["tool_id_a"] for row in negative_pairs} | {row["tool_id_b"] for row in negative_pairs}
    )

    summary = {
        "tool_file": str(args.tool_file),
        "embedding_dir": str(args.embedding_dir),
        "positive_threshold": args.positive_threshold,
        "negative_threshold": args.negative_threshold,
        "min_group_size": args.min_group_size,
        "counts": {
            "total_tools": len(rows),
            "total_named_groups": len(groups),
            "eligible_groups": len(group_stats),
            "positive_pairs": len(positive_pairs),
            "negative_pairs": len(negative_pairs),
            "skipped_pairs": len(skipped_pairs),
            "unique_tools_in_positive_pairs": len(positive_tool_ids),
            "unique_tools_in_negative_pairs": len(negative_tool_ids),
        },
        "outputs": {
            "positive_pairs": str(args.output_dir / "tool_tool_positive_pairs.jsonl"),
            "negative_pairs": str(args.output_dir / "tool_tool_negative_pairs.jsonl"),
            "all_labeled_pairs": str(args.output_dir / "tool_tool_pairs.jsonl"),
            "group_stats": str(args.output_dir / "tool_tool_group_stats.json"),
            "summary": str(args.output_dir / "tool_tool_summary.json"),
        },
    }

    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if args.dry_run:
        return

    outputs = list(summary["outputs"].values())
    existing = [Path(path) for path in outputs if Path(path).exists()]
    if existing and not args.overwrite:
        preview = "\n".join(f"  - {path}" for path in existing[:10])
        raise FileExistsError(
            "Output files already exist. Use --overwrite to replace them:\n" + preview
        )

    write_jsonl(args.output_dir / "tool_tool_positive_pairs.jsonl", positive_pairs)
    write_jsonl(args.output_dir / "tool_tool_negative_pairs.jsonl", negative_pairs)
    write_jsonl(
        args.output_dir / "tool_tool_pairs.jsonl",
        [*positive_pairs, *negative_pairs],
    )
    write_json(args.output_dir / "tool_tool_group_stats.json", group_stats)
    write_json(args.output_dir / "tool_tool_summary.json", summary)

    label_distribution = Counter(row["label"] for row in [*positive_pairs, *negative_pairs])
    print(f"Wrote tool-tool dataset to {args.output_dir}")
    print(f"Label distribution: {dict(label_distribution)}")


if __name__ == "__main__":
    main()
