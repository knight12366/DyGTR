#!/usr/bin/env python3
"""Build the strict ToolBench OOD split described in the DyGTR paper.

The protocol has two hard constraints:

1. Retrieval instances from one original task stay on the same side of the
   split. Unique task texts are represented with TF-IDF and grouped with
   MiniBatchKMeans; semantic clusters are never divided.
2. Every test target tool is absent from both training labels and training
   histories. After the cluster split, complete candidate-test tasks that
   violate this constraint are excluded, never split into individual steps.

The output matches the JSON contract consumed by the DyGTR launchers. Graphs
must be built afterwards from ``train_question_set.json`` only.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import TfidfVectorizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POOL_DIR = PROJECT_ROOT / "data" / "Toolbench" / "source"
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "Toolbench" / "ood_strict"
QUESTION_FILES = ("train_question_set.json", "test_question_set.json")
TOOL_FILES = ("train_tool_set.json", "test_tool_set.json")


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def portable_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return f"<external>/{resolved.name}"


def require_files(root: Path, names: Iterable[str]) -> None:
    missing = [str(root / name) for name in names if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing input files:\n  " + "\n  ".join(missing))


def sample_id(row: dict[str, Any], index: int) -> str:
    return str(row.get("sample_id") or f"toolbench_{index:08d}")


def task_text(row: dict[str, Any]) -> str:
    text = str(row.get("task_query") or row.get("query") or "").strip()
    if not text:
        raise ValueError(f"Question {row.get('sample_id', '<unknown>')} has no task text")
    return text


def target_tool(row: dict[str, Any]) -> str:
    tool = str(row.get("gt_tool") or "").strip()
    if not tool:
        raise ValueError(f"Question {row.get('sample_id', '<unknown>')} has no gt_tool")
    return tool


def deduplicate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, row in enumerate(rows):
        key = sample_id(row, index)
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return unique


@dataclass(frozen=True)
class SplitResult:
    train_rows: list[dict[str, Any]]
    test_rows: list[dict[str, Any]]
    excluded_rows: list[dict[str, Any]]
    task_cluster: dict[str, int]
    test_clusters: set[int]


def semantic_clusters(
    task_texts: list[str], n_clusters: int, seed: int, max_features: int
) -> list[int]:
    if len(task_texts) < 2:
        raise ValueError("At least two unique tasks are required")
    count = min(n_clusters, len(task_texts))
    vectors = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.98,
        max_features=max_features,
        sublinear_tf=True,
    ).fit_transform(task_texts)
    model = MiniBatchKMeans(
        n_clusters=count,
        random_state=seed,
        batch_size=min(2048, max(256, len(task_texts))),
        n_init=10,
    )
    return model.fit_predict(vectors).tolist()


def assign_clusters(
    cluster_sizes: dict[int, int], test_ratio: float, seed: int
) -> set[int]:
    """Greedily choose whole semantic clusters near the requested row ratio."""
    rng = random.Random(seed)
    items = list(cluster_sizes.items())
    rng.shuffle(items)
    items.sort(key=lambda item: item[1], reverse=True)
    target = sum(cluster_sizes.values()) * test_ratio
    selected: set[int] = set()
    current = 0
    for component, size in items:
        if abs((current + size) - target) < abs(current - target):
            selected.add(component)
            current += size
    if not selected or len(selected) == len(items):
        raise ValueError(
            "Semantic clusters do not permit a non-empty train/test split"
        )
    return selected


def build_split(
    rows: list[dict[str, Any]],
    n_clusters: int,
    test_ratio: float,
    seed: int,
    max_features: int,
) -> SplitResult:
    tasks: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        tasks[task_text(row)].append(row)

    texts = sorted(tasks)
    labels = semantic_clusters(texts, n_clusters, seed, max_features)
    task_cluster = dict(zip(texts, labels))

    cluster_sizes: dict[int, int] = defaultdict(int)
    for text, task_rows in tasks.items():
        cluster_sizes[task_cluster[text]] += len(task_rows)
    test_clusters = assign_clusters(cluster_sizes, test_ratio, seed)

    train_rows: list[dict[str, Any]] = []
    candidate_test_tasks: dict[str, list[dict[str, Any]]] = {}
    for text, task_rows in tasks.items():
        if task_cluster[text] in test_clusters:
            candidate_test_tasks[text] = task_rows
        else:
            train_rows.extend(task_rows)

    # The paper states that test targets are unseen and receive no training
    # graph edge. A target occurring anywhere in a training trajectory violates
    # that condition, even if it was not the final label of that row.
    train_visible_tools = referenced_tools(train_rows)
    test_rows: list[dict[str, Any]] = []
    excluded_rows: list[dict[str, Any]] = []
    for task_rows in candidate_test_tasks.values():
        task_targets = {target_tool(row) for row in task_rows}
        if task_targets.isdisjoint(train_visible_tools):
            test_rows.extend(task_rows)
        else:
            excluded_rows.extend(task_rows)

    test_targets = {target_tool(row) for row in test_rows}
    overlap = train_visible_tools & test_targets
    if overlap:
        raise AssertionError(f"Training-graph leakage detected for {len(overlap)} tools")
    if not test_rows:
        raise ValueError("No strict-OOD test tasks remain after leakage filtering")

    return SplitResult(
        train_rows=train_rows,
        test_rows=test_rows,
        excluded_rows=excluded_rows,
        task_cluster=task_cluster,
        test_clusters=test_clusters,
    )


def referenced_tools(rows: Iterable[dict[str, Any]]) -> set[str]:
    tools: set[str] = set()
    for row in rows:
        tools.add(target_tool(row))
        tools.update(str(tool) for tool in row.get("history_track", []))
    return tools


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-dir", type=Path, default=DEFAULT_POOL_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--test-ratio", type=float, default=0.5)
    parser.add_argument("--n-clusters", type=int, default=100)
    parser.add_argument("--max-features", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 < args.test_ratio < 1.0:
        raise ValueError("--test-ratio must be between 0 and 1")
    if args.n_clusters < 2:
        raise ValueError("--n-clusters must be at least 2")

    require_files(args.pool_dir, QUESTION_FILES + TOOL_FILES)
    rows = deduplicate(
        load_json(args.pool_dir / QUESTION_FILES[0])
        + load_json(args.pool_dir / QUESTION_FILES[1])
    )
    tools_by_id: dict[str, dict[str, Any]] = {}
    for filename in TOOL_FILES:
        for tool in load_json(args.pool_dir / filename):
            tools_by_id.setdefault(str(tool["tool_id"]), tool)

    split = build_split(
        rows, args.n_clusters, args.test_ratio, args.seed, args.max_features
    )
    train_targets = {target_tool(row) for row in split.train_rows}
    test_targets = {target_tool(row) for row in split.test_rows}
    train_referenced = referenced_tools(split.train_rows)

    # Training tools are the tools visible in training trajectories. Every other
    # card remains in the test side, so their union is the full candidate pool.
    train_tools = [
        tool for key, tool in sorted(tools_by_id.items()) if key in train_referenced
    ]
    test_tools = [
        tool for key, tool in sorted(tools_by_id.items()) if key not in train_referenced
    ]
    missing_targets = (train_targets | test_targets) - set(tools_by_id)
    if missing_targets:
        raise ValueError(f"Missing tool cards for {len(missing_targets)} target tools")

    test_ids = {sample_id(row, index) for index, row in enumerate(split.test_rows)}
    excluded_ids = {
        sample_id(row, index) for index, row in enumerate(split.excluded_rows)
    }
    assignments: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(rows):
        cluster = split.task_cluster[task_text(row)]
        row_id = sample_id(row, index)
        if row_id in test_ids:
            assignment = "test"
        elif row_id in excluded_ids:
            assignment = "excluded_for_target_leakage"
        else:
            assignment = "train"
        assignments[row_id] = {
            "semantic_cluster": cluster,
            "split": assignment,
        }

    metadata = {
        "source_dataset": "ToolBench",
        "protocol": "task-level TF-IDF clusters; complete test tasks filtered for strict unseen targets",
        "source_pool": portable_path(args.pool_dir),
        "seed": args.seed,
        "n_clusters": args.n_clusters,
        "max_features": args.max_features,
        "requested_test_ratio": args.test_ratio,
        "candidate_test_ratio": (len(split.test_rows) + len(split.excluded_rows)) / len(rows),
        "actual_test_ratio": len(split.test_rows) / (len(split.train_rows) + len(split.test_rows)),
        "total_samples": len(rows),
        "total_tasks": len(split.task_cluster),
        "train_samples": len(split.train_rows),
        "test_samples": len(split.test_rows),
        "excluded_candidate_test_samples": len(split.excluded_rows),
        "train_target_tools": len(train_targets),
        "test_target_tools": len(test_targets),
        "test_target_overlap_with_training_trajectory_tools": 0,
        "ood_test_questions": len(split.test_rows),
        "ood_test_question_ratio": 1.0,
        "candidate_pool_tools": len(tools_by_id),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    write_json(args.out_dir / "train_question_set.json", split.train_rows)
    write_json(args.out_dir / "test_question_set.json", split.test_rows)
    write_json(args.out_dir / "train_tool_set.json", train_tools)
    write_json(args.out_dir / "test_tool_set.json", test_tools)
    write_json(args.out_dir / "cluster_assignments.json", assignments)
    write_json(args.out_dir / "split_metadata.json", metadata)

    print(
        f"Built strict ToolBench OOD split: {len(split.train_rows)} train / "
        f"{len(split.test_rows)} test ({metadata['actual_test_ratio']:.1%} of retained rows); "
        f"excluded {len(split.excluded_rows)} candidate-test rows"
    )
    print(
        f"Target tools: {len(train_targets)} train / {len(test_targets)} test / "
        "0 overlap; every test row is OOD"
    )
    print(f"Candidate pool: {len(tools_by_id)} tools; output: {args.out_dir}")


if __name__ == "__main__":
    main()
