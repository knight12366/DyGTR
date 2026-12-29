#!/usr/bin/env python3
"""Build the tool-call history graph (the trajectory graph) from a training split.

The history graph is DyGTR's evidence source for *workflow co-occurrence*: an
edge means "tool B was called right after tool A in some training trajectory",
not "tool B resembles tool A".

Input (training split only -- test trajectories must never be read):

    train_question_set.json   one row per retrieval step, with
                              history_track (the tools already called) and
                              gt_tool (the tool called at this step)
    train_tool_set.json       tool_id / tool_name / tool_description

Two transition modes, because the datasets record trajectories differently:

``--transition-mode last_to_gt`` (Toolbench, ToolHop, API-Bank) -- the split is a
sequence of steps, so every step contributes exactly one directed edge

    last(history_track) -> gt_tool

and steps with an empty history contribute ``__START__ -> gt_tool``, so the
virtual start node carries the prior over first-step tools.

``--transition-mode cooc`` (ToolRet) -- the split has no step order: one query is
expanded into one row per gold tool (``<query_id>__g<k>``) and ``history_track``
is always empty. Rows are regrouped by query and every unordered pair of gold
tools of the same query becomes a symmetric pair of edges, which is the same
"used together in one workflow" signal the sequential datasets get from
adjacency. ``--group-pattern`` is the regular expression stripped from
``sample_id`` to recover the query key, and no ``__START__`` node is created.

Outputs (written into ``--out-dir``), matching the layout the launchers read:

    history_graph_nodes.json        per-tool degrees and usage counts
    history_graph_edges.jsonl       src_tool, dst_tool, count, prob
    tool_successors.json            src -> [{tool_id, tool_name, count, prob}]
    tool_predecessors.json          dst -> [{tool_id, tool_name, count, prob}]
    sample_history_evidence.jsonl   per-step history / last tool / target
    sample_allowed_tools.jsonl      per-step candidate set from the graph
    history_graph_summary.json      settings + counts, for the record

``prob`` is the out-edge transition probability ``count / sum(out counts of src)``.
In ``cooc`` mode there is no transition to normalise over, so ``prob`` is 1.0;
the trainer reads only ``src_tool`` and ``dst_tool`` from the edge file.

The allowed-tool set for a step keeps successors of ``last_tool`` that pass both
``count >= --min-successor-count`` and ``prob >= --min-successor-prob``, and takes
the ``--max-allowed`` most frequent of them. When no successor qualifies,
``--fallback-mode all`` falls back to the node's unfiltered successors (still
truncated to ``--max-allowed``) so no step is left with an empty candidate set;
``--fallback-mode none`` leaves it empty.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
START_NODE = "__START__"


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--question-file", type=Path, required=True,
                        help="train_question_set.json of the split")
    parser.add_argument("--tool-file", type=Path, required=True,
                        help="train_tool_set.json of the split")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="output directory, normally <dataset>/graphe_data/history_graph")
    parser.add_argument("--transition-mode", choices=["last_to_gt", "cooc"], default="last_to_gt",
                        help="last_to_gt for stepwise splits, cooc for ToolRet-style splits")
    parser.add_argument("--group-pattern", default=r"__g\d+$",
                        help="regex stripped from sample_id to group cooc rows by query")
    parser.add_argument("--min-successor-count", type=int, default=2)
    parser.add_argument("--min-successor-prob", type=float, default=0.1)
    parser.add_argument("--max-allowed", type=int, default=10)
    parser.add_argument("--fallback-mode", choices=["all", "none"], default="all")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    questions = load_json(args.question_file)
    tools = load_json(args.tool_file)

    name_by_id = {str(t["tool_id"]): str(t.get("tool_name", "")) for t in tools}
    description_by_id = {str(t["tool_id"]): str(t.get("tool_description", "")) for t in tools}
    tool_ids = list(name_by_id)

    edge_count: dict[tuple[str, str], int] = defaultdict(int)
    history_usage: dict[str, int] = defaultdict(int)
    target_count: dict[str, int] = defaultdict(int)
    history_length_distribution: dict[int, int] = defaultdict(int)
    evidence_rows: list[dict[str, Any]] = []
    with_history = 0
    max_history_length = 0
    unique_history_tools: set[str] = set()

    for row in questions:
        gt_tool = str(row.get("gt_tool", ""))
        if gt_tool not in name_by_id:
            continue
        track = [str(t) for t in (row.get("history_track") or []) if str(t) in name_by_id]
        history_length_distribution[len(track)] += 1
        max_history_length = max(max_history_length, len(track))
        for tool_id in track:
            history_usage[tool_id] += 1
            unique_history_tools.add(tool_id)
        last_tool = track[-1] if track else START_NODE
        if track:
            with_history += 1
        target_count[gt_tool] += 1
        if args.transition_mode == "last_to_gt":
            edge_count[(last_tool, gt_tool)] += 1
        evidence_rows.append({
            "sample_id": row.get("sample_id"),
            "step_index": row.get("step_index"),
            "history_length": len(track),
            "history_track": track,
            "last_tool": last_tool,
            "gt_tool": gt_tool,
        })

    cooc_queries = 0
    if args.transition_mode == "cooc":
        group_pattern = re.compile(args.group_pattern)
        gold_by_query: dict[str, set[str]] = defaultdict(set)
        for row in questions:
            gt_tool = str(row.get("gt_tool", ""))
            if gt_tool not in name_by_id:
                continue
            gold_by_query[group_pattern.sub("", str(row.get("sample_id", "")))].add(gt_tool)
        cooc_queries = len(gold_by_query)
        for gold in gold_by_query.values():
            ordered = sorted(gold)
            for index, left in enumerate(ordered):
                for right in ordered[index + 1:]:
                    edge_count[(left, right)] += 1
                    edge_count[(right, left)] += 1

    out_total: dict[str, int] = defaultdict(int)
    in_total: dict[str, int] = defaultdict(int)
    for (src, dst), count in edge_count.items():
        out_total[src] += count
        in_total[dst] += count

    successors: dict[str, list[dict[str, Any]]] = defaultdict(list)
    predecessors: dict[str, list[dict[str, Any]]] = defaultdict(list)
    edge_rows: list[dict[str, Any]] = []
    for (src, dst), count in edge_count.items():
        if args.transition_mode == "cooc":
            prob = 1.0
        else:
            prob = count / out_total[src] if out_total[src] else 0.0
        src_name = START_NODE if src == START_NODE else name_by_id.get(src, src)
        dst_name = name_by_id.get(dst, dst)
        edge_rows.append({
            "src_tool": src, "src_tool_name": src_name,
            "dst_tool": dst, "dst_tool_name": dst_name,
            "count": count, "prob": prob,
        })
        successors[src].append({"tool_id": dst, "tool_name": dst_name,
                                "count": count, "prob": prob})
        predecessors[dst].append({"tool_id": src, "tool_name": src_name,
                                  "count": count, "prob": prob})

    sort_key = lambda item: (-item["count"], item["tool_id"])  # noqa: E731
    for table in (successors, predecessors):
        for node in table:
            table[node].sort(key=sort_key)
    edge_rows.sort(key=lambda r: (-r["count"], r["src_tool"], r["dst_tool"]))

    node_rows: list[dict[str, Any]] = []
    if args.transition_mode == "last_to_gt":
        node_rows.append({
            "tool_id": START_NODE,
            "tool_name": START_NODE,
            "is_virtual_start": True,
            "outgoing_edge_total": out_total.get(START_NODE, 0),
            "incoming_edge_total": 0,
            "out_degree": len(successors.get(START_NODE, [])),
            "in_degree": 0,
            "history_usage_count": 0,
            "target_count": 0,
        })
    for tool_id in tool_ids:
        node_rows.append({
            "tool_id": tool_id,
            "tool_name": name_by_id[tool_id],
            "tool_description": description_by_id[tool_id],
            "is_virtual_start": False,
            "outgoing_edge_total": out_total.get(tool_id, 0),
            "incoming_edge_total": in_total.get(tool_id, 0),
            "out_degree": len(successors.get(tool_id, [])),
            "in_degree": len(predecessors.get(tool_id, [])),
            "history_usage_count": history_usage.get(tool_id, 0),
            "target_count": target_count.get(tool_id, 0),
        })

    allowed_rows: list[dict[str, Any]] = []
    fallback_used = 0
    for row in evidence_rows:
        ranked = successors.get(row["last_tool"], [])
        candidates = [
            item for item in ranked
            if item["count"] >= args.min_successor_count and item["prob"] >= args.min_successor_prob
        ]
        if not candidates and args.fallback_mode == "all":
            fallback_used += 1
            candidates = ranked
        candidates = candidates[:args.max_allowed]
        allowed_rows.append({
            "sample_id": row["sample_id"],
            "step_index": row["step_index"],
            "last_tool": row["last_tool"],
            "gt_tool": row["gt_tool"],
            "allowed_tool_ids": [c["tool_id"] for c in candidates],
            "allowed_tool_names": [c["tool_name"] for c in candidates],
        })

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "history_graph_nodes.json", node_rows)
    write_jsonl(out_dir / "history_graph_edges.jsonl", edge_rows)
    write_json(out_dir / "tool_successors.json", dict(successors))
    write_json(out_dir / "tool_predecessors.json", dict(predecessors))
    write_jsonl(out_dir / "sample_history_evidence.jsonl", evidence_rows)
    write_jsonl(out_dir / "sample_allowed_tools.jsonl", allowed_rows)

    summary = {
        "question_file": args.question_file.name,
        "tool_file": args.tool_file.name,
        "transition_mode": args.transition_mode,
        "start_node": START_NODE if args.transition_mode == "last_to_gt" else None,
        "min_successor_count": args.min_successor_count,
        "min_successor_prob": args.min_successor_prob,
        "max_allowed": args.max_allowed,
        "fallback_mode": args.fallback_mode,
        "counts": {
            "question_rows": len(questions),
            "tool_rows": len(tools),
            "graph_nodes": len(node_rows),
            "graph_edges": len(edge_rows),
            "samples_with_history": with_history,
            "samples_without_history": len(evidence_rows) - with_history,
            "max_history_length": max_history_length,
            "unique_history_tools": len(unique_history_tools),
            "unique_target_tools": len(target_count),
            "samples_using_fallback": fallback_used,
            "cooc_queries": cooc_queries,
            "cooc_undirected_pairs": len(edge_count) // 2 if args.transition_mode == "cooc" else None,
        },
        "history_length_distribution": {str(k): history_length_distribution[k]
                                        for k in sorted(history_length_distribution)},
    }
    write_json(out_dir / "history_graph_summary.json", summary)

    print(json.dumps(summary["counts"], indent=2))
    print(f"History graph written to {out_dir}")


if __name__ == "__main__":
    main()
