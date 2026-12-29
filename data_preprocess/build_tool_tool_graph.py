#!/usr/bin/env python3
"""Build the seed tool-tool graph (``tool_tool_graph2``) from the history graph.

This is the "route A purified" construction: the seed positives DyGTR starts from
are *workflow co-occurrence* edges, never embedding similarity, so the dynamic
refresh has an evidence source that is independent of the encoder it trains.

Input
    --edges-file  graphe_data/history_graph/history_graph_edges.jsonl
    --tool-file   train_tool_set.json

Construction
    graph        undirected, edges with ``count >= --min-edge-count``, the
                 ``__START__`` node and self-loops dropped
    positives    tool pairs at most ``--positive-max-hop`` apart (1 = adjacent in
                 some training trajectory) whose lexical overlap is at least
                 ``--min-positive-lexical-overlap``. The lexical floor drops
                 pairs that co-occur but share no vocabulary at all, which are
                 the ones the encoder cannot be asked to pull together.
    negatives    for every tool that appears in a positive pair, up to
                 ``--negatives-per-anchor`` partners that are *not* reachable in
                 the graph, rejecting any partner whose lexical overlap exceeds
                 ``--neg-max-lexical-overlap`` (a lexically near-identical tool is
                 not a safe negative just because no trajectory joined them).
                 With ``--easy-negatives-only`` only disconnected partners are
                 sampled; otherwise same-component partners at hop
                 >= ``--negative-min-hop`` are allowed as hard negatives.
                 Sampling uses ``--seed`` and pairs are deduplicated, so an
                 anchor can end up with fewer than the requested number.

Lexical overlap is the Jaccard overlap of tokens taken from ``tool_name`` plus
``tool_description``: lowercase alphanumeric runs of at least 3 characters, with
a small stop list removed. This is the same tokenisation the trainer uses in
``src/DyGTR/dynamic_graph_sdd.py``, so the seed graph and the per-epoch refresh
score lexical similarity the same way.

Outputs (into ``--out-dir``, normally ``<dataset>/graphe_data/tool_tool_graph2``)
    tool_tool_positive_pairs.jsonl
    tool_tool_negative_pairs.jsonl
    tool_tool_pairs.jsonl            positives + negatives in one file
    tool_tool_summary.json           settings, graph statistics, pair counts

Only ``tool_id_a`` / ``tool_id_b`` of the positive file are read by the trainer
(``load_seed_positives``); the remaining fields are there to make the graph
auditable.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
START_NODE = "__START__"

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "of", "for", "to", "and", "or", "get", "set", "list",
         "api", "return", "retrieve", "data", "by", "with", "from", "in", "on"}


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def tool_tokens(text: str) -> set[str]:
    return {t for t in _TOKEN.findall(text.lower()) if len(t) >= 3 and t not in _STOP}


def jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    intersection = len(left & right)
    return intersection / len(left | right) if intersection else 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--edges-file", type=Path, required=True)
    parser.add_argument("--tool-file", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--min-edge-count", type=int, default=1)
    parser.add_argument("--positive-max-hop", type=int, default=1)
    parser.add_argument("--negative-min-hop", type=int, default=5)
    parser.add_argument("--negatives-per-anchor", type=int, default=4)
    parser.add_argument("--neg-max-lexical-overlap", type=float, default=0.5)
    parser.add_argument("--min-positive-lexical-overlap", type=float, default=0.1)
    parser.add_argument("--easy-negatives-only", action="store_true", default=True)
    parser.add_argument("--allow-hard-negatives", dest="easy_negatives_only",
                        action="store_false",
                        help="also sample same-component partners at hop >= --negative-min-hop")
    parser.add_argument("--target-positive-pairs", type=int, default=100000)
    parser.add_argument("--target-negative-pairs", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def tool_payload(tool: dict[str, Any]) -> dict[str, Any]:
    parameters: list[str] = []
    documentation = tool.get("documentation")
    if isinstance(documentation, str):
        try:
            parsed = json.loads(documentation)
            properties = parsed.get("parameters", {}).get("properties", {})
            parameters = list(properties)
        except (json.JSONDecodeError, AttributeError):
            parameters = []
    return {
        "tool_id": tool["tool_id"],
        "tool_name": tool.get("tool_name", ""),
        "tool_description": tool.get("tool_description", ""),
        "parameter_names": parameters,
    }


def bfs_hops(adjacency: dict[str, set[str]], source: str, max_hop: int) -> dict[str, int]:
    """Hop distance from source to every node reachable within max_hop."""
    hops = {source: 0}
    queue = deque([source])
    while queue:
        node = queue.popleft()
        if hops[node] >= max_hop:
            continue
        for neighbour in adjacency.get(node, ()):
            if neighbour not in hops:
                hops[neighbour] = hops[node] + 1
                queue.append(neighbour)
    return hops


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    tools = load_json(args.tool_file)
    tool_by_id = {str(t["tool_id"]): t for t in tools}
    tool_ids = list(tool_by_id)
    tokens = {tool_id: tool_tokens(f"{t.get('tool_name', '')} {t.get('tool_description', '')}")
              for tool_id, t in tool_by_id.items()}
    name_by_id = {tool_id: str(t.get("tool_name", "")) for tool_id, t in tool_by_id.items()}

    # ---- graph ----------------------------------------------------------- #
    edge_count: dict[tuple[str, str], int] = defaultdict(int)
    for row in load_jsonl(args.edges_file):
        src, dst = str(row.get("src_tool")), str(row.get("dst_tool"))
        if src in (START_NODE, dst) or dst == START_NODE:
            continue
        if src not in tool_by_id or dst not in tool_by_id:
            continue
        key = (src, dst) if src < dst else (dst, src)
        edge_count[key] += int(row.get("count", 1))
    edge_count = {k: v for k, v in edge_count.items() if v >= args.min_edge_count}

    adjacency: dict[str, set[str]] = defaultdict(set)
    for left, right in edge_count:
        adjacency[left].add(right)
        adjacency[right].add(left)

    component_of: dict[str, int] = {}
    for tool_id in tool_ids:
        if tool_id in component_of:
            continue
        index = len(set(component_of.values()))
        stack = [tool_id]
        component_of[tool_id] = index
        while stack:
            node = stack.pop()
            for neighbour in adjacency.get(node, ()):
                if neighbour not in component_of:
                    component_of[neighbour] = index
                    stack.append(neighbour)

    # ---- positives ------------------------------------------------------- #
    candidate_positives: dict[tuple[str, str], int] = {}
    if args.positive_max_hop <= 1:
        candidate_positives = {pair: 1 for pair in edge_count}
    else:
        for tool_id in adjacency:
            for other, hop in bfs_hops(adjacency, tool_id, args.positive_max_hop).items():
                if hop == 0:
                    continue
                key = (tool_id, other) if tool_id < other else (other, tool_id)
                candidate_positives[key] = min(candidate_positives.get(key, hop), hop)

    positive_rows: list[dict[str, Any]] = []
    positive_hop_histogram: dict[int, int] = defaultdict(int)
    positives_rejected_lexical = 0
    for (left, right), hop in sorted(candidate_positives.items()):
        overlap = jaccard(tokens[left], tokens[right])
        if overlap < args.min_positive_lexical_overlap:
            positives_rejected_lexical += 1
            continue
        if len(positive_rows) >= args.target_positive_pairs:
            break
        positive_hop_histogram[hop] += 1
        positive_rows.append({
            "pair_key": f"{left}__{right}",
            "tool_id_a": left,
            "tool_id_b": right,
            "label": "positive",
            "route_reasons": [f"graph_{hop}_hop"],
            "hop": hop,
            "edge_count": edge_count.get((left, right), 0),
            "lexical_overlap": round(overlap, 2),
            "tool_name_a": name_by_id[left],
            "tool_name_b": name_by_id[right],
            "tool_a": tool_payload(tool_by_id[left]),
            "tool_b": tool_payload(tool_by_id[right]),
        })

    # ---- negatives ------------------------------------------------------- #
    anchors = sorted({tool_id for row in positive_rows
                      for tool_id in (row["tool_id_a"], row["tool_id_b"])})
    negative_rows: list[dict[str, Any]] = []
    emitted: set[tuple[str, str]] = set()
    negatives_rejected_lexical = 0
    disconnected_count = 0
    far_same_component_count = 0

    for anchor in anchors:
        if len(negative_rows) >= args.target_negative_pairs:
            break
        anchor_component = component_of[anchor]
        pool = [t for t in tool_ids if t != anchor and component_of[t] != anchor_component]
        far_pool: list[str] = []
        if not args.easy_negatives_only:
            hops = bfs_hops(adjacency, anchor, args.negative_min_hop)
            far_pool = [t for t in tool_ids
                        if component_of[t] == anchor_component and t != anchor and t not in hops]
        candidates = pool + far_pool
        if not candidates:
            continue
        # Draw a bounded random slice rather than shuffling the whole pool: on
        # ToolRet the pool is ~44k tools per anchor and the extra draws only
        # matter when the lexical guard rejects a candidate.
        draw = min(len(candidates), max(args.negatives_per_anchor * 8, 32))
        candidates = rng.sample(candidates, draw)
        # Draw this anchor's sample first, then emit only the pairs no earlier
        # anchor already produced: a duplicate consumes a slot instead of being
        # replaced, so a tool with few disconnected partners keeps few negatives.
        sampled: list[str] = []
        for other in candidates:
            if len(sampled) >= args.negatives_per_anchor:
                break
            key = (anchor, other) if anchor < other else (other, anchor)
            if key in edge_count:
                continue
            if jaccard(tokens[anchor], tokens[other]) > args.neg_max_lexical_overlap:
                negatives_rejected_lexical += 1
                continue
            sampled.append(other)

        for other in sampled:
            key = (anchor, other) if anchor < other else (other, anchor)
            if key in emitted:
                continue
            overlap = jaccard(tokens[anchor], tokens[other])
            emitted.add(key)
            disconnected = component_of[other] != anchor_component
            if disconnected:
                disconnected_count += 1
            else:
                far_same_component_count += 1
            negative_rows.append({
                "pair_key": f"{key[0]}__{key[1]}",
                "tool_id_a": anchor,
                "tool_id_b": other,
                "label": "negative",
                "route_reasons": ["graph_disconnected" if disconnected else "graph_far_hop"],
                "disconnected": disconnected,
                "tier": "easy" if disconnected else "hard",
                "lexical_overlap": round(overlap, 2),
                "tool_name_a": name_by_id[anchor],
                "tool_name_b": name_by_id[other],
                "tool_a": tool_payload(tool_by_id[anchor]),
                "tool_b": tool_payload(tool_by_id[other]),
            })

    # ---- outputs --------------------------------------------------------- #
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "tool_tool_positive_pairs.jsonl", positive_rows)
    write_jsonl(out_dir / "tool_tool_negative_pairs.jsonl", negative_rows)
    write_jsonl(out_dir / "tool_tool_pairs.jsonl", positive_rows + negative_rows)

    summary = {
        "source": "history_call_graph",
        "variant": "route_A_purified",
        "edges_file": args.edges_file.name,
        "tool_file": args.tool_file.name,
        "semantics": ("graph proximity = workflow co-occurrence (NOT similarity); "
                      "route A purifies: 1-hop only + edge-count threshold + "
                      "lexical guard on negatives."),
        "settings": {
            "min_edge_count": args.min_edge_count,
            "positive_max_hop": args.positive_max_hop,
            "negative_min_hop": args.negative_min_hop,
            "negatives_per_anchor": args.negatives_per_anchor,
            "neg_max_lexical_overlap": args.neg_max_lexical_overlap,
            "min_positive_lexical_overlap": args.min_positive_lexical_overlap,
            "easy_negatives_only": args.easy_negatives_only,
            "target_positive_pairs": args.target_positive_pairs,
            "target_negative_pairs": args.target_negative_pairs,
            "random_seed": args.seed,
        },
        "graph": {
            # Reported over the tools that actually carry an edge; isolated tools
            # stay available as negative partners but are not part of the graph.
            "nodes": len(adjacency),
            "undirected_edges": len(edge_count),
            "components": len({component_of[t] for t in adjacency}),
            "isolated_tools": len(tool_ids) - len(adjacency),
        },
        "counts": {
            "positive_pairs": len(positive_rows),
            "negative_pairs": len(negative_rows),
            "positive_hop_histogram": {str(k): positive_hop_histogram[k]
                                       for k in sorted(positive_hop_histogram)},
            "positives_rejected_lexical": positives_rejected_lexical,
            "negative_disconnected": disconnected_count,
            "negative_far_same_component": far_same_component_count,
            "negatives_rejected_lexical": negatives_rejected_lexical,
            "unique_tools_in_positive_pairs": len(anchors),
        },
    }
    with (out_dir / "tool_tool_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print(json.dumps({"graph": summary["graph"], "counts": summary["counts"]}, indent=2))
    print(f"Seed tool-tool graph written to {out_dir}")


if __name__ == "__main__":
    main()
