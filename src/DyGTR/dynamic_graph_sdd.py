#!/usr/bin/env python3
"""Dynamic tool-tool graph whose positives/negatives are chosen by WMC scoring.

Each refresh:
  1. encode all training tools with the CURRENT model -> embeddings;
  2. build candidate pairs (kNN neighbors for positives; random/far for negatives);
  3. for every candidate compute the rule features (sim/cooc/lex/cat/near);
  4. score with the WMC rule base (sdd_scorer): p_pos, p_neg;
  5. keep pairs with p_pos > pos_threshold as POSITIVES (union with the seed),
     pairs with p_neg > neg_threshold as NEGATIVES.

Guardrails carried over from the plain dynamic graph: seed positives always kept;
the query->tool main loss anchors training; per-tool caps bound growth.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ft_common import encode_no_grad, load_jsonl
from sdd_scorer import score_pairs

_TOK = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "of", "for", "to", "and", "or", "get", "set", "list",
         "api", "return", "retrieve", "data", "by", "with", "from", "in", "on"}


# --------------------------------------------------------------------------- #
# Seed + graph structure
# --------------------------------------------------------------------------- #
def _resolve(dirp: Path, kind: str) -> Path:
    c = dirp / f"tool_tool_{kind}_pairs.jsonl"
    if c.exists():
        return c
    cs = sorted(p for p in dirp.glob("*.jsonl") if kind in p.name.lower())
    if not cs:
        raise FileNotFoundError(f"no '{kind}' jsonl in {dirp}")
    return cs[0]


def load_seed_positives(seed_dir: Path, tool_text_by_id: dict[str, str]) -> list[tuple[str, str]]:
    out = []
    for r in load_jsonl(_resolve(seed_dir, "positive")):
        a, b = str(r["tool_id_a"]), str(r["tool_id_b"])
        if a in tool_text_by_id and b in tool_text_by_id:
            out.append((a, b))
    return out


def load_history_adjacency(edges_file: Path, id_to_idx: dict[str, int]):
    """Undirected adjacency (idx->set) + 1-hop co-occurrence pair set, from edges."""
    adj: dict[int, set[int]] = defaultdict(set)
    cooc: set[tuple[int, int]] = set()
    if edges_file.exists():
        for e in load_jsonl(edges_file):
            a, b = str(e.get("src_tool")), str(e.get("dst_tool"))
            if a == "__START__" or b == "__START__" or a == b:
                continue
            if a in id_to_idx and b in id_to_idx:
                ia, ib = id_to_idx[a], id_to_idx[b]
                adj[ia].add(ib)
                adj[ib].add(ia)
                cooc.add((ia, ib) if ia < ib else (ib, ia))
    return adj, cooc


def tool_tokens(text: str) -> set[str]:
    return {t for t in _TOK.findall(text.lower()) if len(t) >= 3 and t not in _STOP}


def tool_parent(name: str) -> str:
    """Parent tool / namespace, e.g. 'x_for_instagram_cheapest' -> 'instagram_cheapest'."""
    m = re.search(r"_for_(.+)$", name)
    return m.group(1) if m else name


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return inter / len(a | b) if inter else 0.0


# --------------------------------------------------------------------------- #
# Feature computation for a list of candidate (i, j) index pairs
# --------------------------------------------------------------------------- #
def _features(pairs, emb, adj, cooc, tok_list, parent_ids):
    ii = np.array([p[0] for p in pairs])
    jj = np.array([p[1] for p in pairs])
    cos = (emb[ii] * emb[jj]).sum(1).cpu().numpy()
    cat = (parent_ids[ii] == parent_ids[jj]).astype(np.float64)
    lex = np.empty(len(pairs)); co = np.empty(len(pairs)); near = np.empty(len(pairs))
    for k, (i, j) in enumerate(pairs):
        key = (i, j) if i < j else (j, i)
        c = 1.0 if key in cooc else 0.0
        co[k] = c
        lex[k] = _jaccard(tok_list[i], tok_list[j])
        # near = 1-hop co-occur OR share a common neighbor (2-hop)
        near[k] = 1.0 if (c > 0 or (adj.get(i) and adj.get(j) and (adj[i] & adj[j]))) else 0.0
    return cos, co, lex, cat, near


# --------------------------------------------------------------------------- #
# Refresh
# --------------------------------------------------------------------------- #
@torch.no_grad()
def refresh_graph(model, *, tool_ids, tool_text_by_id, tool_name_by_id, seed_positives,
                  edges_file, device, encode_batch_size=64, max_seq_length=512,
                  knn=10, pos_threshold=0.5, neg_threshold=0.5, pos_per_tool_cap=5,
                  neg_per_anchor=8, rng=None, sim_mid=0.55, sim_scale=0.08, chunk=1024):
    """Return (tool_pairs, hard_neg, stats), pos/neg chosen by WMC scoring."""
    N = len(tool_ids)
    id_to_idx = {t: i for i, t in enumerate(tool_ids)}
    tok_list = [tool_tokens(tool_text_by_id[t]) for t in tool_ids]
    parent_ids = np.array([hash(tool_parent(tool_name_by_id.get(t, t))) for t in tool_ids])
    adj, cooc = load_history_adjacency(edges_file, id_to_idx)

    emb = F.normalize(
        encode_no_grad(model, [tool_text_by_id[t] for t in tool_ids], is_query=False,
                       device=device, batch_size=encode_batch_size, max_seq_length=max_seq_length),
        dim=1,
    )

    # ---- positive candidates: kNN neighbors + seed pairs ----
    pos_cand: set[tuple[int, int]] = set()
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        sims = emb[s:e] @ emb.T
        rows = torch.arange(e - s, device=device)
        sims[rows, torch.arange(s, e, device=device)] = -1.0
        idx = sims.topk(knn, dim=1).indices.cpu().numpy()
        for r in range(e - s):
            i = s + r
            for j in idx[r]:
                pos_cand.add((i, int(j)) if i < int(j) else (int(j), i))
    seed_idx = {(id_to_idx[a], id_to_idx[b]) if id_to_idx[a] < id_to_idx[b] else (id_to_idx[b], id_to_idx[a])
                for a, b in seed_positives if a in id_to_idx and b in id_to_idx}
    pos_cand |= seed_idx
    pos_cand = list(pos_cand)

    p_pos, _ = score_pairs(*_features(pos_cand, emb, adj, cooc, tok_list, parent_ids),
                           sim_mid=sim_mid, sim_scale=sim_scale)

    # keep seed always; keep WMC-positive candidates (capped per tool)
    order = np.argsort(-p_pos)
    per = defaultdict(int)
    kept: set[tuple[int, int]] = set(seed_idx)
    n_dyn = 0
    for o in order:
        if p_pos[o] < pos_threshold:
            break
        i, j = pos_cand[o]
        if (i, j) in kept:
            continue
        if per[i] >= pos_per_tool_cap or per[j] >= pos_per_tool_cap:
            continue
        kept.add((i, j)); per[i] += 1; per[j] += 1; n_dyn += 1
    tool_pairs = [(tool_ids[i], tool_ids[j]) for i, j in kept]

    # ---- negative candidates: random tools per positive-anchor, WMC-negative ----
    anchors = sorted({i for i, _ in kept} | {j for _, j in kept})
    hard_neg: dict[str, list[str]] = {}
    pos_of: dict[int, set[int]] = defaultdict(set)
    for i, j in kept:
        pos_of[i].add(j); pos_of[j].add(i)
    for a in anchors:
        cands = []
        tries = 0
        while len(cands) < neg_per_anchor * 4 and tries < neg_per_anchor * 30:
            tries += 1
            b = rng.randrange(N)
            if b == a or b in pos_of[a]:
                continue
            cands.append((a, b) if a < b else (b, a))
        if not cands:
            continue
        _, p_neg = score_pairs(*_features(cands, emb, adj, cooc, tok_list, parent_ids),
                               sim_mid=sim_mid, sim_scale=sim_scale)
        picks = [cands[k] for k in np.argsort(-p_neg) if p_neg[k] >= neg_threshold][:neg_per_anchor]
        if picks:
            hard_neg[tool_ids[a]] = [tool_ids[j if i == a else i] for i, j in picks]

    del emb
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model.train()
    stats = {"seed_positives": len(seed_idx), "dynamic_mined": n_dyn,
             "total_positives": len(tool_pairs), "tools_with_neg": len(hard_neg)}
    return tool_pairs, hard_neg, stats
