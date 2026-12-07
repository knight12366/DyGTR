#!/usr/bin/env python3
"""Rule-based positive/negative selection via Weighted Model Counting (WMC).

Instead of hard thresholds (hop<=2 -> positive, random -> negative), we score
each candidate tool pair with a small propositional rule base and pick pos/neg by
the WMC score = probability the pair satisfies the "positive"/"negative" formula.

Boolean variables (per pair a,b), each carries a probability in [0,1]:
  sim   : the two tools are semantically similar   (from the CURRENT model's cosine)
  cooc  : they co-occurred in the training history  (call-graph edge)
  lex   : high name+description token overlap        (Jaccard)
  cat   : same parent tool / namespace               ("*_for_<tool>")
  near  : within a few hops on the call graph

Rules (the knowledge base):
  positive(a,b)  <=>  sim  AND (cooc OR lex OR cat)      # similar AND some support
  negative(a,b)  <=>  ~sim AND ~cooc AND ~cat AND ~near  # unrelated on every axis

WMC(formula) = sum over satisfying assignments m of  prod_i P(var_i = m_i).
For this many variables the exact WMC is a tiny truth-table sum, so we enumerate
the 2^n assignments once (that IS weighted model counting). For a larger / more
complex rule base, compile the formula with PySDD and read its models instead --
the scoring code below is unchanged (it only needs the satisfying models).
"""

from __future__ import annotations

import itertools
import os

import numpy as np

VARS = ("sim", "cooc", "lex", "cat", "near")
_IDX = {v: i for i, v in enumerate(VARS)}

# Analysis hook (B1 leave-one-out): comma-separated signals to force to 0.
# Default "" = no-op, normal runs are unchanged.
_ABLATE = tuple(s.strip() for s in os.environ.get("SDD_ABLATE_SIGNALS", "").split(",")
                if s.strip())
if _ABLATE:
    print(f"[sdd_scorer] ABLATION: forcing signals {_ABLATE} to 0 (leave-one-out).")


def _positive(a: dict) -> bool:
    return a["sim"] and (a["cooc"] or a["lex"] or a["cat"])


def _negative(a: dict) -> bool:
    return (not a["sim"]) and (not a["cooc"]) and (not a["cat"]) and (not a["near"])


def _models(formula) -> np.ndarray:
    """All satisfying assignments as a [M, n] bool array."""
    rows = []
    for bits in itertools.product((False, True), repeat=len(VARS)):
        if formula(dict(zip(VARS, bits))):
            rows.append(bits)
    return np.array(rows, dtype=bool)


# try PySDD for a genuine SDD compilation; fall back to enumeration (equivalent).
def _compile_models(formula):
    return _models(formula)  # exact for this small rule base


POS_MODELS = _compile_models(_positive)
NEG_MODELS = _compile_models(_negative)


def wmc(probs: np.ndarray, models: np.ndarray) -> np.ndarray:
    """probs: [N, n] with P(var=True) per pair. Returns [N] = P(formula true)."""
    out = np.zeros(probs.shape[0], dtype=np.float64)
    for m in models:                                   # sum over satisfying models
        w = np.where(m, probs, 1.0 - probs)            # [N, n] literal weights
        out += w.prod(axis=1)
    return out


# --------------------------------------------------------------------------- #
# Feature -> probability maps (soft, in [0,1])
# --------------------------------------------------------------------------- #
def p_sim(cos: np.ndarray, mid: float = 0.55, scale: float = 0.08) -> np.ndarray:
    """Cosine similarity -> P(similar) via a logistic centered at `mid`."""
    return 1.0 / (1.0 + np.exp(-(cos - mid) / scale))


def build_prob_matrix(cos, cooc, lex, cat, near, *, sim_mid=0.55, sim_scale=0.08) -> np.ndarray:
    """Stack per-pair feature probabilities into [N, len(VARS)] (order = VARS)."""
    n = len(cos)
    P = np.zeros((n, len(VARS)), dtype=np.float64)
    P[:, _IDX["sim"]] = p_sim(np.asarray(cos, dtype=np.float64), sim_mid, sim_scale)
    P[:, _IDX["cooc"]] = np.asarray(cooc, dtype=np.float64)
    P[:, _IDX["lex"]] = np.asarray(lex, dtype=np.float64)
    P[:, _IDX["cat"]] = np.asarray(cat, dtype=np.float64)
    P[:, _IDX["near"]] = np.asarray(near, dtype=np.float64)
    for s in _ABLATE:                       # leave-one-out: drop this literal
        if s in _IDX:
            P[:, _IDX[s]] = 0.0
    return P


def score_pairs(cos, cooc, lex, cat, near, **kw):
    """Return (p_positive, p_negative) arrays for a batch of candidate pairs."""
    P = build_prob_matrix(cos, cooc, lex, cat, near, **kw)
    return wmc(P, POS_MODELS), wmc(P, NEG_MODELS)
