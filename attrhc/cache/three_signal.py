"""Canonical three-signal helpers for AttrHC Pareto scoring.

Every sub-system (lookup, dropout, retrieval ranking) uses the same three scalars:
  ω      — plateau-binned cosine(entry.query_emb, query_emb) ∈ [0, 1]
  φ_attr — fraction of required attribute types that entry has populated buckets for
  φ_pres — fraction of key terms from sub-goals that appear in entry.query text

Static proxies (used when no live query is available, e.g. dropout):
  ω_static      — cosine(entry.query_emb, centroid); 0.5 when centroid is None
  φ_attr_static — n_non-empty typed buckets / 4  (ENTITY/TIME/GEO/NUMERIC)
  φ_pres_static — vocabulary richness of stored query text / VOCAB_NORM
"""
from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np

from ..decompose.schema import AttrType, EntitySubGoal, TimeSubGoal, NumericSubGoal, GeoSubGoal
from .skyline.dominance import pareto_skyline
from .skyline.typed_skyline import compute_omega

if TYPE_CHECKING:
    from .entry import CacheEntry
    from ..decompose.schema import SubGoal

_TYPED_BUCKETS = (AttrType.ENTITY, AttrType.TIME, AttrType.GEO, AttrType.NUMERIC)
_VOCAB_NORM = 8

_STOP_WORDS = frozenset({
    "the", "a", "an", "is", "in", "of", "to", "and", "it", "for",
    "on", "with", "as", "at", "by", "from", "that", "this", "are",
    "was", "be", "has", "had", "not", "or", "but", "if", "we", "he",
    "she", "they", "do", "did", "will", "what", "when", "where", "who",
    "how", "which", "why", "its", "their", "our", "your", "my",
})


# ── live-query signals ────────────────────────────────────────────────────────

def omega(entry: "CacheEntry", query_emb: np.ndarray, B: int = 10) -> float:
    """Plateau-binned cosine(entry.query_emb, query_emb) ∈ [0, 1]."""
    return compute_omega(entry, query_emb, B=B)


def phi_attr(entry: "CacheEntry", sub_goals: list["SubGoal"]) -> float:
    """Fraction of sub-goal types that entry has non-empty attribute buckets for."""
    if not sub_goals:
        return 1.0
    covered = 0
    for g in sub_goals:
        if isinstance(g, EntitySubGoal):
            key = g.type  # either AttrType.ENTITY or AttrType.CATEGORY
            bk = entry.buckets.get(key)
            covered += 1 if (bk and bk.payloads) else 0
        elif isinstance(g, TimeSubGoal):
            bk = entry.buckets.get(AttrType.TIME)
            covered += 1 if (bk and bk.payloads) else 0
        elif isinstance(g, NumericSubGoal):
            bk = entry.buckets.get(AttrType.NUMERIC)
            covered += 1 if (bk and bk.payloads) else 0
        elif isinstance(g, GeoSubGoal):
            bk = entry.buckets.get(AttrType.GEO)
            covered += 1 if (bk and bk.payloads) else 0
        else:
            covered += 1  # SemanticSubGoal: always covered
    return covered / len(sub_goals)


def phi_pres(entry: "CacheEntry", terms: list[str]) -> float:
    """Fraction of key terms (lowercase) that appear in entry.query text."""
    if not terms:
        return 1.0
    q_lower = entry.query.lower()
    return sum(1 for t in terms if t in q_lower) / len(terms)


# ── static proxies (no live query needed) ────────────────────────────────────

def omega_static(entry: "CacheEntry", centroid: np.ndarray | None, B: int = 10) -> float:
    """ω proxy via cosine(entry.query_emb, centroid). Returns 0.5 when centroid is None."""
    if centroid is None:
        return 0.5
    q = entry.query_embedding.astype(np.float64)
    c = np.asarray(centroid, dtype=np.float64)
    qn = q / (np.linalg.norm(q) + 1e-9)
    cn = c / (np.linalg.norm(c) + 1e-9)
    raw = float(np.dot(qn, cn))
    return round(((raw + 1.0) / 2.0) * B) / B


def phi_attr_static(entry: "CacheEntry") -> float:
    """Fraction of typed bucket types (ENTITY/TIME/GEO/NUMERIC) that are non-empty."""
    non_empty = sum(
        1 for t in _TYPED_BUCKETS
        if (bk := entry.buckets.get(t)) and bk.payloads
    )
    return non_empty / len(_TYPED_BUCKETS)


def phi_pres_static(entry: "CacheEntry") -> float:
    """Vocabulary richness of stored query text as a proxy for key-term coverage.

    Counts unique content tokens (len>2, non-stop-word) in entry.query,
    normalised by VOCAB_NORM=8 and capped at 1.0.
    """
    tokens = re.sub(r"[^\w\s]", "", entry.query.lower()).split()
    content_tokens = {t for t in tokens if len(t) > 2 and t not in _STOP_WORDS}
    return min(len(content_tokens) / _VOCAB_NORM, 1.0)


# ── matrix builders ───────────────────────────────────────────────────────────

def three_signal_matrix_static(
    entries: list["CacheEntry"],
    centroid: np.ndarray | None,
    B: int = 10,
) -> np.ndarray:
    """Build (N, 3) float64 matrix of static (ω, φ_attr, φ_pres) proxies.

    Used for dropout where no live query context is available.
    Columns: [omega_static, phi_attr_static, phi_pres_static].
    """
    N = len(entries)
    if N == 0:
        return np.zeros((0, 3), dtype=np.float64)
    mat = np.zeros((N, 3), dtype=np.float64)
    for i, e in enumerate(entries):
        mat[i, 0] = omega_static(e, centroid, B=B)
        mat[i, 1] = phi_attr_static(e)
        mat[i, 2] = phi_pres_static(e)
    return mat


def pareto_filter_3d(
    entries: list["CacheEntry"],
    sub_goals: list["SubGoal"],
    query_emb: np.ndarray,
    B: int = 10,
) -> list["CacheEntry"]:
    """Return Pareto-optimal entries in (ω, φ_attr, φ_pres) space.

    Used in lookup: entries not dominated by any other in the three-signal cube.
    """
    if not entries:
        return []
    from ..retrieval.skyline_retriever import _key_terms
    terms = _key_terms(sub_goals)
    N = len(entries)
    mat = np.zeros((N, 3), dtype=np.float64)
    for i, e in enumerate(entries):
        mat[i, 0] = omega(e, query_emb, B=B)
        mat[i, 1] = phi_attr(e, sub_goals)
        mat[i, 2] = phi_pres(e, terms)
    mask = pareto_skyline(mat)
    return [entries[i] for i in range(N) if mask[i]]
