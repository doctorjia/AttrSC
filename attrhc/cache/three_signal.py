"""PARTIALLY DEPRECATED — `three_signal` is the bulk-capacity scorer in
AttrSC v5, NOT the per-insert path.

Per AttrSC v5 §3.2 (`docs/AttrSC_design_v5.md`), the per-insert path is
`attrhc.cache.eviction` (lookup-aligned score σ(e) = utility·recency +
γ·rarity + δ·priority). The three-signal Pareto functions in this module
are still used by `attrhc/cache/skyline/*` for *bulk capacity management*
(bulk drop-in of low-value entries), but they are NOT used by the
production `lookup_two_tier` path — that path uses the closed-form
τ(e, q) from `attrhc.cache.tau_v5`.

Kept in place because:
  - `attrhc/cache/skyline/*` imports the static proxies (φ_attr_static, φ_pres_static)
    for offline bulk-dropout.
  - `experiments/exp_v7_main.py` ablation path still imports `phi_attr`, `phi_pres`,
    `compute_omega` for the per-entry learner ablation.

Do not use these signals in new per-insert / per-lookup code. Use
`attrhc.cache.eviction` and `attrhc.cache.tau_v5` instead.

---

Canonical three-signal helpers for AttrSC Pareto scoring (historical
reference — bulk capacity only in v5).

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
import warnings
from typing import TYPE_CHECKING

import numpy as np

warnings.warn(
    "attrhc.cache.three_signal is DEPRECATED for the per-insert / "
    "per-lookup path. In AttrSC v5 it is only used by "
    "attrhc.cache.skyline for bulk capacity management. Use "
    "attrhc.cache.eviction and attrhc.cache.tau_v5 for the per-insert / "
    "per-lookup path (see docs/AttrSC_design_v5.md §3.2).",
    DeprecationWarning,
    stacklevel=2,
)

from ..decompose.schema import AttrType, EntitySubGoal, TimeSubGoal, NumericSubGoal, GeoSubGoal
def _compute_omega_lazy(entry, query_emb, B):
    from .skyline.typed_skyline import compute_omega  # lazy to break skyline ↔ three_signal cycle
    return compute_omega(entry, query_emb, B=B)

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
    return _compute_omega_lazy(entry, query_emb, B)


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
