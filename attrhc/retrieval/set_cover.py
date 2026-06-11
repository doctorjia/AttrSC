"""Unified set-cover over mixed document + cache candidate items.

Provides:
  CandidateItem   — uniform wrapper for Document or CacheEntry
  phi_doc()       — scalar typed-phi for a Document
  _cache_phi()    — typed-phi for a CacheEntry using the sg_emb directly
  unified_set_cover() — greedy set-cover over a mixed pool of CandidateItems
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import numpy as np

from ..decompose.schema import (
    AttrType,
    EntitySubGoal,
    GeoSubGoal,
    NumericSubGoal,
    SemanticSubGoal,
    SubGoal,
    TimeSubGoal,
)
from .content_db import Document


def _parse_iso_to_ts(s) -> "float | None":
    if not s:
        return None
    try:
        if len(s) == 4 and s.isdigit():
            return _dt.datetime(int(s), 1, 1, tzinfo=_dt.timezone.utc).timestamp()
        if len(s) == 7:
            return _dt.datetime.strptime(s, "%Y-%m").replace(
                tzinfo=_dt.timezone.utc).timestamp()
        dt = _dt.datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=_dt.timezone.utc)
        return dt.timestamp()
    except Exception:
        return None


def _jaccard_interval(a0: float, a1: float, b0: float, b1: float) -> float:
    a_lo, a_hi = min(a0, a1), max(a0, a1)
    b_lo, b_hi = min(b0, b1), max(b0, b1)
    inter = max(0.0, min(a_hi, b_hi) - max(a_lo, b_lo))
    union = max(a_hi, b_hi) - min(a_lo, b_lo)
    return inter / union if union > 0 else 0.0


if TYPE_CHECKING:
    from ..cache.entry import CacheEntry

# Minimum text embedding dimension to stay in text space.
_TEXT_DIM_MIN = 64


@dataclass
class CandidateItem:
    source: Literal["doc", "cache"]
    doc_ids: list[str]
    _doc: Document | None = field(default=None, repr=False)
    _entry: "CacheEntry | None" = field(default=None, repr=False)


def phi_doc(
    doc: Document,
    sg: SubGoal,
    sg_emb: np.ndarray | None,
    *,
    numeric_scale: float = 1.0,
) -> float | None:
    """Typed phi for one document against one sub-goal.

    Returns None when the doc has no attributes of the required type
    (caller falls back to omega gate only).

    Encoding strategy per type:
      TIME    — raw Jaccard on Unix timestamp intervals (sg_emb unused / None)
      NUMERIC — raw proximity 1/(1+|Δ|/scale) (sg_emb unused / None)
      ENTITY  — cosine(entity_embs or doc.embedding, sg_emb) in text space
      SEMANTIC — cosine(doc.embedding, sg_emb) in text space
      GEO     — cosine(geo_embs, sg_emb) in GeoEncoder 8d space;
                returns None if no geo_embs → omega-gate passthrough (dimension mismatch for mismatched encoder also returns None)
    """
    if isinstance(sg, TimeSubGoal):
        t0 = _parse_iso_to_ts(sg.start)
        t1 = _parse_iso_to_ts(sg.end)
        if t0 is None and t1 is None:
            return None
        if t0 is None:
            t0 = t1
        if t1 is None:
            t1 = t0
        if not doc.time_ranges:
            return None
        point_goal = (t0 == t1)
        best = 0.0
        for a0, a1 in doc.time_ranges:
            if point_goal:
                if a0 <= float(t0) <= a1:
                    best = max(best, 1.0)
                else:
                    dist = min(abs(float(t0) - a0), abs(float(t0) - a1))
                    best = max(best, 1.0 / (1.0 + dist / (365 * 24 * 3600)))
            else:
                best = max(best, _jaccard_interval(a0, a1, float(t0), float(t1)))
        return best

    if isinstance(sg, NumericSubGoal):
        if not doc.numeric_vals:
            return None
        goal_val = float(sg.value)
        return max(
            1.0 / (1.0 + abs(goal_val - v) / max(numeric_scale, 1e-9))
            for v in doc.numeric_vals
        )

    if sg_emb is None:
        return None
    sg_arr = np.asarray(sg_emb, dtype=np.float32)
    sg_n = sg_arr / (np.linalg.norm(sg_arr) + 1e-9)

    if isinstance(sg, GeoSubGoal):
        if doc.geo_embs and doc.geo_embs[0].shape[0] == sg_arr.shape[0]:
            M = np.stack(doc.geo_embs).astype(np.float32)
            Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
            return (float(np.max(Mn @ sg_n)) + 1.0) / 2.0
        return None  # dimension mismatch → omega fallback

    if isinstance(sg, EntitySubGoal):
        if sg_arr.shape[0] < _TEXT_DIM_MIN:
            return None
        if doc.entity_embs:
            M = np.stack(doc.entity_embs).astype(np.float32)
            Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
            return (float(np.max(Mn @ sg_n)) + 1.0) / 2.0
        if doc.embedding.shape[0] == sg_arr.shape[0]:
            emb_n = doc.embedding / (np.linalg.norm(doc.embedding) + 1e-9)
            return (float(np.dot(emb_n, sg_n)) + 1.0) / 2.0
        return None

    if isinstance(sg, SemanticSubGoal):
        if doc.embedding.shape[0] != sg_arr.shape[0]:
            return None
        emb_n = doc.embedding / (np.linalg.norm(doc.embedding) + 1e-9)
        return (float(np.dot(emb_n, sg_n)) + 1.0) / 2.0

    # RAW / unknown
    if sg_arr.shape[0] >= _TEXT_DIM_MIN and doc.embedding.shape[0] == sg_arr.shape[0]:
        emb_n = doc.embedding / (np.linalg.norm(doc.embedding) + 1e-9)
        return (float(np.dot(emb_n, sg_n)) + 1.0) / 2.0
    return None


def _cache_phi(
    entry: "CacheEntry",
    sg: SubGoal,
    sg_emb: np.ndarray | None,
    *,
    numeric_scale: float = 1.0,
) -> float:
    """Typed phi for a cache entry, passing sg_emb directly for ENTITY/GEO."""
    if isinstance(sg, SemanticSubGoal):
        if sg_emb is None or entry.query_embedding is None:
            return 0.0
        qe = entry.query_embedding.astype(np.float32)
        se = np.asarray(sg_emb, dtype=np.float32)
        qe_n = qe / (np.linalg.norm(qe) + 1e-9)
        se_n = se / (np.linalg.norm(se) + 1e-9)
        return (float(np.dot(qe_n, se_n)) + 1.0) / 2.0

    if isinstance(sg, (EntitySubGoal, GeoSubGoal)):
        if sg_emb is None:
            return 0.0
        t = sg.type if isinstance(sg, EntitySubGoal) else AttrType.GEO
        bucket = entry.buckets.get(t)
        if not bucket or not bucket.payloads:
            return 0.0
        sg_arr = np.asarray(sg_emb, dtype=np.float32)
        if isinstance(sg, EntitySubGoal) and sg_arr.shape[0] < _TEXT_DIM_MIN:
            return 0.0
        sg_n = sg_arr / (np.linalg.norm(sg_arr) + 1e-9)
        payloads = [p for p in bucket.payloads
                    if p.embedding is not None and p.embedding.shape == (sg_arr.shape[0],)]
        if not payloads:
            return 0.0
        M = np.stack([p.embedding for p in payloads]).astype(np.float32)
        Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
        return (float(np.max(Mn @ sg_n)) + 1.0) / 2.0

    if isinstance(sg, TimeSubGoal):
        t0 = _parse_iso_to_ts(sg.start)
        t1 = _parse_iso_to_ts(sg.end)
        if t0 is None and t1 is None:
            return 0.0
        if t0 is None:
            t0 = t1
        if t1 is None:
            t1 = t0
        time_ranges: list[tuple[float, float]] = list(getattr(entry, "time_ranges", None) or [])
        bucket = entry.buckets.get(AttrType.TIME)
        if bucket:
            for p in bucket.payloads:
                try:
                    time_ranges.append((float(p.value[0]), float(p.value[1])))
                except Exception:
                    pass
        if not time_ranges:
            return 0.0
        point_goal = (t0 == t1)
        if point_goal:
            return max(
                (1.0 if a0 <= float(t0) <= a1 else 0.0)
                for a0, a1 in time_ranges
            )
        return max(_jaccard_interval(a0, a1, float(t0), float(t1)) for a0, a1 in time_ranges)

    if isinstance(sg, NumericSubGoal):
        try:
            goal = float(sg.value)
        except (TypeError, ValueError):
            return 0.0
        numeric_vals: list[float] = []
        for v in getattr(entry, "numeric_vals", None) or []:
            try:
                numeric_vals.append(float(v))
            except Exception:
                pass
        bucket = entry.buckets.get(AttrType.NUMERIC)
        if bucket:
            for p in bucket.payloads:
                try:
                    if p.value is not None:
                        numeric_vals.append(float(p.value))
                except Exception:
                    pass
        if not numeric_vals:
            return 0.0
        return max(1.0 / (1.0 + abs(goal - v) / max(numeric_scale, 1e-9)) for v in numeric_vals)

    return 0.0


def _item_omega(item: CandidateItem, query_emb: np.ndarray, B: int) -> float:
    """Semantic relevance ∈ [0, 1] between an item and the query."""
    q = np.asarray(query_emb, dtype=np.float32)
    q_n = q / (np.linalg.norm(q) + 1e-9)
    if item.source == "cache" and item._entry is not None:
        e = item._entry.query_embedding.astype(np.float32)
        e_n = e / (np.linalg.norm(e) + 1e-9)
        raw = (float(np.dot(e_n, q_n)) + 1.0) / 2.0
        return round(raw * B) / B
    if item.source == "doc" and item._doc is not None:
        emb = item._doc.embedding.astype(np.float32)
        emb_n = emb / (np.linalg.norm(emb) + 1e-9)
        raw = (float(np.dot(emb_n, q_n)) + 1.0) / 2.0
        return round(raw * B) / B
    return 0.5


def unified_set_cover(
    candidates: list[CandidateItem],
    sub_goals: list[SubGoal],
    sg_embs: dict[int, np.ndarray],
    query_emb: np.ndarray,
    *,
    top_k: int = 8,
    theta_tau: float = 0.5,
    theta_omega: float = 0.7,
    B: int = 10,
    numeric_scale: float = 1.0,
) -> list[CandidateItem]:
    """Greedy set-cover over mixed doc+cache candidates with unified phi.

    Returns up to top_k CandidateItems: covering items first (ordered by
    coverage count then omega), remainder filled by omega rank.
    """
    if not candidates or not sub_goals:
        return candidates[:top_k]

    N = len(candidates)
    K = len(sub_goals)

    omega = np.array(
        [_item_omega(c, query_emb, B) for c in candidates], dtype=np.float32
    )

    # Build coverage matrix [N × K]
    covers = np.zeros((N, K), dtype=bool)
    for k, sg in enumerate(sub_goals):
        sg_emb = sg_embs.get(k)
        for i, item in enumerate(candidates):
            if omega[i] < theta_omega:
                continue  # omega gate: fail fast
            if item.source == "doc" and item._doc is not None:
                phi = phi_doc(item._doc, sg, sg_emb, numeric_scale=numeric_scale)
                if phi is None:
                    covers[i, k] = True  # omega passed; no typed attr → omega fallback
                else:
                    covers[i, k] = phi >= theta_tau
            elif item.source == "cache" and item._entry is not None:
                phi = _cache_phi(item._entry, sg, sg_emb, numeric_scale=numeric_scale)
                covers[i, k] = phi >= theta_tau

    # Greedy set-cover
    remaining = set(range(K))
    chosen: list[int] = []
    used: set[int] = set()

    while remaining and len(chosen) < top_k:
        best_i, best_score = -1, -1.0
        for i in range(N):
            if i in used:
                continue
            newly = sum(1 for k in remaining if covers[i, k])
            if newly == 0:
                continue
            score = float(newly) + float(omega[i]) * 1e-3
            if score > best_score:
                best_score = score
                best_i = i
        if best_i < 0:
            break
        chosen.append(best_i)
        for k in list(remaining):
            if covers[best_i, k]:
                remaining.discard(k)
        used.add(best_i)

    # Fill remaining quota with omega-ranked candidates
    if len(chosen) < top_k:
        for i in list(np.argsort(-omega)):
            if len(chosen) >= top_k:
                break
            if i not in used:
                chosen.append(i)
                used.add(i)

    return [candidates[i] for i in chosen]
