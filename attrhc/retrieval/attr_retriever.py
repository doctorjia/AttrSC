"""Typed AND-Filtered Retrieval for AttrSC.

Pipeline:
  1. Dense pre-filter: top N_pre docs by cosine(doc.emb, query_emb)
  2. Typed AND-filter: doc must satisfy all typed sub-goals (entity/time/numeric/geo)
  3. Cosine re-rank within passing docs; backfill from pre-filter if needed.
"""
from __future__ import annotations

import datetime as _dt

import numpy as np

from .content_db import ContentDB, Document
from ..decompose.schema import (
    EntitySubGoal, GeoSubGoal, NumericSubGoal, RawSubGoal, SemanticSubGoal,
    SubGoal, TimeSubGoal,
)

_FUZZY_THRESHOLD = 80  # rapidfuzz WRatio for entity/geo name matching


def _parse_iso_to_ts(s) -> float | None:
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
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = max(a1, b1) - min(a0, b0)
    return inter / union if union > 0 else 0.0


def _match_entity(doc: Document, g: EntitySubGoal, sg_emb: np.ndarray | None) -> bool:
    val = (g.value or "").lower().strip()
    if not val:
        return True  # no constraint
    # embedding path
    if sg_emb is not None and doc.entity_embs:
        sg = np.asarray(sg_emb, dtype=np.float32)
        sg_n = sg / (np.linalg.norm(sg) + 1e-9)
        for e in doc.entity_embs:
            e = np.asarray(e, dtype=np.float32)
            if e.shape != sg.shape:
                continue
            e_n = e / (np.linalg.norm(e) + 1e-9)
            if (float(np.dot(sg_n, e_n)) + 1.0) / 2.0 >= 0.75:
                return True
    # fuzzy name fallback
    try:
        from rapidfuzz import fuzz as _rfuzz
        return any(_rfuzz.WRatio(val, n.lower()) >= _FUZZY_THRESHOLD
                   for n in doc.entity_names)
    except ImportError:
        return any(val in n.lower() or n.lower() in val for n in doc.entity_names)


def _match_time(doc: Document, g: TimeSubGoal) -> bool:
    if not doc.time_ranges:
        return False
    t0 = _parse_iso_to_ts(g.start)
    t1 = _parse_iso_to_ts(g.end)
    if t0 is None and t1 is None:
        return True
    if t0 is None:
        t0 = t1
    if t1 is None:
        t1 = t0
    point = (t0 == t1)
    for d0, d1 in doc.time_ranges:
        if point:
            if float(d0) <= float(t0) <= float(d1):
                return True
        else:
            if _jaccard_interval(float(d0), float(d1), float(t0), float(t1)) >= 0.3:
                return True
    return False


def _match_numeric(doc: Document, g: NumericSubGoal, tol: float = 0.05) -> bool:
    if not doc.numeric_vals:
        return False
    try:
        goal = float(g.value)
    except (TypeError, ValueError):
        return False
    eps = max(abs(goal) * tol, 1.0)
    return any(abs(float(v) - goal) <= eps for v in doc.numeric_vals)


def _match_geo(doc: Document, g: GeoSubGoal, sg_emb: np.ndarray | None) -> bool:
    name = (g.name or "").lower().strip()
    if not name:
        return True
    if sg_emb is not None and doc.geo_embs:
        sg = np.asarray(sg_emb, dtype=np.float32)
        sg_n = sg / (np.linalg.norm(sg) + 1e-9)
        for e in doc.geo_embs:
            e = np.asarray(e, dtype=np.float32)
            if e.shape != sg.shape:
                continue
            e_n = e / (np.linalg.norm(e) + 1e-9)
            if (float(np.dot(sg_n, e_n)) + 1.0) / 2.0 >= 0.75:
                return True
    try:
        from rapidfuzz import fuzz as _rfuzz
        return any(_rfuzz.WRatio(name, n.lower()) >= _FUZZY_THRESHOLD
                   for n in doc.geo_names)
    except ImportError:
        return any(name in n.lower() or n.lower() in name for n in doc.geo_names)


def _passes_typed_filter(
    doc: Document,
    sub_goals: list[SubGoal],
    sg_embs: dict[int, np.ndarray],
) -> bool:
    """Return True iff doc satisfies all typed sub-goals (AND semantics)."""
    for k, g in enumerate(sub_goals):
        if isinstance(g, (SemanticSubGoal, RawSubGoal)):
            continue  # no typed constraint
        sg_emb = sg_embs.get(k)
        if isinstance(g, EntitySubGoal):
            if not _match_entity(doc, g, sg_emb):
                return False
        elif isinstance(g, TimeSubGoal):
            if not _match_time(doc, g):
                return False
        elif isinstance(g, NumericSubGoal):
            if not _match_numeric(doc, g):
                return False
        elif isinstance(g, GeoSubGoal):
            if not _match_geo(doc, g, sg_emb):
                return False
    return True


class AttrRetriever:
    """Typed AND-Filtered Retrieval: dense pre-filter → typed AND-filter → cosine re-rank."""

    def __init__(self, db: ContentDB, encoder) -> None:
        self.db = db
        self.encoder = encoder

    def retrieve_for_subgoals(
        self,
        sub_goals: list[SubGoal],
        sg_embeddings: dict[int, np.ndarray],
        query_emb: np.ndarray,
        top_k: int = 8,
    ) -> list[tuple[Document, float]]:
        if self.db._dirty:
            self.db._rebuild()
        if not self.db._ids:
            return []

        docs = [self.db._docs[did] for did in self.db._ids]
        N = len(docs)
        doc_embs = self.db._matrix  # (N, dim) row-normalised

        # Stage 1: semantic pre-filter
        q_n = np.asarray(query_emb, dtype=np.float32)
        q_n = q_n / (np.linalg.norm(q_n) + 1e-9)
        N_pre = min(N, max(top_k * 4, 40))
        if doc_embs.ndim == 2 and doc_embs.shape[1] == q_n.shape[0]:
            omega = (doc_embs @ q_n + 1.0) / 2.0
        else:
            omega = np.full(N, 0.5, dtype=np.float32)
        pre_idx = np.argsort(-omega)[:N_pre]
        pre_docs = [docs[i] for i in pre_idx]
        pre_omega = omega[pre_idx]

        # Stage 2: typed AND-filter
        typed_goals = [g for g in sub_goals if not isinstance(g, SemanticSubGoal)]
        if typed_goals:
            pass_mask = [
                _passes_typed_filter(d, sub_goals, sg_embeddings)
                for d in pre_docs
            ]
        else:
            pass_mask = [True] * len(pre_docs)

        # Stage 3: cosine re-rank with backfill
        pass_idx    = [i for i, ok in enumerate(pass_mask) if ok]
        nonpass_idx = [i for i, ok in enumerate(pass_mask) if not ok]

        ordered_pass    = sorted(pass_idx,    key=lambda i: -pre_omega[i])
        ordered_nonpass = sorted(nonpass_idx, key=lambda i: -pre_omega[i])

        chosen = ordered_pass[:top_k]
        if len(chosen) < top_k:
            chosen += ordered_nonpass[: top_k - len(chosen)]

        return [(pre_docs[i], float(pre_omega[i])) for i in chosen]

    def retrieve(self, query: str, top_k: int = 10) -> list[tuple[Document, float]]:
        """Pure dense retrieval — scores are raw cosine ∈ [-1, 1] (not normalized to [0,1]).

        Note: retrieve_for_subgoals() returns scores normalized to [0,1] via
        (cosine + 1) / 2.  This method returns the raw db.search() scores
        which are in [-1, 1].  Callers that need consistent scoring should use
        retrieve_for_subgoals() instead.
        """
        q = self.encoder.encode([query])[0]
        return self.db.search(np.asarray(q, dtype=np.float32), top_k=top_k)

    def retrieve_with_seed(
        self, query: str, seed_ids: list[str], top_k: int = 10
    ) -> list[tuple[Document, float]]:
        seen: set[str] = set()
        out: list[tuple[Document, float]] = []
        for sid in seed_ids:
            doc = self.db.get(sid)
            if doc is not None and sid not in seen:
                out.append((doc, 1.0))
                seen.add(sid)
            if len(out) >= top_k:
                return out
        q = self.encoder.encode([query])[0]
        for d, s in self.db.search(np.asarray(q, dtype=np.float32), top_k=top_k):
            if d.doc_id in seen:
                continue
            out.append((d, s))
            seen.add(d.doc_id)
            if len(out) >= top_k:
                break
        return out
