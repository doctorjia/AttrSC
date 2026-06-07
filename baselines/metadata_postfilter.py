"""Metadata-postfilter baseline (EXP-N2).

Standard pipeline: dense top-K → exact metadata filter on typed attributes.
This is the most "type-aware" of the three obvious baselines: retrieves
top-N by cosine, then hard-filters docs whose typed attribute fields don't
match the query's typed sub-goals.

Reference: LangChain's "Self-querying retriever" with a manual filter step.

Comparison target: how much does the typed-attribute hard-gate in AttrHC
help over a "retrieve-then-filter" pipeline that has the SAME information
(typed sub-goals) but applies it as a post-hoc filter rather than as
retrieval-time guidance.
"""
from __future__ import annotations

import logging
import re
import time
from typing import TYPE_CHECKING

import numpy as np

from attrhc.decompose.schema import (
    EntitySubGoal,
    GeoSubGoal,
    NumericSubGoal,
    SemanticSubGoal,
    SubGoal,
    TimeSubGoal,
)

if TYPE_CHECKING:
    from attrhc.llm.base import LLMBackend
    from attrhc.retrieval.content_db import ContentDB

log = logging.getLogger(__name__)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower().strip())


def _doc_matches_subgoal(doc, g: SubGoal) -> bool:
    """Return True if doc's typed-attribute fields match the sub-goal."""
    if isinstance(g, EntitySubGoal):
        val = _norm(str(g.value or ""))
        if not val:
            return True  # empty entity → no constraint
        for name in doc.entity_names:
            if val in _norm(name) or _norm(name) in val:
                return True
        return False
    if isinstance(g, GeoSubGoal):
        name = _norm(g.name or "")
        if not name:
            return True
        for gn in doc.geo_names:
            if name in _norm(gn) or _norm(gn) in name:
                return True
        return False
    if isinstance(g, TimeSubGoal):
        from attrhc.retrieval.skyline_retriever import _parse_iso_to_ts
        sg_start = _parse_iso_to_ts(g.start)
        sg_end = _parse_iso_to_ts(g.end) or sg_start
        if sg_start is None:
            return True
        if not doc.time_ranges:
            # Doc has no time metadata → can't verify the time match → reject
            return False
        for d_start, d_end in doc.time_ranges:
            if max(sg_start, d_start) <= min(sg_end or sg_start, d_end):
                return True
        return False
    if isinstance(g, NumericSubGoal):
        if g.value is None:
            return True
        target = float(g.value)
        tol = max(0.05 * abs(target), 1e-6)
        return any(abs(float(v) - target) <= tol for v in doc.numeric_vals)
    if isinstance(g, SemanticSubGoal):
        return True  # semantic sub-goals always pass post-filter
    return True


class MetadataPostfilterRetriever:
    """Retrieve top-N by dense cosine, then filter by typed-attribute match.

    If filtering leaves < top_k docs, fall back to unfiltered top-k (graceful).
    Tracks `n_fallbacks` so the ablation report can see how often the
    filter degenerated to plain dense (high = filter not actually filtering).
    """

    def __init__(self, db: "ContentDB", encoder, top_k: int = 8, prefilter_k: int = 40):
        self.db = db
        self.encoder = encoder
        self.top_k = top_k
        self.prefilter_k = prefilter_k
        self.n_fallbacks = 0  # times the postfilter rejected everything → unfiltered returned

    def retrieve(self, query: str, sub_goals: list[SubGoal], top_k: int | None = None):
        """Retrieve docs for `query`, filtered by typed-attribute match against `sub_goals`.

        If no docs match the filter, returns the unfiltered top-k (graceful fallback).
        """
        top_k = top_k or self.top_k
        if not self.db._docs or not sub_goals:
            return self.db.search(self._embed(query), top_k=top_k)

        # Stage 1: dense top-N
        q_emb = self._embed(query)
        candidates = self.db.search(q_emb, top_k=self.prefilter_k)
        if not candidates:
            return []

        # Stage 2: filter by typed attributes
        filtered = []
        for doc, score in candidates:
            if all(_doc_matches_subgoal(doc, g) for g in sub_goals):
                filtered.append((doc, score))
        if not filtered:
            # Graceful fallback: no docs match the filter → return unfiltered top-k
            self.n_fallbacks += 1
            return candidates[:top_k]
        return filtered[:top_k]

    def _embed(self, query: str) -> np.ndarray:
        if hasattr(self.encoder, "encode"):
            emb = self.encoder.encode([query])[0]
        else:
            emb = self.encoder.encode(query)
        return np.asarray(emb, dtype=np.float32)
