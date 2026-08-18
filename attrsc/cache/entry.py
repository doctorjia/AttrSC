"""Cache entry data structures (PDF slide 15).

A CacheEntry C stores:
- attribute buckets keyed by AttrType (entity/category/time/numeric/geo) plus a
  raw textual bucket for unparsed sub-goals
- optional opaque provenance identifiers supplied by the caller
- the textual answer / response a_C
- the 4-dim static feature vector phi(C) = (r, c, b, e):
    r = recency (exp decay over time since last hit)
    c = confidence (EWMA-updated by evaluator feedback)
    b = breadth (#distinct attribute types covered, normalized)
    e = provenance richness (#opaque source identifiers, log-normalized)

Note: `evidence_ids` is preserved for backwards compat but always [] in this
pipeline (no retrieval).
"""

from __future__ import annotations

import math
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..decompose.schema import AttrType


@dataclass
class AttrPayload:
    """One concrete attribute value attached to a cache entry."""

    value: Any
    embedding: np.ndarray  # type-specific vector (text/time/numeric/geo)
    raw_text: str = ""

    def __post_init__(self) -> None:
        if self.embedding is not None:
            self.embedding = np.asarray(self.embedding, dtype=np.float32)


@dataclass
class AttributeBucket:
    """Per-type collection of attribute payloads attached to one cache entry."""

    attr_type: AttrType
    payloads: list[AttrPayload] = field(default_factory=list)

    def add(self, payload: AttrPayload) -> None:
        self.payloads.append(payload)

    def matrix(self) -> np.ndarray:
        if not self.payloads:
            return np.zeros((0, 0), dtype=np.float32)
        return np.stack([p.embedding for p in self.payloads])


@dataclass
class CacheEntry:
    """Single cached query-response record with typed attributes."""

    query: str
    answer: str
    query_embedding: np.ndarray
    buckets: dict[AttrType, AttributeBucket] = field(default_factory=dict)
    # evidence_ids is preserved for backwards compat but always [] in this
    # pipeline (no retrieval). RAG-derived ids are no longer populated.
    evidence_ids: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    last_hit_at: float = field(default_factory=time.time)
    hit_count: int = 0
    confidence: float = 0.7  # EWMA-updated; seed value
    answer_embedding: np.ndarray | None = None  # encoded answer text; set at write-back
    # v7-main redesign: priority hint for eviction.
    # 'original' = a user-injected warmup query (high priority, evict last)
    # 'derived' = paraphrase / hard_neg / LLM-generated (low priority, evict first)
    # Default 'derived' is conservative — a derivation that *wasn't* explicitly
    # marked gets no eviction privilege.
    priority: str = "derived"
    # v2 fields for per-type φ computation
    time_ranges: list[tuple[float, float]] = field(default_factory=list)  # Unix ts pairs
    numeric_vals: list[float] = field(default_factory=list)  # raw numeric values
    answer_token_len: int = 0  # for Set-Cover cost
    # v2: lemmatized content tokens (NOUN/PROPN/VERB/ADJ minus stopwords).
    # Used by hard gate's noun-overlap Jaccard check to compare warmup vs
    # test query when typed-attribute extraction is sparse.  Independent
    # of sub_goals — kept here as a flat set for O(1) lookup.
    content_tokens: set[str] = field(default_factory=set)
    entry_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    # online eviction statistics — updated by lookup_two_tier()
    tier2_exposure_count: int = 0   # times this entry passed Tier 1 and entered Tier 2
    tier2_cos_sum: float = 0.0      # cumulative Tier-2 cosine score across exposures
    # per-entry adaptive learner state (PerEntryOnlineLearner)
    learner_observations: list = field(default_factory=list)  # list[(features, label)]
    learner_coefs: tuple | None = None   # fitted (γ1, γ2, β, n) or None
    learner_pending: int = 0             # observations since last refit
    # v5 query-level metadata (set at warmup inject time via _build_attrsc_entry)
    query_op: str = "lookup"          # detect_query_op() result
    predicate: str = ""               # extract_predicate() result
    has_deictic: bool = False         # has_deictic_time() result
    polar_tokens: frozenset = field(default_factory=frozenset)  # extract_polar_tokens()
    answer_head: str = ""             # extract_answer_head() result

    def __post_init__(self) -> None:
        self.query_embedding = np.asarray(self.query_embedding, dtype=np.float32)
        if self.answer_embedding is not None:
            self.answer_embedding = np.asarray(self.answer_embedding, dtype=np.float32)

    def add_attribute(self, attr_type: AttrType, payload: AttrPayload) -> None:
        bucket = self.buckets.setdefault(attr_type, AttributeBucket(attr_type=attr_type))
        bucket.add(payload)

    def types_covered(self) -> set[AttrType]:
        return {t for t, b in self.buckets.items() if b.payloads}

    def _attr_dist(self) -> np.ndarray:
        """5-dim normalized attribute-type distribution vector.

        Order: [entity, time, numeric, geo, category].
        Returns zero vector when no attributes are set.
        """
        type_order = [AttrType.ENTITY, AttrType.TIME, AttrType.NUMERIC, AttrType.GEO, AttrType.CATEGORY]
        vec = np.array(
            [float(bool(self.buckets.get(t) and self.buckets[t].payloads)) for t in type_order],
            dtype=np.float64,
        )
        n = vec.sum()
        return vec / n if n > 1e-9 else vec

    def touch(self) -> None:
        self.last_hit_at = time.time()
        self.hit_count += 1

    def update_confidence(self, signal: float, beta: float = 0.3) -> None:
        signal = float(max(0.0, min(1.0, signal)))
        self.confidence = (1.0 - beta) * self.confidence + beta * signal

    def recency(self, *, now: float | None = None, decay_lambda: float = 1e-4) -> float:
        """Hit-weighted recency: r = exp(-λ · age / (1 + log(1 + hit_count))).

        Entries with more hits decay slower, analogous to LRU-K.
        With hit_count=0 this reduces to plain exp(-λ·age).
        """
        now = time.time() if now is None else now
        dt = max(0.0, now - self.last_hit_at)
        effective_dt = dt / (1.0 + math.log1p(self.hit_count))
        return math.exp(-decay_lambda * effective_dt)

    def phi(
        self,
        *,
        now: float | None = None,
        decay_lambda: float = 1e-4,
        evidence_norm: float = 50.0,
        n_types: int = 5,
    ) -> np.ndarray:
        """4-dim static feature vector phi(C) = (r, c, b, e), each in [0,1].

        Higher is better in every dimension (Pareto-maximization sense).
        """
        now = time.time() if now is None else now
        # r: recency
        dt = max(0.0, now - self.last_hit_at)
        r = math.exp(-decay_lambda * dt)
        # c: confidence (already in [0,1])
        c = float(max(0.0, min(1.0, self.confidence)))
        # b: breadth — number of distinct attribute types covered, normalized
        n_cov = sum(1 for bk in self.buckets.values() if bk.payloads)
        b = n_cov / max(1, n_types)
        # e: opaque provenance richness — log(1+n_ids) / log(1+evidence_norm)
        e = math.log1p(len(self.evidence_ids)) / max(1e-9, math.log1p(evidence_norm))
        e = min(1.0, e)
        return np.array([r, c, b, e], dtype=np.float32)
