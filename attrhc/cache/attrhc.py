"""AttrHC: three-state attribute-aware cache lookup (PDF slide 12-13).

States:
    LOOKUP_ALL     — sub-goals fully covered; can answer from cache directly
    LOOKUP_PARTIAL — some covered; surface evidence + uncovered residual sub-goals
    LOOKUP_NONE    — nothing useful; defer to full RAG

The pipeline:
    decomposition Q' -> active types T -> plan-index candidate gen
        -> typed-similarity gating (per-type cosine threshold)
            -> per-(C, g_i) coverage matrix
                -> cost-scaled greedy set cover S over G
                    -> if Cover(S) == G : ALL
                       elif Cover(S) ⊃ ∅ : PARTIAL (return S, residual)
                       else            : NONE
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from rapidfuzz import fuzz as _rfuzz

from ..decompose.schema import (
    AttrType,
    Decomposition,
    EntitySubGoal,
    GeoSubGoal,
    NumericSubGoal,
    SemanticSubGoal,
    SubGoal,
    TimeSubGoal,
)
from .entry import AttrPayload, AttributeBucket, CacheEntry
from .plan_index import PlanIndex
from .skyline.maintainer import SkylineMaintainer
from .skyline.linear import BoundaryTracker, LinearSkylineMaintainer
from .skyline.typed_skyline import compute_phi, compute_omega, _jaccard_interval, _parse_iso_to_ts
from .batch_merge import greedy_batch_merge, compute_covers
from .eviction import evict_to_capacity

log = logging.getLogger(__name__)


_FUZZY_ENTITY_THRESHOLD = 90  # rapidfuzz WRatio threshold for entity string matching


def _normalize_entity(value: str) -> str:
    """Canonical form for entity matching: lowercase, strip punctuation."""
    return re.sub(r"[^\w\s]", "", value.lower()).strip()


def _entity_fuzzy_match(query_text: str, cache_texts: list[str]) -> bool:
    """Return True if query_text fuzzy-matches any of cache_texts (WRatio >= threshold).

    Handles case differences ("William Bradford" vs "william bradford"),
    article variants ("A corporation" vs "corporation"), and minor typos.
    """
    q = query_text.lower()
    return any(_rfuzz.WRatio(q, t.lower()) >= _FUZZY_ENTITY_THRESHOLD for t in cache_texts)


class LookupState(str, Enum):
    ALL = "all"
    PARTIAL = "partial"
    NONE = "none"


@dataclass
class LookupResult:
    state: LookupState
    chosen_entries: list[CacheEntry] = field(default_factory=list)
    covered_goal_idx: set[int] = field(default_factory=set)
    residual_goals: list[SubGoal] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)
    answer: str | None = None  # populated only when state == ALL
    debug: dict = field(default_factory=dict)


@dataclass
class BatchLookupResult:
    """Result for one query in a batch lookup."""
    query_idx: int
    chosen_entries: list = field(default_factory=list)
    covered_pairs: set = field(default_factory=set)
    uncovered_subgoal_idxs: list = field(default_factory=list)


class AttrHC:
    def __init__(
        self,
        max_capacity: int = 1000,
        sim_threshold: float = 0.8,
        decay_lambda: float = 1e-4,
        ewma_beta: float = 0.3,
        evidence_norm: float = 50.0,
        ref: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0),
        # Linear skyline parameters (used when skyline_mode="linear")
        skyline_mode: str = "pareto",
        eviction_min_recency: float = 0.05,
        hit_norm: float = 10.0,
        fusion: str = "geometric",
        min_serve_confidence: float = 0.0,
        # v2 lookup_batch parameters
        theta_tau: float = 0.5,
        theta_omega: float = 0.7,
        score_plateau_bins: int = 10,
        eviction_alpha: float = 0.3,
        numeric_scale: float = 1.0,
    ) -> None:
        self.max_capacity = max_capacity
        self.sim_threshold = sim_threshold
        self.ewma_beta = ewma_beta
        self.skyline_mode = skyline_mode
        self.fusion = fusion
        self.min_serve_confidence = min_serve_confidence
        self._theta_tau = theta_tau
        self._theta_omega = theta_omega
        self._score_plateau_bins = score_plateau_bins
        self._eviction_alpha = eviction_alpha
        self._numeric_scale = numeric_scale
        self.entries: dict[str, CacheEntry] = {}
        self.index = PlanIndex()

        if skyline_mode == "linear":
            self.maintainer: SkylineMaintainer | LinearSkylineMaintainer = LinearSkylineMaintainer(
                max_size=max_capacity,
                decay_lambda=decay_lambda,
                eviction_floor=eviction_min_recency,
                evidence_norm=evidence_norm,
                hit_norm=hit_norm,
                fusion=fusion,
            )
        else:
            self.maintainer = SkylineMaintainer(
                max_size=max_capacity,
                ref=ref,
                decay_lambda=decay_lambda,
                evidence_norm=evidence_norm,
            )

        # Running mean of query embeddings — used by task_phi for semantic centrality.
        # Maintained incrementally: _centroid_sum / _centroid_count = mean.
        self._centroid_sum: np.ndarray | None = None
        self._centroid_count: int = 0
        # Running centroids for answer embeddings and attribute keyword embeddings.
        self._answer_centroid_sum: np.ndarray | None = None
        self._answer_centroid_count: int = 0
        self._kw_centroid_sum: np.ndarray | None = None
        self._kw_centroid_count: int = 0
        # Running distribution of attribute types seen in incoming queries.
        self._attr_dist_sum: np.ndarray | None = None
        self._attr_dist_count: int = 0
        # Thread lock for concurrent write-back.
        self._lock = threading.Lock()

    # --------------- mutators -----------------------------------------------

    def _query_centroid(self) -> np.ndarray | None:
        """Return current centroid of all cached query embeddings, or None."""
        if self._centroid_count == 0 or self._centroid_sum is None:
            return None
        return self._centroid_sum / self._centroid_count

    def _answer_centroid(self) -> np.ndarray | None:
        if self._answer_centroid_count == 0 or self._answer_centroid_sum is None:
            return None
        return self._answer_centroid_sum / self._answer_centroid_count

    def _kw_centroid(self) -> np.ndarray | None:
        if self._kw_centroid_count == 0 or self._kw_centroid_sum is None:
            return None
        return self._kw_centroid_sum / self._kw_centroid_count

    def _global_attr_dist(self) -> np.ndarray | None:
        if self._attr_dist_count == 0 or self._attr_dist_sum is None:
            return None
        return self._attr_dist_sum / self._attr_dist_count

    def insert(self, entry: CacheEntry) -> None:
        with self._lock:
            # Update query centroid (existing)
            if self._centroid_sum is None:
                self._centroid_sum = entry.query_embedding.astype(np.float64).copy()
            else:
                self._centroid_sum = self._centroid_sum + entry.query_embedding.astype(np.float64)
            self._centroid_count += 1

            # Update answer centroid
            if entry.answer_embedding is not None:
                a_emb = entry.answer_embedding.astype(np.float64)
                if self._answer_centroid_sum is None:
                    self._answer_centroid_sum = a_emb.copy()
                else:
                    self._answer_centroid_sum = self._answer_centroid_sum + a_emb
                self._answer_centroid_count += 1

            # Update keyword centroid (text-space embeddings only; specialized
            # encoders like TimeEncoder/NumericEncoder produce low-dim vectors
            # in incompatible spaces, so filter to ≥64-dim to stay in text space)
            kw_parts = [
                p.embedding
                for bk in entry.buckets.values()
                for p in bk.payloads
                if p.embedding is not None and p.embedding.ndim == 1 and p.embedding.size >= 64
            ]
            if kw_parts:
                kw_emb = np.mean(np.stack(kw_parts), axis=0).astype(np.float64)
                if self._kw_centroid_sum is None:
                    self._kw_centroid_sum = kw_emb.copy()
                else:
                    self._kw_centroid_sum = self._kw_centroid_sum + kw_emb
                self._kw_centroid_count += 1

            self.entries[entry.entry_id] = entry
            self.index.add(entry)
            # Update O(d) boundary tracker for linear mode.
            if self.skyline_mode == "linear" and isinstance(self.maintainer, LinearSkylineMaintainer):
                phi = entry.task_phi(
                    centroid=self._query_centroid(),
                    answer_centroid=self._answer_centroid(),
                    kw_centroid=self._kw_centroid(),
                    global_attr_dist=self._global_attr_dist(),
                    hit_norm=self.maintainer.hit_norm,
                    evidence_norm=self.maintainer.evidence_norm,
                ).astype(np.float64)
                self.maintainer._tracker.update(entry.entry_id, phi)
            if len(self.entries) > self.max_capacity:
                self._dropout()

    def update_feedback(self, entry_id: str, evaluator_signal: float) -> None:
        e = self.entries.get(entry_id)
        if e is None:
            return
        e.update_confidence(evaluator_signal, beta=self.ewma_beta)
        e.touch()

    def _dropout(self) -> None:
        if self.skyline_mode == "v2":
            to_remove = evict_to_capacity(
                self.entries, self.max_capacity, alpha=self._eviction_alpha
            )
            for eid in to_remove:
                self.index.remove(self.entries[eid])
                del self.entries[eid]
            return
        if self.skyline_mode == "linear":
            kept = self.maintainer.maybe_dropout(
                list(self.entries.values()),
                centroid=self._query_centroid(),
                answer_centroid=self._answer_centroid(),
                kw_centroid=self._kw_centroid(),
                global_attr_dist=self._global_attr_dist(),
            )
        else:
            kept = self.maintainer.maybe_dropout(list(self.entries.values()))
        kept_ids = {e.entry_id for e in kept}
        for eid in list(self.entries.keys()):
            if eid not in kept_ids:
                self.index.remove(self.entries[eid])
                del self.entries[eid]
        # Rebuild tracker after dropout — evicted entries may have been boundary extremes.
        if self.skyline_mode == "linear" and isinstance(self.maintainer, LinearSkylineMaintainer):
            surviving = list(self.entries.values())
            if surviving:
                features = self.maintainer._task_phi_matrix(
                    surviving,
                    self._query_centroid(),
                    self._answer_centroid(),
                    self._kw_centroid(),
                    self._global_attr_dist(),
                )
                self.maintainer._tracker.rebuild(features, [e.entry_id for e in surviving])
            else:
                self.maintainer._tracker = BoundaryTracker(d=4)

    # --------------- lookup -------------------------------------------------

    def lookup(
        self,
        decomp: Decomposition,
        sub_goal_embeddings: dict[int, np.ndarray] | None = None,
    ) -> LookupResult:
        """Resolve a decomposed query against the cache.

        sub_goal_embeddings maps sub-goal index -> the type-specific embedding
        vector produced by the appropriate encoder. For pure entity sub-goals
        we expect text embeddings; for time/numeric/geo we expect their
        respective vectors.
        """
        sub_goals = list(decomp.sub_goals)
        # Track incoming query attribute distribution for α_attr computation.
        _TYPE_ORDER = [AttrType.ENTITY, AttrType.TIME, AttrType.NUMERIC, AttrType.GEO, AttrType.CATEGORY]
        active = decomp.active_types
        if active:
            vec = np.array([1.0 if t in active else 0.0 for t in _TYPE_ORDER], dtype=np.float64)
            n = vec.sum()
            if n > 0:
                normalized = vec / n
                with self._lock:
                    if self._attr_dist_sum is None:
                        self._attr_dist_sum = normalized.copy()
                    else:
                        self._attr_dist_sum = self._attr_dist_sum + normalized
                    self._attr_dist_count += 1
        if not sub_goals:
            return LookupResult(state=LookupState.NONE)

        active_types = list(decomp.active_types)
        cand_ids = self.index.candidates_for_types(active_types)
        if not cand_ids:
            return LookupResult(state=LookupState.NONE, residual_goals=sub_goals)
        cands = [self.entries[i] for i in cand_ids if i in self.entries]
        if self.min_serve_confidence > 0.0:
            cands = [c for c in cands if c.confidence >= self.min_serve_confidence]
        if not cands:
            return LookupResult(state=LookupState.NONE, residual_goals=sub_goals)

        # Rank candidates by their worst-case attribute match (min_phi) so the
        # best all-round entry is tried first.
        scored_cands: list[tuple[float, CacheEntry]] = []
        for c in cands:
            phis = [
                compute_phi(sg.type, c, sg, numeric_scale=self._numeric_scale)
                for sg in sub_goals
            ]
            scored_cands.append((min(phis), c))
        scored_cands.sort(key=lambda x: -x[0])
        sorted_cands = [c for _, c in scored_cands]

        # Build binary coverage matrix after re-ordering.
        coverage = self._coverage_matrix(sorted_cands, sub_goals, sub_goal_embeddings or {})

        # Accept only a single entry that covers ALL sub-goals simultaneously.
        # Allowing multiple entries to cover different sub-goals would fuse answers
        # from different contexts, reproducing the attribute-mismatch errors that
        # set-cover-based lookup was meant to prevent.
        for i, c in enumerate(sorted_cands):
            if coverage[i].all():
                c.touch()
                return LookupResult(
                    state=LookupState.ALL,
                    chosen_entries=[c],
                    covered_goal_idx=set(range(len(sub_goals))),
                    residual_goals=[],
                    evidence_ids=list(c.evidence_ids),
                    answer=self._fuse_answer([c]),
                )

        return LookupResult(state=LookupState.NONE, residual_goals=sub_goals)

    def soft_lookup(
        self,
        decomp: Decomposition,
        query_emb: np.ndarray,
        *,
        top_k: int = 3,
        min_score: float = 0.15,
        exclude_ids: set[str] | None = None,
    ) -> list[tuple["CacheEntry", float]]:
        """Soft retrieval for memory context injection.

        Scores every cache entry by max_phi(sub-goals) × omega(query) without
        hard thresholds. Returns top-k entries above min_score, sorted by score
        descending. Intended as a read-only adjunct to strict lookup(): results
        are passed to the LLM as historical context hints, not used for cache
        hit state decisions.

        Args:
            decomp:      decomposed query (sub-goals used for phi computation)
            query_emb:   encoded query vector (used for omega computation)
            top_k:       maximum entries to return (default 3)
            min_score:   floor for max_phi × omega (default 0.15, ~cosine 0.3
                         with phi 0.5 — catches related but not identical queries)
            exclude_ids: entry IDs already selected by strict lookup(); skipped
                         here to avoid duplicating context in the prompt
        """
        from .skyline.typed_skyline import compute_phi, compute_omega

        all_entries = list(self.entries.values())
        if not all_entries:
            return []
        exclude = exclude_ids or set()

        scored: list[tuple[CacheEntry, float]] = []
        for e in all_entries:
            if e.entry_id in exclude:
                continue
            if self.min_serve_confidence > 0.0 and e.confidence < self.min_serve_confidence:
                continue

            # phi = max across all sub-goals; captures best-matching dimension
            max_phi = 0.0
            for sg in decomp.sub_goals:
                phi = compute_phi(sg.type, e, sg, numeric_scale=self._numeric_scale)
                if phi > max_phi:
                    max_phi = phi

            omega = compute_omega(e, query_emb, B=self._score_plateau_bins)
            score = max_phi * omega
            if score >= min_score:
                scored.append((e, score))

        scored.sort(key=lambda x: -x[1])
        return scored[:top_k]

    def get_cache_candidates(
        self,
        sub_goals: list,
        query_emb: np.ndarray,
        top_k: int = 20,
    ) -> list:
        """Retrieve top-k cache entries ranked by min_phi×omega as CandidateItems.

        Uses the plan index to narrow to entries with relevant attribute types,
        then ranks by min_phi × omega:
          - min_phi = min over all sub-goals of compute_phi(sg.type, entry, sg)
          - omega   = semantic relevance of entry to query

        Using min (bottleneck) rather than max ensures that an entry ranks high
        only when ALL active attribute dimensions match well.  A strong entity
        match cannot compensate for a poor temporal or numeric match, which
        mirrors the finding that cosine similarity is blind to attribute-level
        differences.
        """
        from ..retrieval.set_cover import CandidateItem

        if not self.entries:
            return []

        active_types = list({sg.type for sg in sub_goals})
        cand_ids = self.index.candidates_for_types(active_types)
        if cand_ids:
            cands = [self.entries[i] for i in cand_ids if i in self.entries]
        else:
            cands = list(self.entries.values())

        if self.min_serve_confidence > 0.0:
            cands = [c for c in cands if c.confidence >= self.min_serve_confidence]

        if not cands:
            return []

        scored = []
        for c in cands:
            if sub_goals:
                min_phi = min(
                    compute_phi(sg.type, c, sg, numeric_scale=self._numeric_scale)
                    for sg in sub_goals
                )
            else:
                min_phi = 0.5
            omega_val = compute_omega(c, query_emb, B=self._score_plateau_bins)
            scored.append((c, min_phi * omega_val))
        scored.sort(key=lambda x: -x[1])

        return [
            CandidateItem(
                source="cache",
                doc_ids=list(e.evidence_ids),
                _entry=e,
            )
            for e, _ in scored[:top_k]
        ]

    def lookup_batch(
        self,
        decomps,
        query_embeddings,
        *,
        theta_tau=None,
        theta_omega=None,
        score_plateau_bins=None,
    ):
        """Batch lookup using typed skyline retrieval + greedy set-cover merge."""
        _theta_tau = theta_tau if theta_tau is not None else self._theta_tau
        _theta_omega = theta_omega if theta_omega is not None else self._theta_omega
        _B = score_plateau_bins if score_plateau_bins is not None else self._score_plateau_bins

        all_entries = list(self.entries.values())
        if not all_entries:
            return [
                BatchLookupResult(
                    query_idx=j,
                    uncovered_subgoal_idxs=list(range(len(decomps[j].sub_goals))),
                )
                for j in range(len(decomps))
            ]

        # Build all (j, k) pairs
        all_pairs = set()
        subgoal_map = {}
        for j, decomp in enumerate(decomps):
            for k, sg in enumerate(decomp.sub_goals):
                all_pairs.add((j, k))
                subgoal_map[(j, k)] = sg

        # Pre-compute phi and omega scores
        phi_cache = {}
        omega_cache = {}

        for e in all_entries:
            for (j, k), sg in subgoal_map.items():
                phi_cache[(e.entry_id, j, k)] = compute_phi(
                    sg.type, e, sg, numeric_scale=self._numeric_scale
                )
            for j, q_emb in enumerate(query_embeddings):
                omega_cache[(e.entry_id, j)] = compute_omega(e, q_emb, B=_B)

        def phi_fn(entry, j, k):
            return phi_cache.get((entry.entry_id, j, k), 0.0)

        def omega_fn(entry, j):
            return omega_cache.get((entry.entry_id, j), 0.0)

        # Greedy batch merge
        chosen = greedy_batch_merge(
            all_entries,
            all_pairs,
            phi_fn=phi_fn,
            omega_fn=omega_fn,
            theta_tau=_theta_tau,
            theta_omega=_theta_omega,
        )

        # Determine coverage per chosen entry
        chosen_covers = {}
        for e in chosen:
            chosen_covers[e.entry_id] = compute_covers(
                e, all_pairs, phi_fn, omega_fn,
                theta_tau=_theta_tau, theta_omega=_theta_omega,
            )

        # Aggregate per-query results
        results = []
        for j, decomp in enumerate(decomps):
            covered = set()
            used_entries = []
            for e in chosen:
                pair_coverage = {p for p in chosen_covers.get(e.entry_id, set()) if p[0] == j}
                if pair_coverage:
                    covered |= pair_coverage
                    used_entries.append(e)
                    e.touch()

            covered_k = {k for (jj, k) in covered if jj == j}
            uncovered_k = [k for k in range(len(decomp.sub_goals)) if k not in covered_k]

            results.append(BatchLookupResult(
                query_idx=j,
                chosen_entries=used_entries,
                covered_pairs=covered,
                uncovered_subgoal_idxs=uncovered_k,
            ))

        return results

    def lookup_three_signal(
        self,
        sub_goals: list,
        query_emb: np.ndarray,
        *,
        hit_threshold: float = 0.87,
        w_omega: float = 0.70,
        w_attr: float = 0.15,
        w_pres: float = 0.15,
    ) -> "LookupResult":
        """Three-signal cache lookup: weighted average of ω, φ_attr, φ_pres.

        score = w_omega×ω + w_attr×φ_attr + w_pres×φ_pres  ∈ [0, 1]

          ω       — cosine(entry.query_embedding, query_emb), plateau-binned to [0,1]
          φ_attr  — fraction of sub-goal types that the entry has attribute buckets for
          φ_pres  — fraction of key terms from sub-goals that appear in entry.query text

        The weights sum to 1.0 and w_omega < hit_threshold by design, so semantic
        similarity alone (ω) cannot trigger a cache hit regardless of its value.

        Returns LookupState.ALL (with cached answer) if the top-scoring entry meets
        hit_threshold; otherwise LookupState.NONE.

        API note (v2): signature changed from (hit_threshold, alpha) to
        (hit_threshold, w_omega, w_attr, w_pres) to make each weight explicit.
        The scoring formula changed from ω + α(φ_attr + φ_pres) (range 0–1.3) to
        a proper weighted sum (range 0–1.0); callers must re-tune thresholds.
        """
        from ..retrieval.skyline_retriever import _key_terms

        if not self.entries:
            return LookupResult(state=LookupState.NONE, residual_goals=list(sub_goals))

        q_n = np.asarray(query_emb, dtype=np.float32)
        q_n = q_n / (np.linalg.norm(q_n) + 1e-9)
        terms = _key_terms(sub_goals)
        B = self._score_plateau_bins

        scored: list[tuple[CacheEntry, float]] = []
        for entry in self.entries.values():
            # ω: semantic relevance (plateau-binned cosine)
            eq = entry.query_embedding
            eq_n = eq / (np.linalg.norm(eq) + 1e-9)
            raw_cos = float(np.dot(eq_n, q_n))
            omega = round(((raw_cos + 1.0) / 2.0) * B) / B

            # φ_attr: fraction of sub-goal types that entry has attribute buckets for
            if sub_goals:
                covered = 0
                for g in sub_goals:
                    if isinstance(g, EntitySubGoal):
                        bk = entry.buckets.get(AttrType.ENTITY)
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
                phi_attr = covered / len(sub_goals)
            else:
                phi_attr = 1.0

            # φ_pres: fraction of key terms that appear in the stored query text
            if terms:
                entry_q_lower = entry.query.lower()
                phi_pres = sum(1 for t in terms if t in entry_q_lower) / len(terms)
            else:
                phi_pres = 1.0

            total = w_omega * omega + w_attr * phi_attr + w_pres * phi_pres
            scored.append((entry, total))

        scored.sort(key=lambda x: -x[1])
        best_entry, best_score = scored[0]

        if best_score >= hit_threshold:
            best_entry.touch()
            return LookupResult(
                state=LookupState.ALL,
                chosen_entries=[best_entry],
                covered_goal_idx=set(range(len(sub_goals))),
                residual_goals=[],
                evidence_ids=list(best_entry.evidence_ids),
                answer=best_entry.answer,
            )
        return LookupResult(state=LookupState.NONE, residual_goals=list(sub_goals))

    def _passes_hard_gate(
        self,
        entry: CacheEntry,
        sub_goals: list[SubGoal],
    ) -> bool:
        """Return True iff entry passes the attribute hard gate for all typed sub-goals.

        SemanticSubGoal: always passes (no hard constraint).
        EntitySubGoal / GeoSubGoal: fuzzy string match (rapidfuzz WRatio >= 90) against
            AttrPayload.raw_text, case-insensitive.  Handles article variants ("A
            corporation" vs "corporation") and capitalisation differences ("william
            bradford" vs "William Bradford").
        Empty bucket (entry has no entity/geo constraint): FAIL — a query that requires
            an entity match cannot be satisfied by an entry with no entity information.
            Generic entries (questions without named entities) must not absorb
            entity-specific queries.
        Legacy entries with bucket but empty raw_text: skip the gate (pass-through).
        TimeSubGoal / NumericSubGoal: delegate to _covers_subgoal (numeric comparison).
        """
        for g in sub_goals:
            if isinstance(g, SemanticSubGoal):
                continue
            if isinstance(g, EntitySubGoal):
                bucket = entry.buckets.get(g.type) or entry.buckets.get(AttrType.ENTITY)
                if not bucket or not bucket.payloads:
                    return False  # query requires entity match; entry has none → fail
                texts = [p.raw_text for p in bucket.payloads if p.raw_text]
                if not texts:  # legacy entry without raw_text: skip gate
                    continue
                if not _entity_fuzzy_match(g.value or "", texts):
                    return False
            elif isinstance(g, GeoSubGoal):
                if not g.name:
                    continue  # coordinate-only geo: pass to Tier 2
                bucket = entry.buckets.get(AttrType.GEO)
                if not bucket or not bucket.payloads:
                    return False  # query requires geo match; entry has none → fail
                texts = [p.raw_text for p in bucket.payloads if p.raw_text]
                if not texts:
                    continue
                if not _entity_fuzzy_match(g.name, texts):
                    return False
            else:
                # TimeSubGoal / NumericSubGoal: numerical comparison
                if not self._covers_subgoal(entry, g, goal_emb=None):
                    return False
        return True

    def lookup_two_tier(
        self,
        sub_goals: list[SubGoal],
        query_emb: np.ndarray,
        *,
        omega_threshold: float = 0.70,
    ) -> "LookupResult":
        """Two-tier cache lookup: attribute hard gate then cosine soft match.

        Tier 1 (hard gate): filter entries that attribute-match every typed
            sub-goal. EntitySubGoal uses exact normalized string match on
            AttrPayload.raw_text; Time/Numeric reuse existing interval/proximity
            logic; SemanticSubGoal always passes.
        Tier 2 (soft match): within passing candidates, select best by
            plateau-binned cosine. Return LookupState.ALL if binned ω ≥
            omega_threshold, else NONE.

        Decouples the accuracy-efficiency tradeoff: accuracy is owned
        entirely by Tier 1 (threshold-independent), efficiency by Tier 2
        (omega_threshold, tunable without affecting FP rate).

        Note on omega_threshold: the comparison is against the plateau-binned
        ω = round(((cos+1)/2) * B) / B  (B = score_plateau_bins, default 10).
        A threshold of 0.70 fires when raw cosine ≥ ~0.35 (binned to 0.7).
        For stricter semantic matching use 0.80 (raw cosine ≥ ~0.55).
        """
        if not self.entries:
            return LookupResult(state=LookupState.NONE, residual_goals=list(sub_goals))

        # Tier 1: attribute hard gate
        candidates = [
            e for e in self.entries.values()
            if self._passes_hard_gate(e, sub_goals)
        ]
        if not candidates:
            return LookupResult(state=LookupState.NONE, residual_goals=list(sub_goals))

        # Tier 2: cosine soft match within candidates
        q_n = np.asarray(query_emb, dtype=np.float32)
        q_n = q_n / (np.linalg.norm(q_n) + 1e-9)
        B = self._score_plateau_bins

        best_entry: CacheEntry | None = None
        best_omega = -1.0
        for entry in candidates:
            e_n = entry.query_embedding / (np.linalg.norm(entry.query_embedding) + 1e-9)
            raw_cos = float(np.dot(e_n, q_n))
            omega = round(((raw_cos + 1.0) / 2.0) * B) / B
            if omega > best_omega:
                best_omega, best_entry = omega, entry

        if best_omega >= omega_threshold and best_entry is not None:
            best_entry.touch()
            return LookupResult(
                state=LookupState.ALL,
                chosen_entries=[best_entry],
                covered_goal_idx=set(range(len(sub_goals))),
                residual_goals=[],
                evidence_ids=list(best_entry.evidence_ids),
                answer=best_entry.answer,
            )
        return LookupResult(state=LookupState.NONE, residual_goals=list(sub_goals))

    # --------------- internals ----------------------------------------------

    def _coverage_matrix(
        self,
        cands: list[CacheEntry],
        sub_goals: list[SubGoal],
        sg_emb: dict[int, np.ndarray],
    ) -> np.ndarray:
        n, m = len(cands), len(sub_goals)
        M = np.zeros((n, m), dtype=bool)
        for i, c in enumerate(cands):
            for j, g in enumerate(sub_goals):
                M[i, j] = self._covers_subgoal(c, g, sg_emb.get(j))
        return M

    def _covers_subgoal(
        self,
        entry: CacheEntry,
        goal: SubGoal,
        goal_emb: np.ndarray | None,
    ) -> bool:
        # SemanticSubGoal matches against the entry's query_embedding directly —
        # no bucket needed; the stored query embedding IS the semantic representation.
        if isinstance(goal, SemanticSubGoal):
            if goal_emb is None:
                return False
            return self._cosine_entry_query(entry, goal_emb, threshold=self.sim_threshold)

        t = goal.type
        bucket = entry.buckets.get(t)
        if bucket is None or not bucket.payloads:
            # CATEGORY may also live in the ENTITY bucket
            if t == AttrType.CATEGORY:
                bucket = entry.buckets.get(AttrType.ENTITY)
                if bucket is None or not bucket.payloads:
                    return False
            else:
                return False
        # type-specific match logic
        if isinstance(goal, EntitySubGoal):
            return self._match_text(bucket, goal_emb, goal.value)
        if isinstance(goal, TimeSubGoal):
            return self._match_time(bucket, goal)
        if isinstance(goal, NumericSubGoal):
            return self._match_numeric(bucket, goal, self._numeric_scale)
        if isinstance(goal, GeoSubGoal):
            return self._match_vec(bucket, goal_emb, threshold=0.85)
        # raw / unknown: allow text-match
        return self._match_text(bucket, goal_emb, getattr(goal, "description", ""))

    def _match_text(self, bucket, goal_emb: np.ndarray | None, fallback: str) -> bool:
        if goal_emb is None:
            # fallback: substring on raw text payloads
            f = (fallback or "").lower().strip()
            if not f:
                return False
            for p in bucket.payloads:
                if f in (p.raw_text or str(p.value)).lower():
                    return True
            return False
        return self._cosine_any(bucket, goal_emb, threshold=self.sim_threshold)

    def _match_vec(self, bucket, goal_emb: np.ndarray | None, threshold: float) -> bool:
        if goal_emb is None:
            return False
        return self._cosine_any(bucket, goal_emb, threshold=threshold)

    @staticmethod
    def _cosine_entry_query(entry: "CacheEntry", q: np.ndarray, threshold: float) -> bool:
        """Semantic coverage: cosine(entry.query_embedding, q) >= threshold."""
        eq = entry.query_embedding
        if eq is None or eq.size == 0:
            return False
        q = np.asarray(q, dtype=np.float32)
        if q.shape != eq.shape:
            return False
        qn = q / (np.linalg.norm(q) + 1e-9)
        eqn = eq / (np.linalg.norm(eq) + 1e-9)
        return float(np.dot(qn, eqn)) >= threshold

    @staticmethod
    def _cosine_any(bucket, q: np.ndarray, threshold: float) -> bool:
        M = bucket.matrix()
        if M.size == 0:
            return False
        q = np.asarray(q, dtype=np.float32)
        if q.shape[-1] != M.shape[1]:
            return False
        qn = q / (np.linalg.norm(q) + 1e-9)
        Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
        sims = Mn @ qn
        return bool(np.max(sims) >= threshold)

    @staticmethod
    def _match_time(bucket: "AttributeBucket", goal: "TimeSubGoal") -> bool:
        """Time interval matching: Jaccard ≥ 0.5 for range goals, containment for point goals."""
        t0 = _parse_iso_to_ts(goal.start)
        t1 = _parse_iso_to_ts(goal.end)
        if t0 is None and t1 is None:
            return False
        if t0 is None:
            t0 = t1
        if t1 is None:
            t1 = t0
        point_goal = (t0 == t1)
        for p in bucket.payloads:
            if not isinstance(p.value, (tuple, list)) or len(p.value) < 2:
                continue
            # p.value stores Unix timestamps as floats (via add_attribute);
            # fall back to ISO parsing only when direct float conversion fails.
            try:
                ps, pe = float(p.value[0]), float(p.value[1])
            except (TypeError, ValueError):
                ps = _parse_iso_to_ts(str(p.value[0]))
                pe = _parse_iso_to_ts(str(p.value[1]))
                if ps is None:
                    ps = pe
                if pe is None:
                    pe = ps
                if ps is None:
                    continue
            if point_goal:
                # Point goal: check if the cached interval contains the target timestamp
                if float(ps) <= float(t0) <= float(pe):
                    return True
            else:
                if _jaccard_interval(float(ps), float(pe), float(t0), float(t1)) >= 0.5:
                    return True
        return False

    @staticmethod
    def _match_numeric(bucket: "AttributeBucket", goal: "NumericSubGoal", scale: float = 1.0) -> bool:
        """Proximity 1/(1+|Δ|/scale) between cache payload value and goal value.

        Threshold 0.5: equivalent to |Δ| <= scale in native units.
        """
        try:
            goal_val = float(goal.value)
        except (TypeError, ValueError):
            return False
        for p in bucket.payloads:
            try:
                entry_val = float(p.value)
            except (TypeError, ValueError):
                continue
            if 1.0 / (1.0 + abs(goal_val - entry_val) / max(scale, 1e-9)) >= 0.5:
                return True
        return False

    @staticmethod
    def _fuse_answer(entries: list[CacheEntry]) -> str:
        if not entries:
            return ""
        if len(entries) == 1:
            return entries[0].answer
        return " ; ".join(e.answer for e in entries if e.answer)
