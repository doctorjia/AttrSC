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
import threading
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from ..decompose.schema import (
    AttrType,
    Decomposition,
    EntitySubGoal,
    GeoSubGoal,
    NumericSubGoal,
    SubGoal,
    TimeSubGoal,
)
from .entry import AttrPayload, CacheEntry
from .plan_index import PlanIndex
from .set_cover import set_cover_greedy
from .skyline.maintainer import SkylineMaintainer
from .skyline.linear import BoundaryTracker, LinearSkylineMaintainer

log = logging.getLogger(__name__)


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
    ) -> None:
        self.max_capacity = max_capacity
        self.sim_threshold = sim_threshold
        self.ewma_beta = ewma_beta
        self.skyline_mode = skyline_mode
        self.fusion = fusion
        self.min_serve_confidence = min_serve_confidence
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

        # build coverage matrix [n_cands x n_goals] of booleans
        coverage = self._coverage_matrix(cands, sub_goals, sub_goal_embeddings or {})

        # run set cover by row-indexed lookup
        def covers(c: CacheEntry, gid: int) -> bool:
            ci = id_to_row[c.entry_id]
            return bool(coverage[ci, gid])

        id_to_row = {c.entry_id: i for i, c in enumerate(cands)}
        # P0 optimization: prefer entries with higher diversity_score
        # Diversity score encourages selection of entries that cover multiple attribute types
        def cost_fn(c: CacheEntry) -> float:
            base_cost = max(1e-3, 1.0 - c.confidence) + 1e-3
            diversity_bonus = (1.0 - c.attr_coverage.diversity_score) * 0.1
            return base_cost + diversity_bonus

        chosen, covered = set_cover_greedy(
            cands,
            list(range(len(sub_goals))),
            coverage_fn=covers,
            cost_fn=cost_fn,
        )

        if not covered:
            return LookupResult(state=LookupState.NONE, residual_goals=sub_goals)

        residual = [g for i, g in enumerate(sub_goals) if i not in covered]
        evidence: list[str] = []
        seen_ev: set[str] = set()
        for c in chosen:
            for ev in c.evidence_ids:
                if ev not in seen_ev:
                    seen_ev.add(ev)
                    evidence.append(ev)

        if len(covered) == len(sub_goals):
            answer = self._fuse_answer(chosen)
            for c in chosen:
                c.touch()
            return LookupResult(
                state=LookupState.ALL,
                chosen_entries=chosen,
                covered_goal_idx=covered,
                residual_goals=[],
                evidence_ids=evidence,
                answer=answer,
            )
        for c in chosen:
            c.touch()
        return LookupResult(
            state=LookupState.PARTIAL,
            chosen_entries=chosen,
            covered_goal_idx=covered,
            residual_goals=residual,
            evidence_ids=evidence,
            answer=None,
        )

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
            return self._match_vec(bucket, goal_emb, threshold=0.85)
        if isinstance(goal, NumericSubGoal):
            return self._match_vec(bucket, goal_emb, threshold=0.85)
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
    def _fuse_answer(entries: list[CacheEntry]) -> str:
        if not entries:
            return ""
        if len(entries) == 1:
            return entries[0].answer
        return " ; ".join(e.answer for e in entries if e.answer)
