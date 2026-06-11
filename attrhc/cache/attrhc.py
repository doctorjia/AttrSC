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
        ref: tuple[float, ...] = (0.0, 0.0, 0.0),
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
        elif skyline_mode == "lru":
            from .skyline.lru_fifo import RecencyWeightedSkylineMaintainer
            self.maintainer = RecencyWeightedSkylineMaintainer(
                max_size=max_capacity, decay_lambda=decay_lambda,
            )
        elif skyline_mode == "fifo":
            from .skyline.lru_fifo import FIFOSkylineMaintainer
            self.maintainer = FIFOSkylineMaintainer(max_size=max_capacity)
        else:
            self.maintainer = SkylineMaintainer(
                max_size=max_capacity,
                ref=ref,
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
        # EXP-N4: insert-path wall-clock timing buffer. Populated only when
        # `_measure_insert_timing` is set via `enable_insert_timing()`. The
        # buffer is appended to inside `insert()`; call `clear_insert_timing()`
        # to reset and `get_insert_timings()` to read back a copy.
        self._insert_timings_ms: list[float] = []
        self._measure_insert_timing: bool = False

    # EXP-N4: turn on/off per-insert wall-clock timing collection.
    def enable_insert_timing(self) -> None:
        self._measure_insert_timing = True

    def clear_insert_timing(self) -> None:
        self._insert_timings_ms = []

    def get_insert_timings(self) -> list[float]:
        return list(self._insert_timings_ms)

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
        # EXP-N4: optional wall-clock timing of full insert path
        # (centroid updates + index.add + conditional _dropout).
        # Caller is expected to wrap the loop with time.perf_counter() if
        # they want per-call timing; this field is for callers that prefer
        # to read it back after the loop.
        import time as _time
        _t0 = _time.perf_counter() if getattr(self, "_measure_insert_timing", False) else 0.0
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
        if _t0:
            self._insert_timings_ms.append((_time.perf_counter() - _t0) * 1000.0)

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
            kept = self.maintainer.maybe_dropout(
                list(self.entries.values()),
                centroid=self._query_centroid(),
            )
        kept_ids = {e.entry_id for e in kept}
        for eid in list(self.entries.keys()):
            if eid not in kept_ids:
                self.index.remove(self.entries[eid])
                del self.entries[eid]
                # Learner observations follow the entry, so eviction is a no-op
                # for the learner (entry.learner_observations dies with the entry).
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

    def _compute_phi_attr_score(
        self,
        entry: CacheEntry,
        sub_goals: list[SubGoal],
    ) -> float:
        """Continuous phi_attr score ∈ [0,1] for a Tier-1-passing entry.

        Aggregation is per-type with OR semantics within entity/geo groups,
        and AND semantics across types (min over type-level scores):

          Entity goals : max fuzzy WRatio across all entity goals & payloads
          Geo goals    : max fuzzy WRatio across all geo goals & payloads
          Time goals   : max overlap; point-time uses containment (not Jaccard)
          Numeric goals: max proximity 1/(1+|Δ|/scale)

        Semantic sub-goals are skipped (no structural constraint).
        Returns min over per-type scores; 0.5 when no typed constraints.

        The OR-within-type semantics mirrors _passes_hard_gate: if the query
        mentions multiple entities and the entry matches ONE of them, the entity
        type contributes its best score rather than penalising unmatched extras.
        """
        # ── Entity goals: per-type max (OR semantics) ────────────────────────
        entity_goals = [g for g in sub_goals if isinstance(g, EntitySubGoal)]
        geo_goals    = [g for g in sub_goals if isinstance(g, GeoSubGoal) and g.name]
        type_scores: list[float] = []

        if entity_goals:
            entity_max = 0.0
            has_entity_bucket = False
            for g in entity_goals:
                bucket = entry.buckets.get(g.type) or entry.buckets.get(AttrType.ENTITY)
                if not bucket or not bucket.payloads:
                    continue
                texts = [p.raw_text for p in bucket.payloads if p.raw_text]
                if not texts:
                    continue
                has_entity_bucket = True
                q = (g.value or "").lower()
                score = max(_rfuzz.WRatio(q, t.lower()) for t in texts) / 100.0
                entity_max = max(entity_max, score)
            if has_entity_bucket:
                type_scores.append(entity_max)
            else:
                type_scores.append(0.0)

        if geo_goals:
            geo_max = 0.0
            has_geo_bucket = False
            for g in geo_goals:
                bucket = entry.buckets.get(AttrType.GEO)
                if not bucket or not bucket.payloads:
                    continue
                texts = [p.raw_text for p in bucket.payloads if p.raw_text]
                if not texts:
                    continue
                has_geo_bucket = True
                score = max(_rfuzz.WRatio(g.name.lower(), t.lower()) for t in texts) / 100.0
                geo_max = max(geo_max, score)
            if has_geo_bucket:
                type_scores.append(geo_max)
            else:
                type_scores.append(0.0)

        # ── Time goals: point-time containment + Jaccard ─────────────────────
        for g in sub_goals:
            if not isinstance(g, TimeSubGoal):
                continue
            t0 = _parse_iso_to_ts(g.start)
            t1 = _parse_iso_to_ts(g.end)
            if t0 is None and t1 is None:
                continue
            if t0 is None:
                t0 = t1
            if t1 is None:
                t1 = t0
            bucket = entry.buckets.get(AttrType.TIME)
            if not bucket or not bucket.payloads:
                type_scores.append(0.0)
                continue
            point_goal = (t0 == t1)
            best = 0.0
            for p in bucket.payloads:
                try:
                    ps, pe = float(p.value[0]), float(p.value[1])
                    if point_goal:
                        # point-in-time: containment → score 1.0 if contained, else 0
                        best = max(best, 1.0 if ps <= t0 <= pe else 0.0)
                    else:
                        best = max(best, _jaccard_interval(ps, pe, float(t0), float(t1)))
                except Exception:
                    pass
            type_scores.append(best)

        # ── Numeric goals ─────────────────────────────────────────────────────
        for g in sub_goals:
            if not isinstance(g, NumericSubGoal):
                continue
            bucket = entry.buckets.get(AttrType.NUMERIC)
            if not bucket or not bucket.payloads:
                type_scores.append(0.0)
                continue
            try:
                goal_val = float(g.value)
            except (TypeError, ValueError):
                continue
            best = 0.0
            for p in bucket.payloads:
                try:
                    ev = float(p.value)
                    prox = 1.0 / (1.0 + abs(goal_val - ev) / max(self._numeric_scale, 1e-9))
                    best = max(best, prox)
                except (TypeError, ValueError):
                    pass
            type_scores.append(best)

        if not type_scores:
            return 0.5  # no typed constraints: neutral
        return min(type_scores)

    def _passes_hard_gate(
        self,
        entry: CacheEntry,
        sub_goals: list[SubGoal],
        *,
        test_content_tokens: set[str] | None = None,
        noun_overlap_threshold: float = 0.25,
        enabled_checks: set[str] | None = None,
    ) -> bool:
        """enabled_checks: subset of {'C1.1','C1.2','C1.3','C1.4','C1.5','C1.6'}.
        None (default) = all checks active (normal production behaviour).
        """
        """Return True iff entry passes the attribute hard gate.

        Entity / Geo — OR semantics:
            If the entry has a typed bucket (entity/geo), at least ONE of the
            test query's entity (or geo) sub-goals must fuzzy-match the bucket.
            This tolerates test queries that extract more entities than the
            warmup entry (e.g. warmup=informal keyword, test=formal English
            with extra WORK_OF_ART / GPE entities).
            Empty bucket: SKIP — entry was built from an untyped warmup query;
            Tier 2 cosine decides.

        SemanticSubGoal: always passes.

        Time / Numeric — individual AND semantics (each constraint must hold).

        v2: Noun-overlap Jaccard check (POS-based content tokens).
            Catches hn that matches on a single typed entity (e.g. HOFV)
            but differs on the rest of the topical content (revenue vs
            earnings, stock price vs board members).  Fires AFTER the typed
            sub-goal checks so that, e.g., warmup=typed entity + test=typed
            entity match is gated further by content overlap.
        """
        _all = enabled_checks is None

        # Collect entity and geo goals once
        entity_goals = [g for g in sub_goals if isinstance(g, EntitySubGoal)]
        geo_goals    = [g for g in sub_goals
                        if isinstance(g, GeoSubGoal) and g.name]

        # ── C1.1: Entity OR-check ────────────────────────────────────────────
        if (_all or "C1.1" in enabled_checks) and entity_goals:
            # Gather all raw_text strings from entity/category buckets
            entry_entity_texts: list[str] = []
            for btype in (AttrType.ENTITY, AttrType.CATEGORY):
                b = entry.buckets.get(btype)
                if b and b.payloads:
                    entry_entity_texts.extend(
                        p.raw_text for p in b.payloads if p.raw_text
                    )
            # If spaCy NER, regex, and lookup table all failed for this entry
            # (e.g. lowercase warmup text), attribute compatibility cannot be
            # verified → skip entity check (consistent with geo "no bucket → skip").
            if entry_entity_texts and not any(
                _entity_fuzzy_match(g.value or "", entry_entity_texts)
                for g in entity_goals
            ):
                return False

        # ── C1.2: Geo OR-check ──────────────────────────────────────────────
        if (_all or "C1.2" in enabled_checks) and geo_goals:
            b = entry.buckets.get(AttrType.GEO)
            if b and b.payloads:
                entry_geo_texts = [p.raw_text for p in b.payloads if p.raw_text]
                if entry_geo_texts:
                    if not any(
                        _entity_fuzzy_match(g.name, entry_geo_texts)
                        for g in geo_goals
                    ):
                        return False
            # No geo bucket → skip

        # ── C1.3: Time / Numeric individual AND checks (STRICT, v2) ─────────
        if _all or "C1.3" in enabled_checks:
            for g in sub_goals:
                if isinstance(g, (EntitySubGoal, GeoSubGoal, SemanticSubGoal)):
                    continue
                t = getattr(g, "type", None)
                bucket = entry.buckets.get(t) if t is not None else None
                if bucket is None or not bucket.payloads:
                    return False  # STRICT: reject if warmup has no typed evidence
                if not self._covers_subgoal(entry, g, goal_emb=None):
                    return False

        # ── C1.4: warmup → test type coverage (catch missing-typed hn) ─────
        if _all or "C1.4" in enabled_checks:
            warmup_typed_buckets = {
                t for t, b in entry.buckets.items()
                if t in (AttrType.TIME, AttrType.NUMERIC, AttrType.GEO) and b.payloads
            }
            if warmup_typed_buckets:
                test_typed_types = {
                    g.type for g in sub_goals
                    if isinstance(g, (TimeSubGoal, NumericSubGoal, GeoSubGoal))
                }
                missing_types = warmup_typed_buckets - test_typed_types
                if missing_types:
                    return False

        # ── C1.5: Predicate check ─────────────────────────────────────────────
        # When both the warmup entry and the test query have a non-trivial
        # predicate verb (ROOT dep, not a copula), and those verbs differ and
        # are not WordNet synonyms, the queries ask for different actions →
        # BLOCK.  Fires only when entity goals exist (precision guard: stops
        # predicate check from rejecting entity-free paraphrases).
        # Example: "directed" vs "starred" — same entity, different predicate.
        if (_all or "C1.5" in enabled_checks) and entity_goals:
            query_desc_c15: str = ""
            for g in sub_goals:
                if isinstance(g, SemanticSubGoal):
                    query_desc_c15 = g.description
                    break
            if query_desc_c15:
                from ..decompose.rule_based import extract_predicate
                entry_pred = extract_predicate(entry.query)
                query_pred = extract_predicate(query_desc_c15)
                if entry_pred and query_pred and entry_pred != query_pred:
                    # Only block if they are NOT WordNet synonyms
                    from ..decompose.rule_based import _ensure_wordnet
                    if _ensure_wordnet():
                        try:
                            from nltk.corpus import wordnet as wn
                            e_syns = {
                                lem.name().replace("_", " ")
                                for syn in wn.synsets(entry_pred, pos=wn.VERB)
                                for lem in syn.lemmas()
                            }
                            if query_pred not in e_syns:
                                return False
                        except Exception:
                            pass
                    else:
                        return False

        # ── v2: noun-overlap Jaccard gate (C1.3 coverage) ────────────────────
        # Catches hn where typed sub-goal matching is coincidental (e.g.
        # both warmup and test contain HOFV as a NER entity, but the rest
        # of the topical content differs: "stock price" vs "earnings").
        if (_all or "C1.3" in enabled_checks) and test_content_tokens is not None and entry.content_tokens:
            inter = entry.content_tokens & test_content_tokens
            union = entry.content_tokens | test_content_tokens
            if union:
                ratio = len(inter) / len(union)
                if ratio < noun_overlap_threshold:
                    return False

        # ── Category D: competition-code AND gate ─────────────────────────
        query_desc_d: str = ""
        for g in sub_goals:
            if isinstance(g, SemanticSubGoal):
                query_desc_d = g.description
                break
        if query_desc_d:
            from ..decompose.rule_based import extract_competition_tokens
            entry_comp = extract_competition_tokens(entry.query)
            query_comp = extract_competition_tokens(query_desc_d)
            if entry_comp and query_comp and entry_comp != query_comp:
                return False

        # ── Category E: wh-type gate (wh-type tags only) ──────────────────
        if query_desc_d:
            from ..decompose.rule_based import extract_answer_head
            entry_ah = extract_answer_head(entry.query)
            query_ah = extract_answer_head(query_desc_d)
            if (entry_ah and entry_ah.startswith("__wh_")
                    and query_ah and query_ah.startswith("__wh_")
                    and entry_ah != query_ah):
                return False

        # ── Category F: WordNet antonym gate ──────────────────────────────
        if query_desc_d and entry.content_tokens and test_content_tokens is not None:
            entry_only = entry.content_tokens - test_content_tokens
            query_only = test_content_tokens - entry.content_tokens
            if len(entry_only) == 1 and len(query_only) == 1:
                from ..decompose.rule_based import wordnet_are_antonyms
                e_tok = next(iter(entry_only))
                q_tok = next(iter(query_only))
                if wordnet_are_antonyms(e_tok, q_tok):
                    return False

        # ── C1.6: StructuralSubGoal / query_op incompatibility ────────────────
        # If the entry has a query_op attribute (injected at warmup time) and
        # the test query's op conflicts, block.  Only fires when both sides
        # have a non-LOOKUP op — LOOKUP is the default/unknown class.
        if (_all or "C1.6" in enabled_checks):
            entry_op = getattr(entry, "query_op", None)
            if entry_op and entry_op != "lookup":
                query_desc_c16: str = ""
                for g in sub_goals:
                    if isinstance(g, SemanticSubGoal):
                        query_desc_c16 = g.description
                        break
                if query_desc_c16:
                    from ..decompose.rule_based import detect_query_op
                    test_op = detect_query_op(query_desc_c16)
                    if test_op != "lookup" and test_op != entry_op:
                        return False

        return True

    def lookup_two_tier(
        self,
        sub_goals: list[SubGoal],
        query_emb: np.ndarray,
        *,
        cosine_threshold: float = 0.85,
        test_content_tokens: set[str] | None = None,
        noun_overlap_threshold: float = 0.25,
        enabled_checks: set[str] | None = None,
    ) -> "LookupResult":
        """Two-tier cache lookup: attribute hard gate then cosine soft match.

        Tier 1 (hard gate): filter entries that attribute-match typed sub-goals
            using OR semantics — at least one entity/geo sub-goal must match
            the entry's bucket (if the bucket exists).  SemanticSubGoal always
            passes; Time/Numeric use individual interval/proximity checks.
            v2: noun-overlap Jaccard check on POS-based content tokens
            catches hn where typed sub-goals match coincidentally.
        Tier 2 (soft match): within passing candidates, pick the entry with the
            highest raw cosine similarity.  Return LookupState.ALL if best
            cosine ≥ cosine_threshold, else NONE.

        cosine_threshold: raw cosine threshold in [-1, 1] (default 0.85).
            This is compared directly against the dot product of unit-normalised
            query and entry embeddings — no binning or offset transformation.
        test_content_tokens: lemmatized content tokens from the test query's
            decomposer (POS-based NOUN/PROPN/VERB/ADJ minus stopwords).
            When provided, enables the v2 noun-overlap Jaccard check.
        noun_overlap_threshold: Jaccard floor for noun-overlap gate
            (default 0.25 = "at least 1 of 4 content words shared").
        """
        if not self.entries:
            return LookupResult(state=LookupState.NONE, residual_goals=list(sub_goals))

        # Tier 1: attribute hard gate
        candidates = [
            e for e in self.entries.values()
            if self._passes_hard_gate(
                e, sub_goals,
                test_content_tokens=test_content_tokens,
                noun_overlap_threshold=noun_overlap_threshold,
                enabled_checks=enabled_checks,
            )
        ]
        if not candidates:
            return LookupResult(state=LookupState.NONE, residual_goals=list(sub_goals))

        # Tier 2: raw cosine soft match within candidates
        q_n = np.asarray(query_emb, dtype=np.float32)
        q_n = q_n / (np.linalg.norm(q_n) + 1e-9)

        best_entry: CacheEntry | None = None
        best_cos = -2.0
        for entry in candidates:
            e_n = entry.query_embedding / (np.linalg.norm(entry.query_embedding) + 1e-9)
            cos = float(np.dot(e_n, q_n))
            if cos > best_cos:
                best_cos, best_entry = cos, entry

        if best_cos >= cosine_threshold and best_entry is not None:
            best_entry.touch()
            return LookupResult(
                state=LookupState.ALL,
                chosen_entries=[best_entry],
                covered_goal_idx=set(range(len(sub_goals))),
                residual_goals=[],
                evidence_ids=list(best_entry.evidence_ids),
                answer=best_entry.answer,
                debug={"score": best_cos},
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
        """Time interval matching: Jaccard ≥ 0.5 for range goals, containment for point goals.

        Paraphrase fallback: when the cached payload is a point (year-only,
        e.g. warmup stored ``"2023"`` as ``[2023-01-01, 2023-01-01]``) and
        the goal is a wider range covering that point (e.g. test stored
        ``[2023-01-01, 2024-01-01]``), accept containment in addition to
        the strict Jaccard ≥ 0.5. This recovers paraphrase matches that
        differ only in date-string granularity.
        """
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
                # Range vs range: require Jaccard ≥ 0.5 (substantial overlap).
                # STRICT v2: removed the "paraphrase fallback" that accepted
                # containment (cached point inside query range).  That
                # containment was intended for "2023" vs "[2023-01-01,
                # 2024-01-01]" but it also accepts "last day" inside
                # "previous week" → FP.  Cache the year as a year-range
                # instead if you want it to paraphrase-match.
                if _jaccard_interval(float(ps), float(pe), float(t0), float(t1)) >= 0.5:
                    return True
        return False

    @staticmethod
    def _match_numeric(bucket: "AttributeBucket", goal: "NumericSubGoal", scale: float = 1.0) -> bool:
        """Absolute-difference threshold: |Δ| < scale (STRICT v2).

        Previously used 1/(1+|Δ|/scale) ≥ 0.5, mathematically equivalent
        to |Δ| ≤ scale, but the soft-proximity framing encouraged
        per-cache config that loosens scale to 10/100/1000 to recover
        paraphrases.  The strict v2 form explicitly states the absolute
        threshold semantics — config must pick a unit-appropriate scale
        (e.g. stock price in dollars → scale=1.0).
        """
        try:
            goal_val = float(goal.value)
        except (TypeError, ValueError):
            return False
        eps = max(scale, 1e-9)
        for p in bucket.payloads:
            try:
                entry_val = float(p.value)
            except (TypeError, ValueError):
                continue
            if abs(goal_val - entry_val) < eps:
                return True
        return False

    @staticmethod
    def _fuse_answer(entries: list[CacheEntry]) -> str:
        if not entries:
            return ""
        if len(entries) == 1:
            return entries[0].answer
        return " ; ".join(e.answer for e in entries if e.answer)
