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
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .online_learner import PerEntryOnlineLearner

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


# ── Phase 2: answer-content coverage helpers ────────────────────────────────

_YEAR_TEXT_RE = re.compile(r"\b(?:1[0-9]{3}|2[0-9]{3})\b")

# Common GPE / NORP abbreviations → canonical expansions. Used by the
# `_answer_covers_test_subgoals` geo / entity check to recognise
# abbreviation-style answers ("she is from the US" answering a query
# asking about "the united states").
_ABBREVIATION_EXPANSIONS: dict[str, str] = {
    "us": "united states",
    "usa": "united states",
    "u.s.a": "united states",
    "u.s": "united states",
    "uk": "united kingdom",
    "u.k": "united kingdom",
    "uae": "united arab emirates",
    "eu": "european union",
    "nyc": "new york",
    "la": "los angeles",
    "sf": "san francisco",
    "dc": "washington",
    "ua": "ukraine",
}


def _text_contains_year(text: str) -> bool:
    """True if text contains a 4-digit year (1000-2999)."""
    return bool(text and _YEAR_TEXT_RE.search(text))


def _numeric_variants(value: float) -> list[str]:
    """Generate plausible string representations of a numeric goal value.

    Used by `_answer_covers_test_subgoals` to handle different number
    formats in cached answers (e.g., "5" vs "5.0" vs "5,000,000").
    """
    out: list[str] = []
    try:
        if value == int(value):
            iv = int(value)
            out.append(str(iv))
            out.append(f"{iv:,}")  # comma-grouped
        else:
            out.append(str(value))
            out.append(f"{value:.2f}")
            out.append(f"{value:.4f}".rstrip("0").rstrip("."))
    except (TypeError, ValueError, OverflowError):
        pass
    return out


def _fuzzy_match(query: str, candidate: str) -> bool:
    """Loose entity match: rapidfuzz partial_ratio ≥ 80.

    Catches "swift" matching "taylor swift", "uconn" matching "uconn huskies".
    """
    return bool(query and candidate) and _rfuzz.partial_ratio(query, candidate) >= 80


def _abbreviation_expansion(token: str) -> str | None:
    """If `token` is a known abbreviation, return its canonical expansion.

    Used by the geo / entity check to expand short forms like "US" →
    "united states" before doing word-level matching.
    """
    return _ABBREVIATION_EXPANSIONS.get(token.lower().rstrip("."))


def _word_boundary_match(needle: str, haystack: str) -> bool:
    """True if `needle` appears in `haystack` surrounded by non-alphanumeric
    boundaries (or at start/end of haystack).

    Prevents false positives like "0" matching "1980" or "1" matching
    "1989" — these are substring matches but not "word" matches.

    Case-insensitive (entity matching is case-insensitive throughout the
    hard gate).
    """
    if not needle or not haystack:
        return False
    return bool(re.search(
        r"(?<![A-Za-z0-9])" + re.escape(needle) + r"(?![A-Za-z0-9])",
        haystack, flags=re.IGNORECASE,
    ))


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
        # Optional PerEntryOnlineLearner — notified on eviction.
        self._learner = None

    def register_learner(self, learner: "PerEntryOnlineLearner") -> None:
        """Attach a PerEntryOnlineLearner so evicted entries are cleaned up."""
        self._learner = learner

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
            kept = self.maintainer.maybe_dropout(
                list(self.entries.values()),
                centroid=self._query_centroid(),
            )
        kept_ids = {e.entry_id for e in kept}
        for eid in list(self.entries.keys()):
            if eid not in kept_ids:
                self.index.remove(self.entries[eid])
                del self.entries[eid]
                if self._learner is not None:
                    self._learner.evict(eid)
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
    ) -> bool:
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
        """
        # Collect entity and geo goals once
        entity_goals = [g for g in sub_goals if isinstance(g, EntitySubGoal)]
        geo_goals    = [g for g in sub_goals
                        if isinstance(g, GeoSubGoal) and g.name]

        # ── Entity OR-check ──────────────────────────────────────────────────
        if entity_goals:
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

        # ── Geo OR-check ─────────────────────────────────────────────────────
        if geo_goals:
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

        # ── Time / Numeric: individual AND checks (softened) ─────────────────
        # If the entry has NO bucket for this sub-goal type (i.e. the warmup
        # query did not contain a time/numeric mention), we cannot verify
        # compatibility — defer to Tier 2 cosine. This prevents false rejects
        # on paraphrases that introduce or remove a typed constraint that the
        # warmup query did not carry.
        for g in sub_goals:
            if isinstance(g, (EntitySubGoal, GeoSubGoal, SemanticSubGoal)):
                continue
            t = getattr(g, "type", None)
            bucket = entry.buckets.get(t) if t is not None else None
            if bucket is None or not bucket.payloads:
                continue  # entry has no bucket for this type — defer to cosine
            if not self._covers_subgoal(entry, g, goal_emb=None):
                return False

        # ── Answer-content coverage (Phase 2) ─────────────────────────────────
        # The bucket checks above verify that the entry's typed *buckets* are
        # compatible with the test query's sub-goals. They do NOT verify that
        # the *cached answer text* contains a typed value the test query is
        # asking for. Example failure mode (a 25% residual FP class in v2):
        #   warmup  : "what is taylor swift?"        → cached "taylor swift"
        #   test    : "which year did taylor swift   release her first album?"
        #   entity  : taylor (matches entry bucket)  → entity check passes
        #   time    : test asks for year, but entry has no time bucket
        #             → softened check skips (existing logic)
        #   cosine  : 0.87 → HIT
        #   result  : returns "taylor swift"  → F1=0.33 FP
        # The answer-coverage check below rejects because the test asks for
        # a year, but the cached answer "taylor swift" has no year in it.
        if not self._answer_covers_test_subgoals(entry, sub_goals):
            return False

        return True

    @staticmethod
    @staticmethod
    def _answer_covers_test_subgoals(
        entry: "CacheEntry",
        sub_goals: list,
    ) -> bool:
        """Phase 2 hard-gate check: does the cached answer content cover
        each of the test query's typed sub-goals?

        Returns True (pass) when:
          - the entry has no `answer_signature` (legacy / not yet computed
            → Phase 3 lazy-compute fires, then re-checked)
          - the answer has no typed content (e.g. "I don't know") → nothing
            to check, so the entry is treated as a fallback candidate
          - all sub-goals are covered (see rules below)

        Returns False (reject) when ANY test sub-goal's expected value-type
        is absent from the cached answer's typed signature:

          * `TimeSubGoal`     → answer must contain a year (regex / NER
                                years) OR have year-like text in
                                `text_lower`
          * `NumericSubGoal`  → answer must contain a number near the
                                goal's value (in `numbers` or as a
                                substring of `text_lower`)
          * `EntitySubGoal`   → answer's `text_lower` (or `entities`)
                                must contain the goal's value (loose
                                substring / fuzzy match)
          * `GeoSubGoal`       → same as EntitySubGoal
          * `SemanticSubGoal` → no check (passes)
        """
        sig = entry.answer_signature
        # Phase 3 lazy backfill: if a legacy entry (created before
        # Phase 2) has no signature, compute it from the cached answer
        # and memoise on the entry. After this point, `sig` is always
        # non-None for any entry that has been touched by the lookup
        # path at least once.
        if sig is None:
            from .answer_signature import extract_answer_signature
            sig = extract_answer_signature(entry.answer)
            entry.answer_signature = sig
        if not sig.has_content:
            # Empty answer (e.g. "I don't know") — nothing to check;
            # defer to cosine. Graceful-degradation path.
            return True

        for g in sub_goals:
            if isinstance(g, (TimeSubGoal,)):
                # Test asks for a date. The cached answer must contain a
                # year (signature.years) or year-like text.
                # Check both `start` and `end` since either may carry the
                # year info (e.g., TimeSubGoal(start=None, end="2020")).
                g_start = getattr(g, "start", None)
                g_end = getattr(g, "end", None)
                goal_asks_for_year = (
                    getattr(g, "granularity", None) == "year"
                    or (g_start and len(str(g_start)) >= 4)
                    or (g_end and len(str(g_end)) >= 4)
                )
                if goal_asks_for_year:
                    if not sig.years and not _text_contains_year(sig.text_lower):
                        return False

            elif isinstance(g, (NumericSubGoal,)):
                # Test asks for a number. The cached answer must contain
                # that number (or a string form) in its numbers list or
                # as a substring of text_lower.
                # IMPORTANT: use word-boundary matching to avoid false
                # positives like "0" matching "1980", "1990", "2000"
                # and "1" matching any 4-digit year containing 1.
                try:
                    goal_val = float(g.value)
                except (TypeError, ValueError):
                    continue  # not a parseable number → can't check
                if goal_val in sig.numbers:
                    continue
                # Try fuzzy forms: integer, comma-grouped, decimal
                found = False
                for variant in _numeric_variants(goal_val):
                    if variant in sig.numbers:
                        found = True
                        break
                    # Word-boundary check in text_lower
                    if _word_boundary_match(variant, sig.text_lower):
                        found = True
                        break
                if not found:
                    return False

            elif isinstance(g, (EntitySubGoal, GeoSubGoal)):
                # Test asks for entity/geo X. The cached answer should
                # mention X (substring in text_lower, or fuzzy match
                # against sig.entities or sig.geo_names for GeoSubGoal).
                target = (getattr(g, "value", None) or getattr(g, "name", None) or "").lower()
                if not target:
                    continue
                if target in sig.text_lower:
                    continue
                # Build the candidate list: entity mentions for EntitySubGoal,
                # entity + geo mentions for GeoSubGoal (geo buckets are
                # often NER-tagged as GPE/LOC, not ORG/PERSON).
                candidates = list(sig.entities)
                if isinstance(g, GeoSubGoal):
                    candidates.extend(sig.geo_names)
                # Loose match: target as a substring of any candidate
                if any(target in c for c in candidates):
                    continue
                # Reverse: candidate as a substring of target
                if any(c in target for c in candidates):
                    continue
                # Word-level match. Handles two cases:
                #   1. "us" (cached) vs "united states" (target) — abbreviation:
                #      candidate is short, target has the expansion.
                #      Algorithm: expand "us" → "united" "states", then
                #      check if those are in the target.
                #   2. "swift" (target) vs "taylor swift" (cached) — partial:
                #      target word is a prefix of candidate.
                target_words = set(target.split())
                if target_words:
                    # Build per-candidate "expanded word sets" by looking
                    # up abbreviations for each candidate word.
                    word_match = False
                    for cand in candidates:
                        cand_words = cand.split()
                        # Expand abbreviations in candidate
                        cand_expanded: set[str] = set()
                        for w in cand_words:
                            exp = _abbreviation_expansion(w)
                            if exp:
                                cand_expanded.update(exp.split())
                        # Expand abbreviations in target
                        target_expanded: set[str] = set(target_words)
                        for w in target_words:
                            exp = _abbreviation_expansion(w)
                            if exp:
                                target_expanded.update(exp.split())
                        # Check 1: any target word in any candidate word
                        # (handles "swift" target ↔ "taylor swift" cached)
                        if any(
                            tw in cand_words or tw in cand
                            for tw in target_expanded
                        ):
                            word_match = True
                            break
                        # Check 2: any candidate word in target words,
                        # OR any expanded candidate word in target words
                        # (handles "us" cached ↔ "united states" target)
                        all_cand_words = set(cand_words) | cand_expanded
                        if any(
                            cw in target_expanded
                            for cw in all_cand_words
                        ):
                            word_match = True
                            break
                    if word_match:
                        continue
                # Fuzzy: rapidfuzz partial_ratio ≥ 80
                if any(
                    _fuzzy_match(target, c) for c in candidates
                ):
                    continue
                return False

            elif isinstance(g, SemanticSubGoal):
                # Semantic-only sub-goals don't constrain answer content
                continue

        return True

    def lookup_two_tier(
        self,
        sub_goals: list[SubGoal],
        query_emb: np.ndarray,
        *,
        cosine_threshold: float = 0.85,
    ) -> "LookupResult":
        """Two-tier cache lookup: attribute hard gate then cosine soft match.

        Tier 1 (hard gate): filter entries that attribute-match typed sub-goals
            using OR semantics — at least one entity/geo sub-goal must match
            the entry's bucket (if the bucket exists).  SemanticSubGoal always
            passes; Time/Numeric use individual interval/proximity checks.
        Tier 2 (soft match): within passing candidates, pick the entry with the
            highest raw cosine similarity.  Return LookupState.ALL if best
            cosine ≥ cosine_threshold, else NONE.

        cosine_threshold: raw cosine threshold in [-1, 1] (default 0.85).
            This is compared directly against the dot product of unit-normalised
            query and entry embeddings — no binning or offset transformation.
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
                if _jaccard_interval(float(ps), float(pe), float(t0), float(t1)) >= 0.5:
                    return True
                # Paraphrase fallback: cached is a year/month point, goal is
                # a range covering it. Containment check (not Jaccard) avoids
                # rejecting when the cached representation stored "2023" as
                # a point while the goal stored it as [2023-01-01, 2024-01-01].
                if ps == pe and (t1 - t0) > 86400:
                    if float(t0) <= float(ps) <= float(t1):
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
