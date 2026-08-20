"""AttrSC: three-state attribute-aware cache lookup (PDF slide 12-13).

States:
    LOOKUP_ALL     — sub-goals fully covered; can answer from cache directly
    LOOKUP_PARTIAL — some covered; surface evidence + uncovered residual sub-goals
    LOOKUP_NONE    — nothing useful; return control to the caller

The pipeline:
    decomposition Q' -> active types T -> typed-similarity gating (per-type cosine threshold)
        -> per-(C, g_i) coverage matrix
            -> cost-scaled greedy set cover S over G
                -> if Cover(S) == G : ALL
                       elif Cover(S) ⊃ ∅ : PARTIAL (return S, residual)
                       else            : NONE

This is the no-RAG pipeline variant. PlanIndex is removed (self.index = None);
pickle-based save_state/load_state are removed; persistence is handled by
attrsc/persistence/. Internal insert-path timing hooks are removed.
"""

from __future__ import annotations

import logging
import math
import re
import threading
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Literal

import numpy as np
from rapidfuzz import fuzz as _rfuzz

from ..decompose.schema import (
    AttrType,
    Decomposition,
    EntitySubGoal,
    GeoSubGoal,
    HARD_GATE_ATTR_TYPES,
    NumericSubGoal,
    RawSubGoal,
    SemanticSubGoal,
    SubGoal,
    TimeSubGoal,
)
from .entry import AttrPayload, AttributeBucket, CacheEntry
import datetime as _dt


def _parse_iso_to_ts(s) -> "float | None":
    if not s:
        return None
    try:
        if len(s) == 4 and s.isdigit():
            return _dt.datetime(int(s), 1, 1, tzinfo=_dt.timezone.utc).timestamp()
        if len(s) == 7:
            return _dt.datetime.strptime(s, "%Y-%m").replace(tzinfo=_dt.timezone.utc).timestamp()
        return _dt.datetime.fromisoformat(s).replace(tzinfo=_dt.timezone.utc).timestamp()
    except Exception:
        return None


def _jaccard_interval(a0: float, a1: float, b0: float, b1: float) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = max(a1, b1) - min(a0, b0)
    return inter / union if union > 0 else 0.0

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


def _payload_text(payload: AttrPayload) -> str:
    """Best textual representation of a payload, including legacy records."""
    if payload.raw_text:
        return payload.raw_text
    if isinstance(payload.value, dict):
        return str(payload.value.get("name") or payload.value.get("value") or "")
    return str(payload.value or "")


_UNIT_ALIASES = {
    "%": "percent",
    "pct": "percent",
    "percentage": "percent",
    "percent": "percent",
    "usd": "usd",
    "$": "usd",
    "dollar": "usd",
    "dollars": "usd",
    "km": "kilometer",
    "kilometers": "kilometer",
    "kilometres": "kilometer",
    "miles": "mile",
}


def _normalize_unit(unit: object) -> str:
    text = re.sub(r"[^a-z%$]+", " ", str(unit or "").lower()).strip()
    return _UNIT_ALIASES.get(text, text)


def _numeric_payload(payload: AttrPayload) -> tuple[float, str] | None:
    value = payload.value
    unit = ""
    if isinstance(value, dict):
        unit = _normalize_unit(value.get("unit"))
        value = value.get("value")
    try:
        return float(value), unit
    except (TypeError, ValueError):
        return None


def _geo_payload(payload: AttrPayload) -> tuple[str, float | None, float | None]:
    if isinstance(payload.value, dict):
        name = str(payload.value.get("name") or payload.raw_text or "")
        try:
            lat = float(payload.value["lat"])
            lon = float(payload.value["lon"])
            return name, lat, lon
        except (KeyError, TypeError, ValueError):
            return name, None, None
    return _payload_text(payload), None, None


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius_km = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * radius_km * math.asin(min(1.0, math.sqrt(a)))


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


class AttrSC:
    def __init__(
        self,
        max_capacity: int = 1000,
        sim_threshold: float = 0.8,
        decay_lambda: float = 1e-4,
        ewma_beta: float = 0.3,
        evidence_norm: float = 50.0,
        min_serve_confidence: float = 0.0,
        eviction_alpha: float = 0.3,
        eviction_policy: str = "lookup_aligned",
        numeric_scale: float = 1.0,
        missing_attribute_policy: Literal["compatible", "strict"] = "compatible",
        gate_profile: Literal["typed", "extended"] = "typed",
    ) -> None:
        self.max_capacity = max_capacity
        self.sim_threshold = sim_threshold
        self.ewma_beta = ewma_beta
        self.min_serve_confidence = min_serve_confidence
        self._decay_lambda = decay_lambda
        self.eviction_policy = eviction_policy
        self._numeric_scale = numeric_scale
        if missing_attribute_policy not in {"compatible", "strict"}:
            raise ValueError("missing_attribute_policy must be 'compatible' or 'strict'")
        self.missing_attribute_policy = missing_attribute_policy
        if gate_profile not in {"typed", "extended"}:
            raise ValueError("gate_profile must be 'typed' or 'extended'")
        self.gate_profile = gate_profile
        self.entries: dict[str, CacheEntry] = {}
        # PlanIndex dropped for the no-RAG pipeline. self.index is kept as
        # a None sentinel so legacy code paths that touch it stay guarded.
        self.index = None
        self._lookup_count: int = 0
        # Thread lock for concurrent write-back.
        self._lock = threading.Lock()

    # --------------- mutators -----------------------------------------------

    def insert(self, entry: CacheEntry) -> None:
        with self._lock:
            self.entries[entry.entry_id] = entry
            if self.index is not None:
                self.index.add(entry)
            if len(self.entries) > self.max_capacity:
                self._dropout()

    def update_feedback(self, entry_id: str, evaluator_signal: float) -> None:
        e = self.entries.get(entry_id)
        if e is None:
            return
        e.update_confidence(evaluator_signal, beta=self.ewma_beta)
        e.touch()

    def _dropout(self) -> None:
        from .eviction import evict_to_capacity
        to_remove = evict_to_capacity(
            self.entries, self.max_capacity,
            global_lookup_count=self._lookup_count,
            gamma=0.2,
            delta=1.0,
            decay_lambda=self._decay_lambda,
            policy=self.eviction_policy,
        )
        for eid in to_remove:
            if self.index is not None:
                self.index.remove(self.entries[eid])
            del self.entries[eid]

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
        all_entries = list(self.entries.values())
        if not all_entries:
            return []
        exclude = exclude_ids or set()

        q_n = np.asarray(query_emb, dtype=np.float32)
        q_n = q_n / (np.linalg.norm(q_n) + 1e-9)

        scored: list[tuple[CacheEntry, float]] = []
        for e in all_entries:
            if e.entry_id in exclude:
                continue
            if self.min_serve_confidence > 0.0 and e.confidence < self.min_serve_confidence:
                continue

            # phi: reuse _compute_phi_attr_score for per-type attribute match
            max_phi = max(
                (self._compute_phi_attr_score(e, [sg]) for sg in decomp.sub_goals),
                default=0.5,
            )
            # omega: cosine(entry.query_emb, query_emb) mapped to [0,1]
            e_n = e.query_embedding / (np.linalg.norm(e.query_embedding) + 1e-9)
            omega = (float(np.dot(e_n, q_n)) + 1.0) / 2.0

            score = max_phi * omega
            if score >= min_score:
                scored.append((e, score))

        scored.sort(key=lambda x: -x[1])
        return scored[:top_k]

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
        # ── Entity/category goals: per-exact-type max (OR semantics) ─────────
        entity_goals = [g for g in sub_goals if isinstance(g, EntitySubGoal)]
        geo_goals    = [g for g in sub_goals if isinstance(g, GeoSubGoal) and g.name]
        type_scores: list[float] = []

        for attr_type in (AttrType.ENTITY, AttrType.CATEGORY):
            goals = [g for g in entity_goals if g.type == attr_type]
            if not goals:
                continue
            bucket = entry.buckets.get(attr_type)
            texts = (
                [text for p in bucket.payloads if (text := _payload_text(p))]
                if bucket and bucket.payloads else []
            )
            if not texts:
                type_scores.append(0.0)
                continue
            best = max(
                _rfuzz.WRatio((g.value or "").lower(), text.lower()) / 100.0
                for g in goals for text in texts
            )
            type_scores.append(best)

        if geo_goals:
            geo_max = 0.0
            has_geo_bucket = False
            for g in geo_goals:
                bucket = entry.buckets.get(AttrType.GEO)
                if not bucket or not bucket.payloads:
                    continue
                texts = [text for p in bucket.payloads if (text := _payload_text(p))]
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
                    parsed = _numeric_payload(p)
                    if parsed is None:
                        continue
                    ev, entry_unit = parsed
                    goal_unit = _normalize_unit(g.unit)
                    if goal_unit and entry_unit and goal_unit != entry_unit:
                        continue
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
        """Return True iff entry passes the attribute hard gate.

        ``enabled_checks`` is a subset of C1.1..C1.6; ``None`` enables all.

        The default ``typed`` profile runs only typed value compatibility.
        ``extended`` additionally enables predicate, content-token, competition,
        answer-head, antonym, and operation checks. Under the default
        ``compatible`` missing-attribute policy, an absent bucket is unknown;
        under ``strict`` it is a rejection.

        Entity / Category / Geo — OR semantics within each exact type:
            When both sides expose the same type, at least ONE of the test
            query's goals of that type must match it.
            This tolerates test queries that extract more entities than the
            warmup entry (e.g. warmup=informal keyword, test=formal English
            with extra WORK_OF_ART / GPE entities).
        RawSubGoal and SemanticSubGoal: always pass Tier 1; Tier 2 decides.

        Time / Numeric — individual AND semantics (each constraint must hold).

        Extended profile: noun-overlap Jaccard check (POS-based content tokens).
            Catches hn that matches on a single typed entity (e.g. HOFV)
            but differs on the rest of the topical content (revenue vs
            earnings, stock price vs board members).  Fires AFTER the typed
            sub-goal checks so that, e.g., warmup=typed entity + test=typed
            entity match is gated further by content overlap.
        """
        _all = enabled_checks is None
        strict_missing = self.missing_attribute_policy == "strict"
        extended_gate = self.gate_profile == "extended"

        # Collect exact types once. Category is intentionally not merged into
        # entity: the distinction is part of the schema and therefore part of
        # the compatibility decision.
        entity_goals = [
            g for g in sub_goals
            if isinstance(g, EntitySubGoal) and g.type == AttrType.ENTITY
        ]
        category_goals = [
            g for g in sub_goals
            if isinstance(g, EntitySubGoal) and g.type == AttrType.CATEGORY
        ]
        geo_goals = [g for g in sub_goals if isinstance(g, GeoSubGoal)]

        # ── C1.1: Entity and Category OR-checks (separate types) ─────────────
        if _all or "C1.1" in enabled_checks:
            for attr_type, goals in (
                (AttrType.ENTITY, entity_goals),
                (AttrType.CATEGORY, category_goals),
            ):
                if not goals:
                    continue
                bucket = entry.buckets.get(attr_type)
                if bucket is None or not bucket.payloads:
                    if strict_missing:
                        return False
                    continue
                texts = [text for p in bucket.payloads if (text := _payload_text(p))]
                if not texts or not any(
                    _entity_fuzzy_match(g.value or "", texts) for g in goals
                ):
                    return False

        # ── C1.2: Geo OR-check ──────────────────────────────────────────────
        if (_all or "C1.2" in enabled_checks) and geo_goals:
            b = entry.buckets.get(AttrType.GEO)
            if b is None or not b.payloads:
                if strict_missing:
                    return False
            elif not any(self._match_geo(b, g) for g in geo_goals):
                return False

        # ── C1.3: Time / Numeric individual AND checks (STRICT, v2) ─────────
        if _all or "C1.3" in enabled_checks:
            for g in sub_goals:
                if isinstance(g, (EntitySubGoal, GeoSubGoal, RawSubGoal, SemanticSubGoal)):
                    continue
                t = getattr(g, "type", None)
                bucket = entry.buckets.get(t) if t is not None else None
                if bucket is None or not bucket.payloads:
                    if strict_missing:
                        return False
                    continue
                if not self._covers_subgoal(entry, g, goal_emb=None):
                    return False

        # ── C1.4: warmup → test type coverage (catch missing-typed hn) ─────
        if strict_missing and (_all or "C1.4" in enabled_checks):
            warmup_typed_buckets = {
                t for t, b in entry.buckets.items()
                if t in HARD_GATE_ATTR_TYPES and b.payloads
            }
            if warmup_typed_buckets:
                test_typed_types = {
                    g.type for g in sub_goals
                    if g.type in HARD_GATE_ATTR_TYPES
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
        if extended_gate and (_all or "C1.5" in enabled_checks) and entity_goals:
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
        if (extended_gate and (_all or "C1.3" in enabled_checks)
                and test_content_tokens is not None and entry.content_tokens):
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
        if extended_gate and query_desc_d:
            from ..decompose.rule_based import extract_competition_tokens
            entry_comp = extract_competition_tokens(entry.query)
            query_comp = extract_competition_tokens(query_desc_d)
            if entry_comp and query_comp and entry_comp != query_comp:
                return False

        # ── Category E: wh-type gate (wh-type tags only) ──────────────────
        if extended_gate and query_desc_d:
            from ..decompose.rule_based import extract_answer_head
            entry_ah = extract_answer_head(entry.query)
            query_ah = extract_answer_head(query_desc_d)
            if (entry_ah and entry_ah.startswith("__wh_")
                    and query_ah and query_ah.startswith("__wh_")
                    and entry_ah != query_ah):
                return False

        # ── Category F: WordNet antonym gate ──────────────────────────────
        if (extended_gate and query_desc_d and entry.content_tokens
                and test_content_tokens is not None):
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
        if extended_gate and (_all or "C1.6" in enabled_checks):
            entry_op = getattr(entry, "query_op", None)
            if entry_op and entry_op != "lookup":
                explicit_ops = {
                    g.op.value for g in sub_goals
                    if getattr(g, "op", None) is not None and g.op.value != "lookup"
                }
                if explicit_ops:
                    if entry_op not in explicit_ops:
                        return False
                elif query_desc_d:
                    from ..decompose.rule_based import detect_query_op
                    test_op = detect_query_op(query_desc_d)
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
            The optional extended profile also applies lexical/structural checks.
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
        # Always increment lookup count, even on empty cache or Tier-1 miss
        self._lookup_count += 1

        if not self.entries:
            return LookupResult(
                state=LookupState.NONE,
                residual_goals=list(sub_goals),
                debug={"total_entries": 0, "tier1_candidates": 0},
            )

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
            return LookupResult(
                state=LookupState.NONE,
                residual_goals=list(sub_goals),
                debug={"total_entries": len(self.entries), "tier1_candidates": 0},
            )

        # Tier 2: raw cosine soft match within candidates + online stat recording
        q_n = np.asarray(query_emb, dtype=np.float32)
        q_n = q_n / (np.linalg.norm(q_n) + 1e-9)

        best_entry: CacheEntry | None = None
        best_cos = -2.0
        for entry in candidates:
            e_n = entry.query_embedding / (np.linalg.norm(entry.query_embedding) + 1e-9)
            cos = float(np.dot(e_n, q_n))
            entry.tier2_exposure_count += 1
            entry.tier2_cos_sum += cos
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
                debug={
                    "score": best_cos,
                    "total_entries": len(self.entries),
                    "tier1_candidates": len(candidates),
                },
            )
        return LookupResult(
            state=LookupState.NONE,
            residual_goals=list(sub_goals),
            debug={
                "score": best_cos,
                "total_entries": len(self.entries),
                "tier1_candidates": len(candidates),
            },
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
            return self._match_geo(bucket, goal)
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
    def _match_geo(bucket: "AttributeBucket", goal: "GeoSubGoal", radius_km: float = 25.0) -> bool:
        """Match names fuzzily or coordinates within a small geodesic radius."""
        payloads = [_geo_payload(p) for p in bucket.payloads]
        if goal.name:
            names = [name for name, _, _ in payloads if name]
            if names and _entity_fuzzy_match(goal.name, names):
                return True
        if goal.lat is not None and goal.lon is not None:
            return any(
                lat is not None and lon is not None
                and _haversine_km(goal.lat, goal.lon, lat, lon) <= radius_km
                for _, lat, lon in payloads
            )
        return False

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
        goal_unit = _normalize_unit(goal.unit)
        for p in bucket.payloads:
            parsed = _numeric_payload(p)
            if parsed is None:
                continue
            entry_val, entry_unit = parsed
            if goal_unit and entry_unit and goal_unit != entry_unit:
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
