"""End-to-end AttrHC + RAG pipeline.

For each query:
1. Decompose Q → Decomposition with typed sub-goals.
2. Encode each sub-goal with the appropriate type-specific encoder.
3. Get doc candidates (SkylineRetriever ANN) + cache candidates (AttrHC phi×omega ranking).
4. Unified set-cover over the mixed pool: greedy coverage maximisation by typed φ,
   omega as tiebreaker. Returns up to top_k CandidateItems.
5. Evaluator scores answer; EWMA-update confidences of contributing cache entries.
6. (Optional) insert the new (Q, A, attrs, evidence) tuple back into AttrHC.

OPTIMIZATIONS:
- Batched sub-goal encoding (single encode() call per type)
- Skip evaluation on low-confidence cache_none (use heuristic)
- Cache decomposition results to avoid re-decomposing similar queries
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from ..cache import AttrHC, AttrPayload, CacheEntry, LookupResult, LookupState
from ..cache.aej import AttributeEnhancedJudge
from ..cache.online_learner import PerEntryOnlineLearner
from ..cache.skyline.typed_skyline import _parse_iso_to_ts
from ..cache.tier2_lookup import Tier2Result, lookup_tier2_adaptive, tier2_to_lookup_result
from ..cache.tier2_lookup_v5 import Tier2V5Result, lookup_tier2_v5
from ..decompose import Decomposer, Decomposition
from ..decompose.schema import (
    AttrType,
    EntitySubGoal,
    GeoSubGoal,
    NumericSubGoal,
    SemanticSubGoal,
    SubGoal,
    TimeSubGoal,
)
from ..encoders.geo_encoder import GeoEncoder
from ..encoders.numeric_encoder import NumericEncoder
from ..encoders.text_encoder import TextEncoder
from ..encoders.time_encoder import TimeEncoder
from ..evaluator import Evaluator
from ..llm.base import LLMBackend
from ..retrieval import SkylineRetriever
from ..retrieval.geo_lookup import GeoCoordLookup
from ..retrieval.set_cover import CandidateItem, unified_set_cover
from .prompts import GEN_SYSTEM, GEN_USER_TMPL

class CacheMode(str, Enum):
    """Controls how historical cache is used during generation.

    ENABLED  — use cached evidence_ids to skip retrieval on hit; always
               generates a fresh LLM answer from those documents. Falls back
               to full retrieval when no suitable entries are found.
    DISABLED — pure RAG baseline; cache is never consulted for generation.
               (Cache write-back still runs if write_back=True.)
    """
    ENABLED  = "enabled"
    DISABLED = "disabled"


# Default write-back threshold - raised to only cache high-quality answers
DEFAULT_WRITE_BACK_THRESHOLD = 0.7

# Minimum ASR to consider caching (avoid caching "I don't know" responses)
MIN_ASR_FOR_CACHE = 0.6

# Phrases that indicate non-answers / low-quality responses
NON_ANSWER_PATTERNS = [
    "no information",
    "no specific information",
    "does not contain",
    "cannot find",
    "not enough information",
    "i don't know",
    "i cannot answer",
    "unable to find",
    "no relevant evidence",
]

log = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    query: str
    answer: str
    state: str  # "cache_all" | "cache_partial" | "cache_none"
    decomposition: Decomposition | None = None
    evidence_ids: list[str] = field(default_factory=list)
    asr: float = 0.0
    hcvr: float = 0.0
    overall: float = 0.0
    latency_ms: float = 0.0
    # Detailed timing breakdown (ms)
    decomp_time_ms: float = 0.0
    lookup_time_ms: float = 0.0
    retrieve_time_ms: float = 0.0
    generate_time_ms: float = 0.0
    debug: dict[str, Any] = field(default_factory=dict)


def _batch_result_to_lookup(decomp, br) -> LookupResult:
    """Convert a BatchLookupResult for one query into a LookupResult for run()."""
    from ..cache.attrhc import LookupState

    if not br.chosen_entries:
        state = LookupState.NONE
    elif not br.uncovered_subgoal_idxs:
        state = LookupState.ALL
    else:
        state = LookupState.PARTIAL

    covered_k = {k for k in range(len(decomp.sub_goals)) if k not in br.uncovered_subgoal_idxs}
    residual_goals = [decomp.sub_goals[k] for k in br.uncovered_subgoal_idxs]

    evidence_ids: list[str] = []
    seen: set[str] = set()
    for e in br.chosen_entries:
        for ev in e.evidence_ids:
            if ev not in seen:
                seen.add(ev)
                evidence_ids.append(ev)

    answer = None
    if state == LookupState.ALL and br.chosen_entries:
        answer = " ; ".join(e.answer for e in br.chosen_entries if e.answer) or None

    return LookupResult(
        state=state,
        chosen_entries=br.chosen_entries,
        covered_goal_idx=covered_k,
        residual_goals=residual_goals,
        evidence_ids=evidence_ids,
        answer=answer,
    )


class AttrHCPipeline:
    def __init__(
        self,
        decomposer: Decomposer,
        cache: AttrHC,
        retriever: SkylineRetriever,
        gen_llm: LLMBackend,
        evaluator: Evaluator,
        text_encoder: TextEncoder,
        time_encoder: TimeEncoder | None = None,
        numeric_encoder: NumericEncoder | None = None,
        geo_encoder: GeoEncoder | None = None,
        top_k: int = 8,
        write_back: bool = True,
        write_back_threshold: float = DEFAULT_WRITE_BACK_THRESHOLD,
        decomp_cache_size: int = 200,
        async_write_back: bool = False,
        write_back_workers: int = 2,
        semantic_only: bool = False,
        no_partial: bool = False,
        cache_mode: CacheMode = CacheMode.ENABLED,
        use_skyline_retrieval: bool = True,
        hit_threshold: float | None = None,  # deprecated, use omega_threshold
        use_two_tier_lookup: bool = False,   # deprecated, use lookup_mode="two_tier"
        lookup_mode: str = "two_tier",       # "two_tier" | "adaptive" | "adaptive_v5"
        omega_threshold: float = 0.85,
        # Tier-2 adaptive mode (lookup_mode="adaptive" — online logistic learner)
        learner: PerEntryOnlineLearner | None = None,
        aej: AttributeEnhancedJudge | None = None,
        # Tier-2 v5 mode (lookup_mode="adaptive_v5" — closed-form τ(e,q), no learner needed)
        tau_v5_alpha: float = 0.07,
        tau_v5_beta: float = 0.07,
    ) -> None:
        self.decomposer = decomposer
        self.cache = cache
        self.retriever = retriever
        self.gen_llm = gen_llm
        self.evaluator = evaluator
        self.text_enc = text_encoder
        self.time_enc = time_encoder or TimeEncoder()
        self.num_enc = numeric_encoder or NumericEncoder()
        self.geo_enc = geo_encoder or GeoEncoder()
        self.top_k = top_k
        self.write_back = write_back
        self.write_back_threshold = write_back_threshold
        self.cache_mode = CacheMode(cache_mode)
        self.use_skyline_retrieval = use_skyline_retrieval
        if hit_threshold is not None:
            log.warning("hit_threshold parameter is deprecated and ignored; use omega_threshold instead")
            self.hit_threshold = hit_threshold
        else:
            self.hit_threshold = omega_threshold  # for backward compat with scripts that set pipeline.hit_threshold
        # lookup_mode resolves deprecated use_two_tier_lookup flag
        if use_two_tier_lookup and lookup_mode == "two_tier":
            lookup_mode = "two_tier"
        if lookup_mode == "adaptive" and learner is None:
            raise ValueError(
                "lookup_mode='adaptive' requires a PerEntryOnlineLearner. "
                "Pass learner=... or use lookup_mode='two_tier'."
            )
        if lookup_mode not in ("two_tier", "adaptive", "adaptive_v5"):
            raise ValueError(
                f"lookup_mode must be 'two_tier', 'adaptive', or 'adaptive_v5', got {lookup_mode!r}"
            )
        self.lookup_mode = lookup_mode
        self.use_two_tier_lookup = (lookup_mode == "two_tier")  # keep in sync
        self.omega_threshold = omega_threshold
        self.learner = learner
        self.aej = aej
        self.tau_v5_alpha = tau_v5_alpha
        self.tau_v5_beta = tau_v5_beta
        # Note: no cache.register_learner() — observations follow the entry
        # (entry.learner_observations), so cache eviction is a no-op for the learner.
        # Ablation flags
        self.semantic_only = semantic_only  # collapse all sub-goals to SemanticSubGoal
        self.no_partial = no_partial        # downgrade PARTIAL cache hits to NONE
        # OPTIMIZATION: cache decompositions by query key (entity+time+numeric terms)
        self._decomp_cache: dict[str, Decomposition] = {}
        self._decomp_cache_order: list[str] = []
        self._decomp_cache_size = decomp_cache_size
        self._async_write_back = async_write_back
        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=write_back_workers) if async_write_back else None
        )
        # GeoCoordLookup for resolving place-name sub-goals to (lat, lon)
        self._geo_lookup = GeoCoordLookup() if geo_encoder is not None else None
        # Cumulative LLM token counts across all run() calls.
        self._token_stats: dict[str, int] = {
            "decomp_prompt": 0, "decomp_completion": 0,
            "gen_prompt": 0, "gen_completion": 0,
            "eval_prompt": 0, "eval_completion": 0,
        }

    def shutdown(self, wait: bool = True) -> None:
        """Gracefully drain pending async write-backs."""
        if self._executor is not None:
            self._executor.shutdown(wait=wait)
            self._executor = None

    def build_warmup_calibrator(
        self,
        learner: PerEntryOnlineLearner,
        aej: AttributeEnhancedJudge | None = None,
    ) -> "WarmupCalibrator":
        """Build a WarmupCalibrator wired to this pipeline's components.

        Adapts TextEncoder and SkylineRetriever to the single-string callable
        interface expected by WarmupCalibrator.
        """
        from ..cache.warmup_calibrator import WarmupCalibrator

        def _embedder(query: str) -> np.ndarray:
            return self.text_enc.encode([query])[0].astype("float32")

        def _retriever(query: str) -> list[str]:
            q_emb = _embedder(query)
            hits = self.retriever.retrieve_for_subgoals(
                [SemanticSubGoal(description=query)],
                {0: q_emb},
                q_emb,
                top_k=self.top_k,
            )
            return [doc.text for doc, _ in hits]

        return WarmupCalibrator(
            cache=self.cache,
            learner=learner,
            aej=aej if aej is not None else AttributeEnhancedJudge(),
            decomposer=self.decomposer,
            embedder=_embedder,
            retriever=_retriever,
        )

    def _decomp_cache_key(self, query: str, decomp: Decomposition) -> str:
        """Create a cache key from query and decomposition for deduplication."""
        key_parts = [query.lower().strip()]
        for g in decomp.sub_goals:
            if isinstance(g, EntitySubGoal):
                key_parts.append(f"e:{g.value}")
            elif isinstance(g, TimeSubGoal):
                key_parts.append(f"t:{g.start}-{g.end}")
            elif isinstance(g, NumericSubGoal):
                key_parts.append(f"n:{g.value}{g.unit}")
            elif isinstance(g, GeoSubGoal):
                key_parts.append(f"g:{g.name}")
            else:
                txt = getattr(g, "description", "") or ""
                if txt:
                    key_parts.append(f"r:{txt}")
        return "|".join(key_parts)

    def _get_cached_decomp(self, query: str) -> Decomposition | None:
        """Try to find a cached decomposition for this query."""
        for cached_query, cached_decomp in self._decomp_cache.items():
            if cached_query.lower().strip() == query.lower().strip():
                # Reuse cached decomposition
                return cached_decomp
        return None

    def _cache_decomp(self, query: str, decomp: Decomposition) -> None:
        """Cache a decomposition to avoid re-decomposing similar queries."""
        key = self._decomp_cache_key(query, decomp)
        if key not in self._decomp_cache:
            self._decomp_cache[key] = decomp
            self._decomp_cache_order.append(key)
            if len(self._decomp_cache_order) > self._decomp_cache_size:
                oldest = self._decomp_cache_order.pop(0)
                self._decomp_cache.pop(oldest, None)

    def run(
        self,
        query: str,
        *,
        warmup_mode: bool = False,
        _precomputed_lookup: LookupResult | None = None,
    ) -> PipelineResult:
        if not self.use_skyline_retrieval:
            return self._run_legacy(query, warmup_mode=warmup_mode, _precomputed_lookup=_precomputed_lookup)
        return self._run_skyline(query, warmup_mode=warmup_mode)

    def _run_skyline(self, query: str, *, warmup_mode: bool = False) -> PipelineResult:
        """Path A: three-signal cache lookup + Pareto skyline retrieval."""
        t0 = time.time()
        decomp_time_ms = 0.0
        lookup_time_ms = 0.0
        retrieve_time_ms = 0.0
        generate_time_ms = 0.0

        # ── 1. Decompose ───────────────────────────────────────────────────────
        t_decomp = time.time()
        decomp = self._get_cached_decomp(query)
        if decomp is None:
            decomp = self.decomposer(query)
            self._cache_decomp(query, decomp)
            self._add_usage("decomp", self.decomposer._last_usage)
        decomp_time_ms = (time.time() - t_decomp) * 1000.0

        if self.semantic_only:
            from ..decompose.schema import Decomposition as _Decomp
            raw = decomp.raw_query or query
            decomp = _Decomp(
                sub_goals=[SemanticSubGoal(description=raw, confidence=1.0)],
                raw_query=raw,
            )

        query_emb = self.text_enc.encode([query])[0].astype("float32")
        sg_emb = self._encode_sub_goals(decomp.sub_goals)

        # ── 2. Cache lookup ────────────────────────────────────────────────────
        t_lookup = time.time()
        _tier2_result: Tier2Result | None = None
        if self.cache_mode == CacheMode.ENABLED:
            # v2: pass test_content_tokens for hard-gate noun-overlap Jaccard check
            _test_ct = decomp.content_tokens if hasattr(decomp, "content_tokens") else None
            if self.lookup_mode == "adaptive":
                _tier2_result = lookup_tier2_adaptive(
                    self.cache, list(decomp.sub_goals), query_emb, self.learner,
                    test_content_tokens=_test_ct,
                )
                lookup = tier2_to_lookup_result(_tier2_result, len(decomp.sub_goals))
            elif self.lookup_mode == "adaptive_v5":
                _tier2_v5 = lookup_tier2_v5(
                    self.cache, list(decomp.sub_goals), query_emb, query,
                    alpha=self.tau_v5_alpha,
                    beta=self.tau_v5_beta,
                    test_content_tokens=_test_ct,
                )
                lookup = tier2_to_lookup_result(
                    Tier2Result(
                        state=_tier2_v5.state,
                        entry=_tier2_v5.entry,
                        cos=_tier2_v5.cos,
                        phi=_tier2_v5.phi,
                        phi_pres=_tier2_v5.phi_pres,
                        threshold=_tier2_v5.tau,
                        evidence_ids=_tier2_v5.evidence_ids,
                        answer=_tier2_v5.answer,
                    ),
                    len(decomp.sub_goals),
                )
            else:  # "two_tier" — static cosine threshold
                lookup = self.cache.lookup_two_tier(
                    list(decomp.sub_goals), query_emb,
                    cosine_threshold=self.omega_threshold,
                    test_content_tokens=_test_ct,
                )
            lookup_time_ms = (time.time() - t_lookup) * 1000.0
            if lookup.state == LookupState.ALL:
                return PipelineResult(
                    query=query,
                    answer=lookup.answer or "",
                    state="cache_all",
                    decomposition=decomp,
                    evidence_ids=lookup.evidence_ids,
                    latency_ms=(time.time() - t0) * 1000.0,
                    decomp_time_ms=decomp_time_ms,
                    lookup_time_ms=lookup_time_ms,
                    debug={"subgoal_types": [sg.type.value for sg in decomp.sub_goals]},
                )
        lookup_time_ms = (time.time() - t_lookup) * 1000.0

        # ── 3. Pareto skyline retrieval (cache miss) ───────────────────────────
        t_retrieve = time.time()
        doc_hits = self.retriever.retrieve_for_subgoals(
            list(decomp.sub_goals), sg_emb, query_emb, top_k=self.top_k
        )
        evidence_snips = [doc.text for doc, _ in doc_hits]
        evidence_ids = [doc.doc_id for doc, _ in doc_hits]
        retrieve_time_ms = (time.time() - t_retrieve) * 1000.0

        # ── 4. LLM generation ──────────────────────────────────────────────────
        prompt = GEN_USER_TMPL.format(
            query=query,
            evidence="\n".join(f"[{i}] {s}" for i, s in enumerate(evidence_snips)) or "(none)",
        )
        t_gen = time.time()
        resp = self.gen_llm.generate(prompt, system=GEN_SYSTEM)
        generate_time_ms = (time.time() - t_gen) * 1000.0
        self._add_usage("gen", resp.usage)
        answer = resp.text.strip()

        # ── 4b. Online learning feedback (adaptive mode only) ─────────────────
        # Judge the CACHED answer against the just-retrieved docs to produce a
        # correctness signal for the per-entry threshold learner.
        if (self.learner is not None
                and self.aej is not None
                and _tier2_result is not None
                and _tier2_result.entry is not None):
            correct, _ = self.aej.judge(
                _tier2_result.entry.answer,
                evidence_snips,
                list(decomp.sub_goals),
            )
            self.learner.update(_tier2_result.entry, _tier2_result.cos, correct)

        # ── 5. Write-back ──────────────────────────────────────────────────────
        if self.write_back and not self._is_non_answer(answer):
            confidence = 0.8  # fixed confidence for new-path write-back
            if self._async_write_back and self._executor is not None:
                self._executor.submit(
                    self._write_back, query, decomp, answer, evidence_ids, confidence
                )
            else:
                self._write_back(query, decomp, answer, evidence_ids, confidence)

        return PipelineResult(
            query=query,
            answer=answer,
            state="cache_none",
            decomposition=decomp,
            evidence_ids=evidence_ids,
            latency_ms=(time.time() - t0) * 1000.0,
            decomp_time_ms=decomp_time_ms,
            lookup_time_ms=lookup_time_ms,
            retrieve_time_ms=retrieve_time_ms,
            generate_time_ms=generate_time_ms,
            debug={"subgoal_types": [sg.type.value for sg in decomp.sub_goals]},
        )

    def _run_legacy(
        self,
        query: str,
        *,
        warmup_mode: bool = False,
        _precomputed_lookup: LookupResult | None = None,
    ) -> PipelineResult:
        """Path B (ablation): old unified_set_cover pipeline."""
        t0 = time.time()
        # Detailed timing (ms)
        t_decomp_start = time.time()
        decomp_time_ms = 0.0
        lookup_time_ms = 0.0
        retrieve_time_ms = 0.0
        generate_time_ms = 0.0

        # OPTIMIZATION: try to reuse cached decomposition
        decomp = self._get_cached_decomp(query)
        if decomp is None:
            decomp = self.decomposer(query)
            self._cache_decomp(query, decomp)
            self._add_usage("decomp", self.decomposer._last_usage)
        decomp_time_ms = (time.time() - t_decomp_start) * 1000.0

        # Always encode sub-goals: needed for cache lookup (pareto mode) AND skyline retrieval.
        sg_emb = self._encode_sub_goals(decomp.sub_goals)

        # Ablation: replace all typed sub-goals with ONE SemanticSubGoal over the
        # full raw query. Coverage becomes query-to-query cosine similarity, which
        # mirrors what a pure semantic cache (GPTCache style) does — no typed dims.
        if self.semantic_only:
            from ..decompose.schema import Decomposition as _Decomp
            raw = decomp.raw_query or query
            decomp = _Decomp(
                sub_goals=[SemanticSubGoal(description=raw, confidence=1.0)],
                raw_query=raw,
            )
            sg_emb = self._encode_sub_goals(decomp.sub_goals)

        # ── Candidate generation ────────────────────────────────────────────
        query_emb = self.text_enc.encode([query])[0].astype("float32")

        t_retrieve_start = time.time()

        doc_cands = self.retriever.get_doc_candidates(query_emb, top_k=self.top_k * 3)

        if self.cache_mode == CacheMode.DISABLED:
            cache_cands: list[CandidateItem] = []
        elif _precomputed_lookup is not None:
            # Backward compat with run_batch() pre-computed lookup
            cache_cands = [
                CandidateItem(source="cache", doc_ids=list(e.evidence_ids), _entry=e)
                for e in _precomputed_lookup.chosen_entries
                if e.evidence_ids
            ]
        else:
            cache_cands = self.cache.get_cache_candidates(
                list(decomp.sub_goals), query_emb, top_k=20
            )
            cache_cands = [c for c in cache_cands if c.doc_ids]

        # ── Unified set-cover ───────────────────────────────────────────────
        selected = unified_set_cover(
            doc_cands + cache_cands,
            list(decomp.sub_goals),
            sg_emb,
            query_emb,
            top_k=self.top_k,
            theta_tau=self.cache._theta_tau,
            theta_omega=self.cache._theta_omega,
            B=self.cache._score_plateau_bins,
            numeric_scale=self.cache._numeric_scale,
        )

        # ── Extract evidence (validate doc IDs exist in db) ─────────────────
        seen_ev: set[str] = set()
        evidence_ids: list[str] = []
        _ev_texts: dict[str, str] = {}
        for item in selected:
            for did in item.doc_ids:
                if did not in seen_ev:
                    doc = self.retriever.db.get(did)
                    if doc is not None:
                        seen_ev.add(did)
                        evidence_ids.append(did)
                        _ev_texts[did] = doc.text
        evidence_ids = evidence_ids[: self.top_k]
        evidence_snips = [_ev_texts[did] for did in evidence_ids]

        # ── State ───────────────────────────────────────────────────────────
        n_cache = sum(1 for item in selected if item.source == "cache")
        n_doc = sum(1 for item in selected if item.source == "doc")
        if n_cache > 0 and n_doc == 0:
            state_suffix = "cache_all"
        elif n_cache > 0:
            state_suffix = "cache_partial"
        else:
            state_suffix = "cache_none"

        # Ablation: downgrade cache_partial → cache_none
        if self.no_partial and state_suffix == "cache_partial":
            doc_only = [item for item in selected if item.source == "doc"]
            if len(doc_only) < self.top_k:
                used = {id(item) for item in doc_only}
                for item in doc_cands:
                    if id(item) not in used and len(doc_only) < self.top_k:
                        doc_only.append(item)
            seen_ev2: set[str] = set()
            evidence_ids = []
            _ev_texts = {}
            for item in doc_only:
                for did in item.doc_ids:
                    if did not in seen_ev2:
                        doc = self.retriever.db.get(did)
                        if doc is not None:
                            seen_ev2.add(did)
                            evidence_ids.append(did)
                            _ev_texts[did] = doc.text
            evidence_ids = evidence_ids[: self.top_k]
            evidence_snips = [_ev_texts[did] for did in evidence_ids]
            state_suffix = "cache_none"

        retrieve_time_ms = (time.time() - t_retrieve_start) * 1000.0

        prompt = GEN_USER_TMPL.format(
            query=query,
            evidence="\n".join(f"[{i}] {s}" for i, s in enumerate(evidence_snips)) or "(none)",
        )

        t_generate_start = time.time()
        resp = self.gen_llm.generate(prompt, system=GEN_SYSTEM)
        generate_time_ms = (time.time() - t_generate_start) * 1000.0
        self._add_usage("gen", resp.usage)

        answer = resp.text.strip()
        state = state_suffix

        # WARMUP MODE: skip evaluation for speed
        if warmup_mode:
            asr = 0.8 if (evidence_snips and not self._is_non_answer(answer)) else 0.3
            hcvr = 0.0
            overall = 0.5
            per_goal = []
        elif (state == "cache_none" and not evidence_snips) or (
            state == "cache_none" and len(decomp.sub_goals) <= 1
        ):
            asr = 0.1
            hcvr = 0.0
            overall = 0.1
            per_goal = []
        else:
            report = self.evaluator.evaluate(query, decomp, answer, evidence_snippets=evidence_snips)
            self._add_usage("eval", self.evaluator._last_usage)
            asr = report.asr.asr
            hcvr = report.asr.hcvr
            overall = report.asr.overall
            per_goal = report.asr.per_goal

        for item in selected:
            if item.source == "cache" and item._entry is not None:
                self.cache.update_feedback(item._entry.entry_id, overall)

        if self.write_back and overall >= self.write_back_threshold:
            if not self._is_non_answer(answer):
                if self._async_write_back and self._executor is not None:
                    self._executor.submit(
                        self._write_back, query, decomp, answer, evidence_ids, overall
                    )
                else:
                    self._write_back(query, decomp, answer, evidence_ids, overall)

        return PipelineResult(
            query=query,
            answer=answer,
            state=state,
            decomposition=decomp,
            evidence_ids=evidence_ids,
            asr=asr,
            hcvr=hcvr,
            overall=overall,
            latency_ms=(time.time() - t0) * 1000.0,
            decomp_time_ms=decomp_time_ms,
            lookup_time_ms=lookup_time_ms,
            retrieve_time_ms=retrieve_time_ms,
            generate_time_ms=generate_time_ms,
            debug={
                "per_goal": per_goal,
                "subgoal_types": [sg.type.value for sg in decomp.sub_goals],
            },
        )

    def run_batch(self, queries: list[str]) -> list[PipelineResult]:
        """Process a batch of queries with shared skyline cache lookup (v2 mode).

        Steps:
        1. Decompose all queries.
        2. Encode query embeddings.
        3. If v2 mode: call lookup_batch() and convert results to LookupResult per query.
        4. Per-query: call run() with pre-computed lookup (skips sub-goal encoding + lookup).
        """
        # Step 1: Decompose all queries
        decomps = []
        for q in queries:
            try:
                decomp = self._get_cached_decomp(q)
                if decomp is None:
                    decomp = self.decomposer(q)
                    self._cache_decomp(q, decomp)
            except Exception:
                decomp = Decomposition(raw_query=q, sub_goals=[])
            decomps.append(decomp)

        # Step 2: Encode query embeddings
        q_embs = [
            self.text_enc.encode([q])[0].astype("float32")
            for q in queries
        ]

        # Step 3: v2 batch lookup → convert BatchLookupResult → LookupResult per query
        precomputed: dict[int, LookupResult] = {}
        if hasattr(self.cache, "lookup_batch") and getattr(self.cache, "skyline_mode", "") == "v2":
            batch_results = self.cache.lookup_batch(decomps=decomps, query_embeddings=q_embs)
            for br in batch_results:
                precomputed[br.query_idx] = _batch_result_to_lookup(decomps[br.query_idx], br)

        # Step 4: Per-query results with pre-computed lookup where available
        pipeline_results = []
        for j, q in enumerate(queries):
            pipeline_results.append(self.run(q, _precomputed_lookup=precomputed.get(j)))

        return pipeline_results

    # ------------------------------------------------------------------

    def _encode_sub_goals(self, sub_goals: list[SubGoal]) -> dict[int, np.ndarray]:
        """Encode all sub-goals with batched encoding for efficiency."""
        out: dict[int, np.ndarray] = {}

        # Group sub-goals by type for batched encoding
        entity_texts: list[tuple[int, str]] = []
        time_goals: list[tuple[int, TimeSubGoal]] = []
        numeric_goals: list[tuple[int, NumericSubGoal]] = []
        geo_goals: list[tuple[int, GeoSubGoal]] = []
        raw_texts: list[tuple[int, str]] = []

        for i, g in enumerate(sub_goals):
            if isinstance(g, EntitySubGoal):
                txt = str(g.value or "")
                if txt:
                    entity_texts.append((i, txt))
            elif isinstance(g, TimeSubGoal):
                time_goals.append((i, g))
            elif isinstance(g, NumericSubGoal):
                numeric_goals.append((i, g))
            elif isinstance(g, GeoSubGoal):
                geo_goals.append((i, g))
            elif isinstance(g, SemanticSubGoal):
                txt = g.description or ""
                if txt:
                    raw_texts.append((i, txt))
            else:
                txt = getattr(g, "description", "") or ""
                if txt:
                    raw_texts.append((i, txt))

        # Batch encode entity sub-goals
        if entity_texts:
            indices, texts = zip(*entity_texts)
            embeddings = self.text_enc.encode(list(texts))
            for idx, emb in zip(indices, embeddings):
                out[idx] = emb

        # Batch encode raw text sub-goals
        if raw_texts:
            indices, texts = zip(*raw_texts)
            embeddings = self.text_enc.encode(list(texts))
            for idx, emb in zip(indices, embeddings):
                out[idx] = emb

        # Encode geo individually (TIME/NUMERIC use raw value comparison, not embeddings)
        for i, g in geo_goals:
            lat, lon = g.lat, g.lon
            if (lat is None or lon is None) and self._geo_lookup is not None:
                coords = self._geo_lookup.lookup(g.name or "")
                if coords:
                    lat, lon = coords
            out[i] = self.geo_enc.encode(lat=lat, lon=lon, name=g.name)

        return out

    def _add_usage(self, prefix: str, usage: dict | None) -> None:
        if not usage:
            return
        self._token_stats[f"{prefix}_prompt"] += usage.get("prompt_tokens", 0)
        self._token_stats[f"{prefix}_completion"] += usage.get("completion_tokens", 0)

    def _is_non_answer(self, answer: str) -> bool:
        """Check if answer is a non-answer / low-quality response."""
        if not answer:
            return True
        answer_lower = answer.lower()
        for pattern in NON_ANSWER_PATTERNS:
            if pattern in answer_lower:
                return True
        return False

    def _write_back(
        self,
        query: str,
        decomp: "Decomposition",
        answer: str,
        evidence_ids: list[str],
        confidence: float,
    ) -> None:
        # Encode query and answer embeddings together in one batched call.
        embeddings = self.text_enc.encode([query, answer])
        q_emb = embeddings[0]
        a_emb = embeddings[1]

        from ..decompose.rule_based import (
            detect_query_op, extract_predicate, has_deictic_time,
            extract_polar_tokens, extract_answer_head,
        )
        entry = CacheEntry(
            query=query,
            answer=answer,
            query_embedding=q_emb,
            answer_embedding=a_emb,
            evidence_ids=list(evidence_ids),
            confidence=float(confidence),
            query_op=detect_query_op(query),
            predicate=extract_predicate(query),
            has_deictic=has_deictic_time(query),
            polar_tokens=extract_polar_tokens(query),
            answer_head=extract_answer_head(query),
        )
        for g in decomp.sub_goals:
            if isinstance(g, EntitySubGoal):
                txt = str(g.value or "")
                if not txt:
                    continue
                emb = self.text_enc.encode([txt])[0]
                entry.add_attribute(
                    g.type, AttrPayload(value=g.value, embedding=emb, raw_text=txt)
                )
            elif isinstance(g, TimeSubGoal):
                ts_start = _parse_iso_to_ts(g.start)
                ts_end = _parse_iso_to_ts(g.end)
                if ts_start is None:
                    ts_start = ts_end
                if ts_end is None:
                    ts_end = ts_start
                if ts_start is None:
                    continue
                entry.add_attribute(
                    AttrType.TIME,
                    AttrPayload(
                        value=(ts_start, ts_end),
                        embedding=np.zeros(1, dtype=np.float32),
                        raw_text=f"{g.start}..{g.end}",
                    ),
                )
            elif isinstance(g, NumericSubGoal):
                entry.add_attribute(
                    AttrType.NUMERIC,
                    AttrPayload(value=g.value, embedding=np.zeros(1, dtype=np.float32), raw_text=f"{g.value} {g.unit or ''}".strip()),
                )
            elif isinstance(g, GeoSubGoal):
                lat, lon = g.lat, g.lon
                if (lat is None or lon is None) and self._geo_lookup is not None:
                    coords = self._geo_lookup.lookup(g.name or "")
                    if coords:
                        lat, lon = coords
                emb = self.geo_enc.encode(lat=lat, lon=lon, name=g.name)
                entry.add_attribute(
                    AttrType.GEO,
                    AttrPayload(value=g.name, embedding=emb, raw_text=g.name or ""),
                )
            elif isinstance(g, SemanticSubGoal):
                txt = g.description or ""
                if not txt:
                    continue
                emb = self.text_enc.encode([txt])[0]
                entry.add_attribute(
                    AttrType.SEMANTIC,
                    AttrPayload(value=txt, embedding=emb, raw_text=txt),
                )
        self.cache.insert(entry)
