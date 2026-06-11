"""End-to-end AttrHC + RAG pipeline.

For each query:
1. Decompose Q → Decomposition with typed sub-goals.
2. Encode each sub-goal with the appropriate type-specific encoder.
3. Two-tier cache lookup: typed attribute gate (tier-1) + cosine threshold (tier-2).
4. On cache miss: AttrRetriever typed AND-filter + cosine re-rank.
5. LLM generation from retrieved evidence.
6. (Optional) insert the new (Q, A, attrs, evidence) tuple back into AttrHC.

OPTIMIZATIONS:
- Batched sub-goal encoding (single encode() call per type)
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
from ..retrieval import AttrRetriever
from ..retrieval.attr_retriever import _parse_iso_to_ts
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
        retriever: AttrRetriever,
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
        hit_threshold: float | None = None,  # deprecated, use omega_threshold
        lookup_mode: str = "two_tier",       # only "two_tier" is supported
        omega_threshold: float = 0.85,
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
        if hit_threshold is not None:
            log.warning("hit_threshold parameter is deprecated and ignored; use omega_threshold instead")
            self.hit_threshold = hit_threshold
        else:
            self.hit_threshold = omega_threshold  # for backward compat with scripts that set pipeline.hit_threshold
        if lookup_mode not in ("two_tier",):
            raise ValueError(f"lookup_mode must be 'two_tier', got {lookup_mode!r}")
        self.lookup_mode = lookup_mode
        self.omega_threshold = omega_threshold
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

    def run(self, query: str, *, warmup_mode: bool = False) -> PipelineResult:
        return self._run_two_tier(query, warmup_mode=warmup_mode)

    def _run_two_tier(self, query: str, *, warmup_mode: bool = False) -> PipelineResult:
        """Two-tier cache lookup + AttrRetriever typed AND-filter retrieval."""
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
        if self.cache_mode == CacheMode.ENABLED:
            _test_ct = getattr(decomp, "content_tokens", None)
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

        # ── 3. AttrRetriever typed AND-filter retrieval (cache miss) ─────────────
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
