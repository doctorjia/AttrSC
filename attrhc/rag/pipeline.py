"""End-to-end AttrHC + RAG pipeline (PDF slide 22).

For each query:
1. Decompose Q -> Decomposition with typed sub-goals.
2. Encode each sub-goal with the appropriate type-specific encoder.
3. AttrHC.lookup -> {ALL, PARTIAL, NONE}.
   - ALL: short-circuit; emit cached answer.
   - PARTIAL: take cached evidence ids as seed, retrieve more, generate.
   - NONE: full dense retrieval, generate.
4. Evaluator scores answer; EWMA-update confidences of contributing entries.
5. (Optional) insert the new (Q, A, attrs, evidence) tuple back into AttrHC.

OPTIMIZATIONS:
- Batched sub-goal encoding (single encode() call for all sub-goals of same type)
- Skip evaluation on high-confidence cache_all (reuse cached confidence)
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
from .prompts import GEN_SYSTEM, GEN_USER_TMPL, MEMORY_HEADER, CACHED_HEADER

class CacheMode(str, Enum):
    """Controls how historical cache information is used during generation.

    ANSWER_ALL   — strict match → return cached answer directly, skip retrieval
                   and generation entirely. Falls back to ANSWER_HINT when no
                   strict ALL hit exists. (default, matches original behaviour)
    ANSWER_HINT  — inject matched cache answers as LLM context hints; always
                   perform fresh retrieval and generation. Strictly-matched
                   answers get CACHED_HEADER; soft matches get MEMORY_HEADER.
    DOC_INDEX    — use evidence_ids from matched cache entries as the retrieval
                   result; skip retrieve_for_subgoals(). Generate fresh from
                   those documents. Combines strict and soft hit evidence pools.
    DISABLED     — pure RAG baseline; cache is never consulted for generation.
                   (Cache write-back still runs if write_back=True.)
    """
    ANSWER_ALL  = "answer_all"
    ANSWER_HINT = "answer_hint"
    DOC_INDEX   = "doc_index"
    DISABLED    = "disabled"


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
        soft_top_k: int = 3,
        soft_min_score: float = 0.15,
        cache_mode: CacheMode = CacheMode.ANSWER_ALL,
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
        # Ablation flags
        self.semantic_only = semantic_only  # collapse all sub-goals to SemanticSubGoal
        self.no_partial = no_partial        # downgrade PARTIAL cache hits to NONE
        # Soft retrieval: historical Q&A injected as memory context even when
        # no strict cache hit occurs. Set soft_top_k=0 to disable.
        self.soft_top_k = soft_top_k
        self.soft_min_score = soft_min_score
        # OPTIMIZATION: cache decompositions by query key (entity+time+numeric terms)
        self._decomp_cache: dict[str, Decomposition] = {}
        self._decomp_cache_order: list[str] = []
        self._decomp_cache_size = decomp_cache_size
        self._async_write_back = async_write_back
        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=write_back_workers) if async_write_back else None
        )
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

    def run(
        self,
        query: str,
        *,
        warmup_mode: bool = False,
        _precomputed_lookup: LookupResult | None = None,
    ) -> PipelineResult:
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

        if _precomputed_lookup is not None:
            lookup = _precomputed_lookup
            lookup_time_ms = 0.0
        elif self.cache_mode == CacheMode.DISABLED:
            # Pure RAG baseline: bypass cache entirely so routing and evidence
            # injection are unaffected by any cached entries.
            from ..cache.attrhc import LookupResult as _LR
            lookup = _LR(
                state=LookupState.NONE,
                chosen_entries=[],
                covered_goal_idx=set(),
                residual_goals=list(decomp.sub_goals),
                evidence_ids=[],
                answer=None,
            )
            lookup_time_ms = 0.0
        else:
            t_lookup_start = time.time()
            lookup = self.cache.lookup(decomp, sub_goal_embeddings=sg_emb)
            lookup_time_ms = (time.time() - t_lookup_start) * 1000.0

        # Ablation: treat PARTIAL hits as NONE (disable cached-fragment injection).
        if self.no_partial and lookup.state == LookupState.PARTIAL:
            from ..cache.attrhc import LookupResult as _LR
            lookup = _LR(
                state=LookupState.NONE,
                chosen_entries=[],
                covered_goal_idx=set(),
                residual_goals=list(decomp.sub_goals),
                evidence_ids=[],
                answer=None,
            )

        # ── ANSWER_ALL: strict full-hit → return cached answer immediately ──────
        use_answer_all = (
            self.cache_mode == CacheMode.ANSWER_ALL
            and lookup.state == LookupState.ALL
            and lookup.answer
        )
        if use_answer_all:
            answer = lookup.answer
            state = "cache_all"
            evidence_ids = lookup.evidence_ids
            evidence_snips: list[str] = []
            high_conf = all(e.confidence >= 0.7 for e in lookup.chosen_entries)
            if high_conf and lookup.chosen_entries:
                avg_conf = sum(e.confidence for e in lookup.chosen_entries) / len(lookup.chosen_entries)
                asr = avg_conf
                hcvr = 0.0
                overall = avg_conf
                per_goal = []
            else:
                report = self.evaluator.evaluate(query, decomp, answer, evidence_snippets=evidence_snips)
                self._add_usage("eval", self.evaluator._last_usage)
                asr = report.asr.asr
                hcvr = report.asr.hcvr
                overall = report.asr.overall
                per_goal = report.asr.per_goal

        # ── All other modes: retrieve + generate ─────────────────────────────────
        else:
            # Encode query vector once; reused by soft_lookup and skyline retrieval.
            query_emb = self.text_enc.encode([query])[0].astype("float32")

            # Soft retrieval: relevant historical Q&A for context / doc pooling.
            strict_ids = {e.entry_id for e in lookup.chosen_entries}
            soft_hits: list[tuple] = []
            if self.soft_top_k > 0 and self.cache_mode != CacheMode.DISABLED:
                soft_hits = self.cache.soft_lookup(
                    decomp,
                    query_emb,
                    top_k=self.soft_top_k,
                    min_score=self.soft_min_score,
                    exclude_ids=strict_ids,
                )

            t_retrieve_start = time.time()

            # ── DOC_INDEX: use cached evidence_ids, skip dense retrieval ─────────
            if self.cache_mode == CacheMode.DOC_INDEX and (
                lookup.chosen_entries or soft_hits
            ):
                seen: set[str] = set()
                doc_pool: list[tuple] = []
                # Strict hits first (higher confidence), then soft hits.
                for e in lookup.chosen_entries:
                    for ev in e.evidence_ids:
                        if ev not in seen:
                            doc = self.retriever.db.get(ev)
                            if doc:
                                doc_pool.append((doc, 1.0))
                                seen.add(ev)
                for e, _score in soft_hits:
                    for ev in e.evidence_ids:
                        if ev not in seen:
                            doc = self.retriever.db.get(ev)
                            if doc:
                                doc_pool.append((doc, _score))
                                seen.add(ev)
                hits = doc_pool[: self.top_k]
                evidence_snips = [d.text for d, _ in hits]
                evidence_ids = [d.doc_id for d, _ in hits]
                state_suffix = "cache_doc"

            # ── ANSWER_HINT / ANSWER_ALL-fallback / DISABLED: fresh retrieval ────
            else:
                target_goals = (
                    lookup.residual_goals
                    if lookup.state == LookupState.PARTIAL
                    else list(decomp.sub_goals)
                )
                all_goals = list(decomp.sub_goals)
                goal_emb_by_id = {
                    id(g): sg_emb[k] for k, g in enumerate(all_goals) if k in sg_emb
                }
                target_sg_emb = {
                    k: goal_emb_by_id[id(g)]
                    for k, g in enumerate(target_goals)
                    if id(g) in goal_emb_by_id
                }
                sky_hits = self.retriever.retrieve_for_subgoals(
                    target_goals, target_sg_emb, query_emb, top_k=self.top_k
                )
                # PARTIAL: prepend cached evidence for already-covered sub-goals.
                seen = {d.doc_id for d, _ in sky_hits}
                seed_extra: list[tuple] = []
                for ev in lookup.evidence_ids:
                    doc = self.retriever.db.get(ev)
                    if doc and doc.doc_id not in seen:
                        seed_extra.append((doc, 1.0))
                        seen.add(doc.doc_id)
                hits = (seed_extra + sky_hits)[: self.top_k]
                evidence_snips = [d.text for d, _ in hits]
                evidence_ids = [d.doc_id for d, _ in hits]
                state_suffix = (
                    "cache_partial" if lookup.state == LookupState.PARTIAL else "cache_none"
                )

            retrieve_time_ms = (time.time() - t_retrieve_start) * 1000.0

            # ── Build memory_section for ANSWER_HINT (no-op for DOC_INDEX/DISABLED)
            memory_parts: list[str] = []
            if self.cache_mode == CacheMode.ANSWER_HINT:
                if lookup.chosen_entries:
                    strict_block = "\n".join(
                        f"Q: {e.query}\nA: {e.answer}" for e in lookup.chosen_entries
                    )
                    memory_parts.append(f"{CACHED_HEADER}\n{strict_block}")
                if soft_hits:
                    soft_block = "\n".join(
                        f"Q: {e.query}\nA: {e.answer}" for e, _ in soft_hits
                    )
                    memory_parts.append(f"{MEMORY_HEADER}\n{soft_block}")
            memory_section = ("\n\n".join(memory_parts) + "\n\n") if memory_parts else ""

            prompt = GEN_USER_TMPL.format(
                query=query,
                memory_section=memory_section,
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

        for e in lookup.chosen_entries:
            self.cache.update_feedback(e.entry_id, overall)

        if self.write_back and overall >= self.write_back_threshold and state != "cache_all":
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

        # Encode time/numeric/geo individually (specialized encoders)
        for i, g in time_goals:
            out[i] = self.time_enc.encode(g.start, g.end)
        for i, g in numeric_goals:
            out[i] = self.num_enc.encode(g.value, g.unit)
        for i, g in geo_goals:
            out[i] = self.geo_enc.encode(g.name, g.lat, g.lon)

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

        entry = CacheEntry(
            query=query,
            answer=answer,
            query_embedding=q_emb,
            answer_embedding=a_emb,
            evidence_ids=list(evidence_ids),
            confidence=float(confidence),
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
                emb = self.time_enc.encode(g.start, g.end)
                entry.add_attribute(
                    AttrType.TIME,
                    AttrPayload(value=(g.start, g.end), embedding=emb, raw_text=f"{g.start}..{g.end}"),
                )
            elif isinstance(g, NumericSubGoal):
                emb = self.num_enc.encode(g.value, g.unit)
                entry.add_attribute(
                    AttrType.NUMERIC,
                    AttrPayload(value=g.value, embedding=emb, raw_text=f"{g.value} {g.unit or ''}".strip()),
                )
            elif isinstance(g, GeoSubGoal):
                emb = self.geo_enc.encode(g.name, g.lat, g.lon)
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
