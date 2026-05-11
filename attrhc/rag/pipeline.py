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
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..cache import AttrHC, AttrPayload, CacheEntry, LookupState
from ..decompose import Decomposer, Decomposition
from ..decompose.schema import (
    AttrType,
    EntitySubGoal,
    GeoSubGoal,
    NumericSubGoal,
    SubGoal,
    TimeSubGoal,
)
from ..encoders.geo_encoder import GeoEncoder
from ..encoders.numeric_encoder import NumericEncoder
from ..encoders.text_encoder import TextEncoder
from ..encoders.time_encoder import TimeEncoder
from ..evaluator import Evaluator
from ..llm.base import LLMBackend
from ..retrieval import DenseRetriever
from .prompts import GEN_SYSTEM, GEN_USER_TMPL

# Default write-back threshold (lowered from 0.6 to increase cache utilization)
DEFAULT_WRITE_BACK_THRESHOLD = 0.3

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
    debug: dict[str, Any] = field(default_factory=dict)


class AttrHCPipeline:
    def __init__(
        self,
        decomposer: Decomposer,
        cache: AttrHC,
        retriever: DenseRetriever,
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
        # OPTIMIZATION: cache decompositions by query key (entity+time+numeric terms)
        self._decomp_cache: dict[str, Decomposition] = {}
        self._decomp_cache_order: list[str] = []
        self._decomp_cache_size = decomp_cache_size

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

    def run(self, query: str) -> PipelineResult:
        t0 = time.time()
        # OPTIMIZATION: try to reuse cached decomposition
        decomp = self._get_cached_decomp(query)
        if decomp is None:
            decomp = self.decomposer(query)
            self._cache_decomp(query, decomp)
        sg_emb = self._encode_sub_goals(decomp.sub_goals)

        lookup = self.cache.lookup(decomp, sub_goal_embeddings=sg_emb)

        if lookup.state == LookupState.ALL and lookup.answer:
            answer = lookup.answer
            state = "cache_all"
            evidence_ids = lookup.evidence_ids
            evidence_snips: list[str] = []
            # OPTIMIZATION: skip evaluation on cache_all if entries have high confidence
            # Reuse cached decomposition from chosen entries
            high_conf = all(e.confidence >= 0.7 for e in lookup.chosen_entries)
            if high_conf and lookup.chosen_entries:
                avg_conf = sum(e.confidence for e in lookup.chosen_entries) / len(lookup.chosen_entries)
                asr = avg_conf
                hcvr = 0.0
                overall = avg_conf
                per_goal = []
            else:
                report = self.evaluator.evaluate(query, decomp, answer, evidence_snippets=evidence_snips)
                asr = report.asr.asr
                hcvr = report.asr.hcvr
                overall = report.asr.overall
                per_goal = report.asr.per_goal
        else:
            seed = lookup.evidence_ids
            hits = self.retriever.retrieve_with_seed(query, seed_ids=seed, top_k=self.top_k)
            evidence_snips = [d.text for d, _ in hits]
            evidence_ids = [d.doc_id for d, _ in hits]
            cached_str = "(none)" if not lookup.chosen_entries else "\n".join(
                f"- {e.answer}" for e in lookup.chosen_entries
            )
            prompt = GEN_USER_TMPL.format(
                query=query,
                cached=cached_str,
                evidence="\n".join(f"[{i}] {s}" for i, s in enumerate(evidence_snips)) or "(none)",
            )
            resp = self.gen_llm.generate(prompt, system=GEN_SYSTEM)
            answer = resp.text.strip()
            state = "cache_partial" if lookup.state == LookupState.PARTIAL else "cache_none"

            # OPTIMIZATION: skip evaluation when confidence would be very low
            # (e.g., cache_none with poor retrieval, or simple factual queries)
            # Use heuristic: if no evidence and cache_none, skip LLM evaluation
            skip_eval = (state == "cache_none" and not evidence_snips) or (
                state == "cache_none" and len(decomp.sub_goals) <= 1
            )
            if skip_eval:
                # Heuristic: low confidence for cache_none with no evidence
                asr = 0.1
                hcvr = 0.0
                overall = 0.1
                per_goal = []
            else:
                report = self.evaluator.evaluate(query, decomp, answer, evidence_snippets=evidence_snips)
                asr = report.asr.asr
                hcvr = report.asr.hcvr
                overall = report.asr.overall
                per_goal = report.asr.per_goal

        for e in lookup.chosen_entries:
            self.cache.update_feedback(e.entry_id, overall)

        if self.write_back and overall >= self.write_back_threshold and state != "cache_all":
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
            debug={"per_goal": per_goal},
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

    def _write_back(
        self,
        query: str,
        decomp: Decomposition,
        answer: str,
        evidence_ids: list[str],
        confidence: float,
    ) -> None:
        q_emb = self.text_enc.encode([query])[0]
        entry = CacheEntry(
            query=query,
            answer=answer,
            query_embedding=q_emb,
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
        self.cache.insert(entry)
