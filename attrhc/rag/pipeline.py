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

    def run(self, query: str) -> PipelineResult:
        t0 = time.time()
        decomp = self.decomposer(query)
        sg_emb = self._encode_sub_goals(decomp.sub_goals)

        lookup = self.cache.lookup(decomp, sub_goal_embeddings=sg_emb)

        if lookup.state == LookupState.ALL and lookup.answer:
            answer = lookup.answer
            state = "cache_all"
            evidence_ids = lookup.evidence_ids
            evidence_snips: list[str] = []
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

        report = self.evaluator.evaluate(query, decomp, answer, evidence_snippets=evidence_snips)

        for e in lookup.chosen_entries:
            self.cache.update_feedback(e.entry_id, report.asr.overall)

        if self.write_back and report.asr.overall >= self.write_back_threshold and state != "cache_all":
            self._write_back(query, decomp, answer, evidence_ids, report.asr.overall)

        return PipelineResult(
            query=query,
            answer=answer,
            state=state,
            decomposition=decomp,
            evidence_ids=evidence_ids,
            asr=report.asr.asr,
            hcvr=report.asr.hcvr,
            overall=report.asr.overall,
            latency_ms=(time.time() - t0) * 1000.0,
            debug={"per_goal": report.asr.per_goal},
        )

    # ------------------------------------------------------------------

    def _encode_sub_goals(self, sub_goals: list[SubGoal]) -> dict[int, np.ndarray]:
        out: dict[int, np.ndarray] = {}
        for i, g in enumerate(sub_goals):
            if isinstance(g, EntitySubGoal):
                txt = str(g.value or "")
                if txt:
                    out[i] = self.text_enc.encode([txt])[0]
            elif isinstance(g, TimeSubGoal):
                out[i] = self.time_enc.encode(g.start, g.end)
            elif isinstance(g, NumericSubGoal):
                out[i] = self.num_enc.encode(g.value, g.unit)
            elif isinstance(g, GeoSubGoal):
                out[i] = self.geo_enc.encode(g.name, g.lat, g.lon)
            else:
                txt = getattr(g, "description", "") or ""
                if txt:
                    out[i] = self.text_enc.encode([txt])[0]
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
