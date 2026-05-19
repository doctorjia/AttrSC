"""Adaptive query decomposition (PDF slide 11).

Stages:
1. Schema-constrained LLM extraction (2-shot ICL)
2. Type-specific encoding (handled downstream by encoders)
3. Active-type masking (Decomposition.active_types)
4. Adaptive refinement: re-prompt if |G| out of [m_min, m_max] OR low confidence

Includes a fast spaCy-based heuristic fallback used when LLM is unavailable
(e.g. unit tests, smoke runs) so the rest of the pipeline can still execute.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from pydantic import ValidationError

from ..llm.base import LLMBackend
from .prompts import DECOMPOSE_SYSTEM, build_user_prompt
from .schema import (
    AttrType,
    Decomposition,
    EntitySubGoal,
    GeoSubGoal,
    NumericSubGoal,
    Op,
    RawSubGoal,
    SemanticSubGoal,
    SubGoal,
    TimeSubGoal,
)

log = logging.getLogger(__name__)

_TYPE_TO_MODEL = {
    AttrType.ENTITY: EntitySubGoal,
    AttrType.CATEGORY: EntitySubGoal,
    AttrType.TIME: TimeSubGoal,
    AttrType.NUMERIC: NumericSubGoal,
    AttrType.GEO: GeoSubGoal,
    AttrType.RAW: RawSubGoal,
    AttrType.SEMANTIC: SemanticSubGoal,
}


def _strip_fence(text: str) -> str:
    """Strip markdown fences and any think/block tags that Reasoning models emit."""
    text = text.strip()
    # Remove think block content that Reasoning models (deepseek-r1, qwq, etc.) emit
    text = re.sub(r"<think>\s*.*?\s*</think>\s*", "", text, flags=re.S)
    text = re.sub(r"\[THINKING\]\s*.*?\s*\[/THINKING\]\s*", "", text, flags=re.S)
    # Remove markdown code fences
    m = re.search(r"```(?:json)?\s*(.+?)\s*```", text, re.S)
    return m.group(1) if m else text


def _parse_subgoal(d: dict[str, Any]) -> SubGoal | None:
    raw_type = d.get("type")
    try:
        t = AttrType(raw_type)
    except (KeyError, ValueError):
        return None
    cls = _TYPE_TO_MODEL.get(t)
    if cls is None:
        return None
    try:
        return cls.model_validate({**d, "type": t.value})
    except ValidationError as e:
        log.debug("subgoal validation failed (%s): %s", raw_type, e)
        return None


class Decomposer:
    def __init__(
        self,
        llm: LLMBackend,
        m_min: int = 1,
        m_max: int = 6,
        confidence_threshold: float = 0.5,
        max_refinement: int = 1,
    ) -> None:
        self.llm = llm
        self.m_min = m_min
        self.m_max = m_max
        self.confidence_threshold = confidence_threshold
        self.max_refinement = max_refinement
        self._last_usage: dict | None = None  # usage from the most recent LLM call

    def __call__(self, query: str) -> Decomposition:
        # Stage 1: structured LLM extraction
        decomp = self._call_llm(query, shots=2)

        # Stage 4: adaptive refinement
        for _ in range(self.max_refinement):
            if self._is_acceptable(decomp):
                break
            decomp = self._call_llm(query, shots=2)

        if not decomp.sub_goals:
            decomp = self._heuristic_fallback(query)

        decomp.raw_query = query
        return decomp

    def _is_acceptable(self, decomp: Decomposition) -> bool:
        if not (self.m_min <= len(decomp) <= self.m_max):
            return False
        if any(g.confidence < self.confidence_threshold for g in decomp.sub_goals):
            return False
        return True

    def _call_llm(self, query: str, shots: int) -> Decomposition:
        try:
            prompt = build_user_prompt(query, shots=shots)
            resp = self.llm.generate(prompt, system=DECOMPOSE_SYSTEM, json_mode=True)
            self._last_usage = resp.usage
            text = _strip_fence(resp.text)
            data = json.loads(text)
        except Exception as e:
            log.warning("decomposition LLM call failed: %s", e)
            return Decomposition(raw_query=query)
        sub_raw = data.get("sub_goals", [])
        sub_goals: list[SubGoal] = []
        for d in sub_raw:
            g = _parse_subgoal(d)
            if g is not None:
                sub_goals.append(g)
        return Decomposition(sub_goals=sub_goals, raw_query=query)

    @staticmethod
    def _heuristic_fallback(query: str) -> Decomposition:
        """spaCy-based extraction when LLM unavailable; produces typed sub-goals."""
        try:
            import spacy

            nlp = _spacy_nlp()
            doc = nlp(query)
        except Exception:
            return Decomposition(sub_goals=[RawSubGoal(description=query, op=Op.LOOKUP, confidence=0.4)])

        sub_goals: list[SubGoal] = []
        for ent in doc.ents:
            label = ent.label_
            if label in {"PERSON", "ORG", "PRODUCT", "EVENT", "WORK_OF_ART"}:
                sub_goals.append(EntitySubGoal(type=AttrType.ENTITY, value=ent.text, confidence=0.6))
            elif label == "GPE":
                sub_goals.append(GeoSubGoal(name=ent.text, confidence=0.6))
            elif label in {"DATE", "TIME"}:
                sub_goals.append(TimeSubGoal(start=ent.text, end=ent.text, confidence=0.5))
            elif label in {"MONEY", "QUANTITY", "PERCENT", "CARDINAL", "ORDINAL"}:
                num = re.search(r"-?\d+(?:\.\d+)?", ent.text)
                if num:
                    sub_goals.append(NumericSubGoal(value=float(num.group()), unit=ent.label_, confidence=0.5))
        if not sub_goals:
            sub_goals.append(RawSubGoal(description=query, confidence=0.4))
        return Decomposition(sub_goals=sub_goals, raw_query=query)


_NLP = None


def _spacy_nlp():
    global _NLP
    if _NLP is None:
        import spacy

        _NLP = spacy.load("en_core_web_sm")
    return _NLP
