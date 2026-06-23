"""DEPRECATED for production — AEJ is ablation-only in AttrSC v5
(`docs/AttrSC_design_v5.md` §2.2.6).

Reason: AEJ is a zero-LLM correctness oracle used to generate training
labels for the v4 online learner (PerEntryOnlineLearner). v5 removes the
online learner; the production τ(e, q) threshold is closed-form and does
not need AEJ labels.

Kept in place because `experiments/exp_v7_main.py` (Path 1 / Path 2
ablation paths) and `attrhc.cache.online_learner` (warmup calibration)
still call `AttributeEnhancedJudge`. Do not use in new code.

---

Attribute-Enhanced Judge (AEJ) — zero-LLM correctness oracle for RAG cache
(historical reference).

Uses spaCy NER + fuzzy noun-chunk matching against retrieved documents to
determine whether a cached answer is well-supported for a new query.

Grounding score formula:
    grounding = w_ent  * entity_score   (spaCy NER, WRatio fuzzy)
              + w_kw   * keyword_score  (noun chunks, partial_ratio fuzzy)
              + w_attr * attribute_score (typed sub-goal values vs answer+docs)

correct = grounding >= grounding_threshold  (default 0.50)
"""
from __future__ import annotations

import logging
import re
import warnings
from typing import TYPE_CHECKING

warnings.warn(
    "attrhc.cache.aej is DEPRECATED for production — AEJ is ablation-only "
    "in AttrSC v5 (see docs/AttrSC_design_v5.md §2.2.6).",
    DeprecationWarning,
    stacklevel=2,
)

from rapidfuzz import fuzz

if TYPE_CHECKING:
    from ..decompose.schema import SubGoal

log = logging.getLogger(__name__)

_ENTITY_TYPES = frozenset({
    "PERSON", "ORG", "GPE", "LOC", "PRODUCT",
    "DATE", "TIME", "MONEY", "PERCENT", "CARDINAL",
})

_NLP = None


def _get_nlp():
    global _NLP
    if _NLP is None:
        try:
            import spacy
            _NLP = spacy.load("en_core_web_sm")
        except Exception as exc:
            log.warning("spaCy unavailable: %s — AEJ will return neutral scores", exc)
            _NLP = False
    return _NLP if _NLP is not False else None


def _extract_entities(text: str, nlp) -> list[str]:
    doc = nlp(text[:2000])
    return [ent.text for ent in doc.ents if ent.label_ in _ENTITY_TYPES]


def _extract_keywords(text: str, nlp) -> list[str]:
    doc = nlp(text[:2000])
    return [chunk.text.lower() for chunk in doc.noun_chunks if len(chunk.text) >= 3]


def _fuzzy_overlap(source: list[str], reference: list[str], threshold: int) -> float:
    """Fraction of source items that fuzzy-match at least one item in reference."""
    if not source:
        return 0.5  # no claims to verify → neutral
    if not reference:
        return 0.0  # claims exist but nothing to compare against
    matched = sum(
        1 for s in source
        if any(fuzz.WRatio(s, r) >= threshold for r in reference)
    )
    return matched / len(source)


class AttributeEnhancedJudge:
    """Correctness oracle for RAG cache: checks answer grounding in retrieved docs.

    No additional LLM call. Runs spaCy NER + fuzzy matching.
    Intended to replace LLM-as-judge in vCache-style online learning.
    """

    def __init__(
        self,
        entity_weight: float = 0.45,
        keyword_weight: float = 0.30,
        attr_weight: float = 0.25,
        entity_fuzz_threshold: int = 85,
        keyword_fuzz_threshold: int = 80,
        grounding_threshold: float = 0.50,
    ) -> None:
        self.w_ent = entity_weight
        self.w_kw = keyword_weight
        self.w_attr = attr_weight
        self.ent_thr = entity_fuzz_threshold
        self.kw_thr = keyword_fuzz_threshold
        self.grounding_thr = grounding_threshold

    def judge(
        self,
        cached_answer: str,
        retrieved_docs: list[str],
        sub_goals: list["SubGoal"],
    ) -> tuple[bool, float]:
        """Return (correct, grounding_score ∈ [0,1]).

        correct=True  means cached answer is well-supported by retrieved docs.
        correct=False means key claims in the answer are not grounded.

        When retrieved_docs is empty (retrieval failed), returns (True, 0.5)
        — neutral, does not penalize the entry.
        """
        # Defensive: CRAG stores some answers as int/float in JSON
        cached_answer = str(cached_answer) if not isinstance(cached_answer, str) else cached_answer
        retrieved_docs = [str(d) if not isinstance(d, str) else d for d in retrieved_docs]

        if not retrieved_docs:
            # No docs to verify against → reject (conservative default).
            # Previous "True, 0.5" silently accepted any cache hit when
            # retrieval failed, inflating hit rate under broken retriever.
            return False, 0.0

        nlp = _get_nlp()
        if nlp is None:
            # spaCy unavailable: fall back to attribute-only scoring
            attr = self._attribute_score(cached_answer, sub_goals,
                                         " ".join(retrieved_docs))
            score = attr
            return score >= self.grounding_thr, score

        doc_text = " ".join(retrieved_docs)

        ans_entities = _extract_entities(cached_answer, nlp)
        ans_keywords = _extract_keywords(cached_answer, nlp)
        ref_entities = _extract_entities(doc_text, nlp)
        ref_keywords = _extract_keywords(doc_text, nlp)

        entity_score = _fuzzy_overlap(ans_entities, ref_entities, self.ent_thr)
        keyword_score = _fuzzy_overlap(ans_keywords, ref_keywords, self.kw_thr)
        attr_score = self._attribute_score(cached_answer, sub_goals, doc_text)

        grounding = (self.w_ent * entity_score
                     + self.w_kw * keyword_score
                     + self.w_attr * attr_score)
        return grounding >= self.grounding_thr, float(grounding)

    # ── attribute-type specific scoring ──────────────────────────────────────

    def _attribute_score(
        self,
        answer: str,
        sub_goals: list["SubGoal"],
        doc_text: str,
    ) -> float:
        """Check that typed attribute values from sub_goals appear in both
        the cached answer and the retrieved doc text.

        Catches critical mismatches: e.g. sub_goal says "2023" but cached
        answer says "2021", or entity in sub_goal not present in answer.
        """
        from ..decompose.schema import (
            TimeSubGoal, NumericSubGoal, EntitySubGoal, GeoSubGoal,
        )
        checks, passed = 0, 0
        for g in sub_goals:
            if isinstance(g, TimeSubGoal) and g.start:
                year = g.start[:4]
                checks += 1
                if (re.search(r"\b" + year + r"\b", answer) and
                        re.search(r"\b" + year + r"\b", doc_text)):
                    passed += 1
            elif isinstance(g, NumericSubGoal) and g.value is not None:
                val_str = (str(int(g.value))
                           if g.value == int(g.value) else str(g.value))
                checks += 1
                if val_str in answer and val_str in doc_text:
                    passed += 1
            elif isinstance(g, (EntitySubGoal, GeoSubGoal)):
                name = getattr(g, "value", None) or getattr(g, "name", None)
                if name:
                    checks += 1
                    name_lower = name.lower()
                    if (fuzz.partial_ratio(name_lower, answer.lower()) >= 80
                            and fuzz.partial_ratio(name_lower, doc_text.lower()) >= 80):
                        passed += 1
        return (passed / checks) if checks > 0 else 0.5
