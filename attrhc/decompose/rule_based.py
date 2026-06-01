"""Rule-based query decomposer — no LLM, no API calls, <50ms per query.

Extraction pipeline:
  1. spaCy NER → EntitySubGoal (with head/relation/tail), GeoSubGoal,
                 TimeSubGoal, NumericSubGoal
  2. Regex fallback → TimeSubGoal (year / year-range) if NER found none
  3. AttributeIndex.match_query() → additional sub-goals from doc keywords
     (covers domain terms like "photosynthesis" that NER misses)
  4. SemanticSubGoal(description=query) — always appended as catch-all

When a query matches neither NER entities nor AttributeIndex keywords,
only SemanticSubGoal is produced.  Tier 1 of lookup_two_tier() is then
a no-op (all cache entries pass), and Tier 2 pure cosine decides — the
same behaviour as GPTCache, but without false-positive risk from typed
queries (because those queries ARE typed and go through the hard gate).
"""
from __future__ import annotations

import logging
import re
import threading
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from .schema import (
    AttrType,
    Decomposition,
    EntitySubGoal,
    GeoSubGoal,
    NumericSubGoal,
    SemanticSubGoal,
    SubGoal,
    TimeSubGoal,
)
if TYPE_CHECKING:
    from ..retrieval.attr_index import AttributeIndex

log = logging.getLogger(__name__)

_YEAR_RANGE_RE = re.compile(r"\b(\d{4})\s*(?:[-–]|to|and)\s*(\d{4})\b")
_YEAR_RE = re.compile(r"\b(1[0-9]{3}|2[0-9]{3})\b")
_WH_WORDS = frozenset({"what", "when", "where", "who", "which", "how", "why", "whom"})

# spaCy NER labels that map to entity sub-goals
_ENTITY_LABELS = {"PERSON", "ORG", "PRODUCT", "EVENT", "WORK_OF_ART", "NORP", "FAC"}
# spaCy NER labels that map to geo sub-goals
_GEO_LABELS = {"GPE", "LOC"}
# spaCy NER labels that map to time sub-goals
_TIME_LABELS = {"DATE", "TIME"}
# spaCy NER labels that map to numeric sub-goals
_NUM_LABELS = {"MONEY", "QUANTITY", "PERCENT", "CARDINAL", "ORDINAL"}

_NLP = None
_NLP_LOCK = threading.Lock()


def _get_nlp():
    global _NLP
    if _NLP is None:
        with _NLP_LOCK:
            if _NLP is None:
                try:
                    import spacy
                    _NLP = spacy.load("en_core_web_sm")
                except Exception as exc:
                    log.warning("spaCy en_core_web_sm unavailable (%s); NER disabled", exc)
                    _NLP = False
    return _NLP if _NLP is not False else None


def _relation_tail(spacy_doc) -> tuple[str | None, str | None]:
    """Extract (predicate_verb_lemma, question_focus_word) via dep parse."""
    relation = next(
        (t.lemma_ for t in spacy_doc if t.dep_ == "ROOT" and t.pos_ == "VERB"),
        None,
    )
    tail = next(
        (
            t.text.lower()
            for t in spacy_doc
            if t.tag_ in ("WP", "WRB") or t.text.lower() in _WH_WORDS
        ),
        None,
    )
    return relation, tail


class RuleBasedDecomposer:
    """Drop-in replacement for Decomposer.__call__() without LLM.

    Parameters
    ----------
    attr_index : AttributeIndex | None
        Pre-built keyword lookup table from document enrichment.
        When provided, augments NER with domain-term matching so that
        queries about "photosynthesis" or "mortgage rate" can be routed
        to the correct cached entry even when spaCy NER misses them.
    """

    def __init__(self, attr_index: "AttributeIndex | None" = None) -> None:
        self.attr_index = attr_index
        self._last_usage: dict | None = None

    def __call__(self, query: str) -> Decomposition:
        # Lazy import avoids circular: decompose.__init__ → rule_based → retrieval.__init__ → cache
        from ..retrieval.doc_enricher import parse_ts_range

        sub_goals: list[SubGoal] = []
        seen: set[str] = set()  # normalized entity strings already added

        nlp = _get_nlp()

        # ── 1. spaCy NER ──────────────────────────────────────────────────
        time_found = False
        seen_nums: set[float] = set()  # deduplicate numeric sub-goals
        if nlp is not None:
            sdoc = nlp(query)
            relation, tail = _relation_tail(sdoc)
            for ent in sdoc.ents:
                txt = ent.text.strip()
                if not txt:
                    continue
                lbl = ent.label_
                if lbl in _ENTITY_LABELS:
                    norm = txt.lower()
                    if norm not in seen:
                        sub_goals.append(
                            EntitySubGoal(
                                type=AttrType.ENTITY,
                                value=txt,
                                relation=relation,
                                tail=tail,
                                confidence=0.85,
                            )
                        )
                        seen.add(norm)
                elif lbl in _GEO_LABELS:
                    norm = txt.lower()
                    if norm not in seen:
                        sub_goals.append(GeoSubGoal(name=txt, confidence=0.85))
                        seen.add(norm)
                elif lbl in _TIME_LABELS:
                    if not time_found:
                        yr_range_m = _YEAR_RANGE_RE.search(txt)
                        if yr_range_m:
                            # e.g. spaCy gives "between 2015 and 2020" — keep raw years
                            y1, y2 = yr_range_m.group(1), yr_range_m.group(2)
                            sub_goals.append(
                                TimeSubGoal(
                                    start=min(y1, y2),
                                    end=max(y1, y2),
                                    confidence=0.8,
                                )
                            )
                            time_found = True
                        elif re.fullmatch(r"\d{4}", txt.strip()):
                            # pure 4-digit year — keep raw string
                            sub_goals.append(
                                TimeSubGoal(
                                    start=txt.strip(),
                                    end=txt.strip(),
                                    confidence=0.8,
                                )
                            )
                            time_found = True
                        else:
                            ts = parse_ts_range(txt)
                            if ts is not None:
                                sub_goals.append(
                                    TimeSubGoal(
                                        start=datetime.fromtimestamp(ts[0], tz=timezone.utc).isoformat(),
                                        end=datetime.fromtimestamp(ts[1], tz=timezone.utc).isoformat(),
                                        confidence=0.8,
                                    )
                                )
                                time_found = True
                elif lbl in _NUM_LABELS:
                    m = re.search(r"-?\d+(?:\.\d+)?", txt)
                    if m:
                        float_val = float(m.group())
                        if float_val not in seen_nums:
                            seen_nums.add(float_val)
                            sub_goals.append(
                                NumericSubGoal(value=float_val, confidence=0.7)
                            )

        # ── 2. Regex time fallback (year / year-range) if NER found none ──
        if not time_found:
            m = _YEAR_RANGE_RE.search(query)
            if m:
                y1, y2 = m.group(1), m.group(2)
                sub_goals.append(
                    TimeSubGoal(start=min(y1, y2), end=max(y1, y2), confidence=0.75)
                )
                time_found = True
            else:
                m = _YEAR_RE.search(query)
                if m:
                    sub_goals.append(
                        TimeSubGoal(start=m.group(1), end=m.group(1), confidence=0.70)
                    )
                    time_found = True

        # ── 3. AttributeIndex keyword lookup ─────────────────────────────
        if self.attr_index is not None:
            for sg in self.attr_index.match_query(query):
                if isinstance(sg, EntitySubGoal):
                    if sg.value.lower() not in seen:
                        sub_goals.append(sg)
                        seen.add(sg.value.lower())
                elif isinstance(sg, GeoSubGoal) and sg.name:
                    if sg.name.lower() not in seen:
                        sub_goals.append(sg)
                        seen.add(sg.name.lower())
                else:
                    sub_goals.append(sg)

        # ── 4. Semantic catch-all (always present) ────────────────────────
        sub_goals.append(SemanticSubGoal(description=query, confidence=1.0))

        return Decomposition(sub_goals=sub_goals, raw_query=query)
