"""Keyword-to-attribute lookup table built from enriched ContentDB.

Populated once at indexing time; used at query time for rule-based sub-goal
extraction without any LLM or API call.

Sources indexed:
  - doc.entity_names: named entities extracted by DocEnricher (spaCy NER)
  - doc.geo_names: geo names (GPE/LOC) extracted by DocEnricher
  - noun chunks from doc.text: covers domain terms ("photosynthesis",
    "mortgage rate") that spaCy NER does not classify as named entities
"""
from __future__ import annotations

import re
import threading
from typing import TYPE_CHECKING

from ..decompose.schema import AttrType, EntitySubGoal, GeoSubGoal, SubGoal

if TYPE_CHECKING:
    from .content_db import ContentDB

_NLP_INDEX = None
_NLP_INDEX_LOCK = threading.Lock()


def _get_nlp_for_index():
    global _NLP_INDEX
    if _NLP_INDEX is None:
        with _NLP_INDEX_LOCK:
            if _NLP_INDEX is None:
                try:
                    import spacy
                    # Parser for noun chunks only; NER already done during enrichment
                    _NLP_INDEX = spacy.load("en_core_web_sm", disable=["ner"])
                except Exception:
                    _NLP_INDEX = False
    return _NLP_INDEX if _NLP_INDEX is not False else None


def _normalize(value: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", value.lower())).strip()


class AttributeIndex:
    """Maps attribute keywords → (canonical text, doc_ids).

    Build once from an enriched ContentDB; then use match_query() at
    query time for O(|index|) sub-goal extraction with no API calls.
    """

    def __init__(self) -> None:
        # norm_key → (canonical_text, set[doc_id])
        self._entity_map: dict[str, tuple[str, set[str]]] = {}
        self._geo_map: dict[str, tuple[str, set[str]]] = {}

    # ------------------------------------------------------------------
    # Build

    def build_from_db(self, db: "ContentDB") -> None:
        """Populate index from all enriched documents in ContentDB.

        Indexes:
        - Named entities (doc.entity_names from spaCy NER)
        - Geo names (doc.geo_names from spaCy GPE/LOC)
        - Noun chunks from doc.text (domain terms without LLM)
        """
        nlp = _get_nlp_for_index()
        for doc_id in db.doc_ids():
            doc = db.get(doc_id)
            if doc is None:
                continue
            for name in getattr(doc, "entity_names", []):
                self._add_entity(name, doc_id)
            for name in getattr(doc, "geo_names", []):
                self._add_geo(name, doc_id)
            if nlp is not None:
                try:
                    sdoc = nlp(doc.text[:10000])
                    for chunk in sdoc.noun_chunks:
                        txt = chunk.text.strip()
                        if 3 <= len(txt) <= 60:
                            self._add_entity(txt, doc_id)
                except Exception:
                    pass

    def _add_entity(self, name: str, doc_id: str) -> None:
        key = _normalize(name)
        if key and len(key) >= 3:
            if key not in self._entity_map:
                self._entity_map[key] = (name, set())
            self._entity_map[key][1].add(doc_id)

    def _add_geo(self, name: str, doc_id: str) -> None:
        key = _normalize(name)
        if not key:
            return
        if key not in self._geo_map:
            self._geo_map[key] = (name, set())
        self._geo_map[key][1].add(doc_id)

    # ------------------------------------------------------------------
    # Query

    def match_query(self, query: str) -> list[SubGoal]:
        """Return sub-goals for query tokens matching stored keywords.

        Longest-match-first to avoid partial overlaps (e.g. "New York"
        before "York"). Only EntitySubGoal and GeoSubGoal are returned;
        time/numeric are handled by regex in RuleBasedDecomposer.

        Queries with no matches return an empty list — the caller adds
        a SemanticSubGoal as catch-all. Tier 1 hard gate then passes
        all cache entries (pure cosine at Tier 2), matching GPTCache
        behavior for purely semantic queries.
        """
        q_lower = query.lower()
        matched: list[SubGoal] = []
        seen: set[str] = set()

        for key, (canonical, _) in sorted(
            self._entity_map.items(), key=lambda x: -len(x[0])
        ):
            if (
                re.search(r"\b" + re.escape(key) + r"\b", q_lower) is not None
                and key not in seen
                and not any(w in seen for w in key.split())
            ):
                matched.append(
                    EntitySubGoal(type=AttrType.ENTITY, value=canonical, confidence=0.8)
                )
                seen.add(key)
                for word in key.split():
                    seen.add(word)

        for key, (canonical, _) in sorted(
            self._geo_map.items(), key=lambda x: -len(x[0])
        ):
            if (
                re.search(r"\b" + re.escape(key) + r"\b", q_lower) is not None
                and key not in seen
                and not any(w in seen for w in key.split())
            ):
                matched.append(GeoSubGoal(name=canonical, confidence=0.8))
                seen.add(key)
                for word in key.split():
                    seen.add(word)

        return matched

    def get_doc_ids(self, attr_type: AttrType, key: str) -> set[str]:
        """Return doc_ids where the given attribute keyword appears."""
        norm = _normalize(key)
        if attr_type == AttrType.ENTITY:
            return self._entity_map.get(norm, ("", set()))[1]
        if attr_type == AttrType.GEO:
            return self._geo_map.get(norm, ("", set()))[1]
        return set()

    def __len__(self) -> int:
        return len(self._entity_map) + len(self._geo_map)

    def __repr__(self) -> str:
        return (
            f"AttributeIndex(entities={len(self._entity_map)}, "
            f"geo={len(self._geo_map)})"
        )
