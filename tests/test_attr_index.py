"""Tests for AttributeIndex keyword-to-attribute lookup table."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from attrhc.decompose.schema import AttrType, EntitySubGoal, GeoSubGoal
from attrhc.retrieval.attr_index import AttributeIndex, _normalize
from attrhc.retrieval.content_db import Document
import numpy as np


def _mock_doc(doc_id: str, text: str = "text",
              entity_names: list[str] | None = None,
              geo_names: list[str] | None = None) -> Document:
    doc = Document(
        doc_id=doc_id,
        text=text,
        embedding=np.zeros(4, dtype=np.float32),
        entity_names=entity_names or [],
        geo_names=geo_names or [],
    )
    return doc


def _mock_db(*docs: Document):
    db = MagicMock()
    db.doc_ids.return_value = [d.doc_id for d in docs]
    db.get.side_effect = {d.doc_id: d for d in docs}.get
    return db


# ── normalize helper ──────────────────────────────────────────────────────────

def test_normalize_strips_punctuation():
    assert _normalize("Apple Inc.") == "apple inc"

def test_normalize_lowercases():
    assert _normalize("New York") == "new york"

def test_normalize_collapses_whitespace():
    assert _normalize("  foo   bar  ") == "foo bar"


# ── build_from_db ─────────────────────────────────────────────────────────────

def test_build_indexes_entity_names():
    doc = _mock_doc("d1", entity_names=["Apple"])
    db = _mock_db(doc)
    idx = AttributeIndex()
    idx.build_from_db(db)
    assert len(idx) >= 1  # at least Apple


def test_build_indexes_geo_names():
    doc = _mock_doc("d1", geo_names=["Paris"])
    db = _mock_db(doc)
    idx = AttributeIndex()
    idx.build_from_db(db)
    assert idx.get_doc_ids(AttrType.GEO, "Paris") == {"d1"}


def test_build_deduplicates_same_entity():
    doc1 = _mock_doc("d1", entity_names=["Tesla"])
    doc2 = _mock_doc("d2", entity_names=["Tesla"])
    db = _mock_db(doc1, doc2)
    idx = AttributeIndex()
    idx.build_from_db(db)
    assert idx.get_doc_ids(AttrType.ENTITY, "Tesla") == {"d1", "d2"}


def test_build_skips_none_doc():
    db = MagicMock()
    db.doc_ids.return_value = ["missing"]
    db.get.return_value = None
    idx = AttributeIndex()
    idx.build_from_db(db)
    assert len(idx) == 0


# ── match_query ───────────────────────────────────────────────────────────────

def test_match_returns_entity_subgoal():
    doc = _mock_doc("d1", entity_names=["Apple"])
    db = _mock_db(doc)
    idx = AttributeIndex()
    idx.build_from_db(db)
    results = idx.match_query("What did Apple announce?")
    entity_goals = [g for g in results if isinstance(g, EntitySubGoal)]
    assert any(g.value == "Apple" for g in entity_goals)


def test_match_returns_geo_subgoal():
    doc = _mock_doc("d1", geo_names=["Paris"])
    db = _mock_db(doc)
    idx = AttributeIndex()
    idx.build_from_db(db)
    results = idx.match_query("Is Paris safe to visit?")
    geo_goals = [g for g in results if isinstance(g, GeoSubGoal)]
    assert any(g.name == "Paris" for g in geo_goals)


def test_match_longest_entity_first():
    """"New York" should match before "York" is matched separately."""
    doc = _mock_doc("d1", entity_names=["New York", "York"])
    db = _mock_db(doc)
    idx = AttributeIndex()
    idx.build_from_db(db)
    results = idx.match_query("New York weather")
    values = [g.value for g in results if isinstance(g, EntitySubGoal)]
    assert "New York" in values
    # "York" should NOT appear as a separate match (consumed by "new york")
    assert values.count("York") == 0


def test_match_empty_index_returns_empty():
    idx = AttributeIndex()
    assert idx.match_query("anything") == []


def test_match_no_overlap_returns_empty():
    doc = _mock_doc("d1", entity_names=["Tesla"])
    db = _mock_db(doc)
    idx = AttributeIndex()
    idx.build_from_db(db)
    results = idx.match_query("how does photosynthesis work")
    assert results == []


# ── get_doc_ids ───────────────────────────────────────────────────────────────

def test_get_doc_ids_entity():
    doc = _mock_doc("d1", entity_names=["Google"])
    db = _mock_db(doc)
    idx = AttributeIndex()
    idx.build_from_db(db)
    assert "d1" in idx.get_doc_ids(AttrType.ENTITY, "Google")


def test_get_doc_ids_unknown_key():
    idx = AttributeIndex()
    assert idx.get_doc_ids(AttrType.ENTITY, "unknown") == set()


# ── len ───────────────────────────────────────────────────────────────────────

def test_len_empty():
    assert len(AttributeIndex()) == 0
