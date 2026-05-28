import numpy as np
import pytest
from attrhc.retrieval.content_db import ContentDB, Document
from attrhc.retrieval.skyline_retriever import (
    SkylineRetriever, _key_terms, _phi_attr_vector, _phi_pres_vector,
)
from attrhc.decompose.schema import EntitySubGoal, TimeSubGoal, NumericSubGoal, AttrType


def _make_doc(doc_id, text, entity_embs=None, time_ranges=None, numeric_vals=None):
    d = Document(doc_id=doc_id, text=text, embedding=np.zeros(4, dtype=np.float32))
    d.entity_embs = entity_embs or []
    d.time_ranges = time_ranges or []
    d.numeric_vals = numeric_vals or []
    d.geo_embs = []
    return d


def test_key_terms_entity():
    sg = EntitySubGoal(type=AttrType.ENTITY, value="Apple Inc")
    terms = _key_terms([sg])
    assert "apple inc" in terms


def test_key_terms_time_extracts_year():
    sg = TimeSubGoal(start="2023-01-01", end="2023-12-31")
    terms = _key_terms([sg])
    assert "2023" in terms
    assert not any(len(t) > 4 for t in terms)  # no month/day noise


def test_key_terms_numeric():
    sg = NumericSubGoal(value=42.0, unit=None)
    terms = _key_terms([sg])
    assert "42" in terms


def test_phi_attr_vector_entity_match():
    sg = EntitySubGoal(type=AttrType.ENTITY, value="Apple")
    doc_with = _make_doc("a", "text", entity_embs=[np.zeros(4)])
    doc_without = _make_doc("b", "text")
    result = _phi_attr_vector([doc_with, doc_without], [sg])
    assert result[0] == 1.0
    assert result[1] == 0.0


def test_phi_attr_vector_mixed_types():
    # Two sub-goals: entity + time. Doc has entity only → 0.5.
    sgs = [EntitySubGoal(type=AttrType.ENTITY, value="X"), TimeSubGoal(start="2023", end="2023")]
    doc = _make_doc("a", "text", entity_embs=[np.zeros(4)])
    result = _phi_attr_vector([doc], sgs)
    assert result[0] == pytest.approx(0.5)


def test_phi_pres_vector_hit():
    terms = ["apple", "2023"]
    doc_hit = _make_doc("a", "Apple reported record revenue in 2023.")
    doc_miss = _make_doc("b", "Microsoft had a good year.")
    result = _phi_pres_vector([doc_hit, doc_miss], terms)
    assert result[0] == pytest.approx(1.0)
    assert result[1] == pytest.approx(0.0)


def test_phi_pres_vector_partial():
    terms = ["apple", "2023"]
    doc = _make_doc("a", "Apple made announcements.")  # only "apple" matches
    result = _phi_pres_vector([doc], terms)
    assert result[0] == pytest.approx(0.5)


def test_phi_pres_vector_no_terms():
    # SemanticSubGoal has no key terms → default 1.0
    result = _phi_pres_vector([_make_doc("a", "anything")], [])
    assert result[0] == pytest.approx(1.0)
