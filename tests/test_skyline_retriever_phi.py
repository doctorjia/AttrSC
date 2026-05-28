import numpy as np
import pytest
from attrhc.retrieval.content_db import ContentDB, Document
from attrhc.retrieval.skyline_retriever import (
    SkylineRetriever, _key_terms, _phi_attr_vector, _phi_pres_vector, _pareto_skyline,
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


from unittest.mock import MagicMock


def test_retrieve_for_subgoals_presence_boosts_rank():
    """A doc mentioning the entity name should rank above an equally semantic doc without it."""
    from attrhc.decompose.schema import AttrType
    dim = 4
    db = ContentDB(dim=dim)

    # Both docs have same embedding (identical semantics)
    emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    doc_mention = _make_doc("mention", "Apple Inc is headquartered in Cupertino.", entity_embs=[emb])
    doc_silent  = _make_doc("silent",  "A technology company reported strong results.", entity_embs=[emb])

    db.add_attributed(doc_mention)
    db.add_attributed(doc_silent)

    enc = MagicMock()
    enc.encode = MagicMock(return_value=[emb])
    retr = SkylineRetriever(db=db, encoder=enc, theta_omega=0.0, alpha=0.15)

    sg = EntitySubGoal(value="Apple Inc", type=AttrType.ENTITY)
    q_emb = emb.copy()
    results = retr.retrieve_for_subgoals([sg], {0: emb}, q_emb, top_k=2)

    ids = [d.doc_id for d, _ in results]
    assert ids[0] == "mention", f"Expected 'mention' first, got {ids}"


def test_pareto_skyline_excludes_dominated():
    """A doc dominated in all three dims must not be in skyline."""
    omega = np.array([0.9, 0.5], dtype=np.float32)
    attr  = np.array([1.0, 0.5], dtype=np.float32)
    pres  = np.array([1.0, 0.5], dtype=np.float32)
    mask = _pareto_skyline(omega, attr, pres)
    assert mask[0] == True
    assert mask[1] == False


def test_pareto_skyline_keeps_tradeoffs():
    """Docs with different strengths are all non-dominated."""
    omega = np.array([0.9, 0.5, 0.5], dtype=np.float32)
    attr  = np.array([0.5, 1.0, 0.5], dtype=np.float32)
    pres  = np.array([0.5, 0.5, 1.0], dtype=np.float32)
    mask = _pareto_skyline(omega, attr, pres)
    assert mask.all()
