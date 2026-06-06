import numpy as np
import pytest
from attrhc.retrieval.content_db import ContentDB, Document
from attrhc.retrieval.skyline_retriever import (
    SkylineRetriever, _key_terms, _phi_attr_vector, _phi_pres_vector, _pareto_skyline,
)
from attrhc.decompose.schema import EntitySubGoal, TimeSubGoal, NumericSubGoal, AttrType


def _make_doc(doc_id, text, entity_embs=None, time_ranges=None, numeric_vals=None,
              entity_names=None, geo_names=None, embedding=None):
    d = Document(doc_id=doc_id, text=text,
                 embedding=embedding if embedding is not None else np.zeros(4, dtype=np.float32))
    d.entity_embs = entity_embs or []
    d.time_ranges = time_ranges or []
    d.numeric_vals = numeric_vals or []
    d.geo_embs = []
    d.entity_names = entity_names or []
    d.geo_names = geo_names or []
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


def test_phi_attr_vector_entity_similarity():
    """Doc whose entity_emb matches sg_emb should score higher than mismatched."""
    sg = EntitySubGoal(type=AttrType.ENTITY, value="Apple")
    sg_emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    doc_match    = _make_doc("a", "text", entity_embs=[np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)])
    doc_mismatch = _make_doc("b", "text", entity_embs=[np.array([-1.0, 0.0, 0.0, 0.0], dtype=np.float32)])
    doc_empty    = _make_doc("c", "text")  # no entity_embs
    result = _phi_attr_vector([doc_match, doc_mismatch, doc_empty], [sg], {0: sg_emb})
    assert result[0] == pytest.approx(1.0)        # cos=1 → 1.0
    assert result[1] == pytest.approx(0.0)        # cos=-1 → 0.0
    assert result[2] == pytest.approx(0.0)        # no entity_embs and no entity_names → 0


def test_phi_attr_vector_entity_fallback_substring():
    """When sg_emb is missing, fall back to substring on entity_names."""
    sg = EntitySubGoal(type=AttrType.ENTITY, value="Apple Inc")
    doc_hit  = _make_doc("a", "t", entity_names=["Apple Inc"])
    doc_miss = _make_doc("b", "t", entity_names=["Microsoft"])
    result = _phi_attr_vector([doc_hit, doc_miss], [sg])   # no sg_embeddings
    assert result[0] == pytest.approx(1.0)
    assert result[1] == pytest.approx(0.0)


def test_phi_attr_vector_mixed_types():
    """Two sub-goals: entity + numeric. Doc matches entity (1.0) but not numeric (0.0) → mean=0.5."""
    sg_e = EntitySubGoal(type=AttrType.ENTITY, value="X")
    sg_n = NumericSubGoal(value=42.0, unit=None)
    e_emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    doc = _make_doc("a", "text", entity_embs=[e_emb], numeric_vals=[10.0])
    result = _phi_attr_vector([doc], [sg_e, sg_n], {0: e_emb})
    assert result[0] == pytest.approx(0.5)


def test_phi_attr_vector_semantic_only_neutral():
    """Query with only SemanticSubGoal → φ_attr is neutral (1.0 for all)."""
    from attrhc.decompose.schema import SemanticSubGoal
    sg = SemanticSubGoal(description="some intent")
    doc = _make_doc("a", "text")
    result = _phi_attr_vector([doc], [sg], {0: np.zeros(4, dtype=np.float32)})
    assert result[0] == pytest.approx(1.0)


def test_phi_attr_vector_numeric_match_tolerance():
    sg = NumericSubGoal(value=100.0, unit=None)
    doc_exact = _make_doc("a", "t", numeric_vals=[100.0])
    doc_close = _make_doc("b", "t", numeric_vals=[103.0])  # within 5%
    doc_far   = _make_doc("c", "t", numeric_vals=[150.0])
    result = _phi_attr_vector([doc_exact, doc_close, doc_far], [sg])
    assert result[0] == pytest.approx(1.0)
    assert result[1] == pytest.approx(1.0)
    assert result[2] == pytest.approx(0.0)


def test_phi_pres_vector_hit():
    """Typed terms → substring match on doc.text."""
    sgs = [EntitySubGoal(type=AttrType.ENTITY, value="apple"),
           TimeSubGoal(start="2023", end="2023")]
    doc_hit  = _make_doc("a", "Apple reported record revenue in 2023.")
    doc_miss = _make_doc("b", "Microsoft had a good year.")
    result = _phi_pres_vector([doc_hit, doc_miss], sgs)
    assert result[0] == pytest.approx(1.0)
    assert result[1] == pytest.approx(0.0)


def test_phi_pres_vector_partial():
    sgs = [EntitySubGoal(type=AttrType.ENTITY, value="apple"),
           TimeSubGoal(start="2023", end="2023")]
    doc = _make_doc("a", "Apple made announcements.")  # only "apple" matches
    result = _phi_pres_vector([doc], sgs)
    assert result[0] == pytest.approx(0.5)


def test_phi_pres_vector_empty_subgoals():
    """No sub-goals → default 1.0 (don't penalize)."""
    result = _phi_pres_vector([_make_doc("a", "anything")], [])
    assert result[0] == pytest.approx(1.0)


def test_phi_pres_vector_semantic_uses_embedding():
    """SemanticSubGoal contributes via cosine(sg_emb, doc.embedding)."""
    from attrhc.decompose.schema import SemanticSubGoal
    sg = SemanticSubGoal(description="some intent")
    sg_emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    doc_sim   = _make_doc("a", "text", embedding=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    doc_anti  = _make_doc("b", "text", embedding=np.array([-1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    q_emb = sg_emb.copy()
    result = _phi_pres_vector([doc_sim, doc_anti], [sg], {0: sg_emb}, q_emb)
    assert result[0] == pytest.approx(1.0)   # cos=1 → 1.0
    assert result[1] == pytest.approx(0.0)   # cos=-1 → 0.0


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
    retr = SkylineRetriever(db=db, encoder=enc, theta_omega=0.0)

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
