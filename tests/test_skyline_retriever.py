"""Tests for SkylineRetriever."""
import numpy as np
import pytest

from attrhc.retrieval.content_db import ContentDB, Document
from attrhc.retrieval.skyline_retriever import SkylineRetriever
from attrhc.decompose.schema import AttrType, EntitySubGoal, TimeSubGoal


def _make_db(vecs: list[np.ndarray]) -> ContentDB:
    db = ContentDB(dim=vecs[0].shape[0])
    for i, v in enumerate(vecs):
        db.add(f"doc{i}", f"text {i}", v)
    return db


class _FakeEncoder:
    def encode(self, texts):
        return np.zeros((len(texts), 4), dtype=np.float32)


def _unit(v: list) -> np.ndarray:
    a = np.array(v, dtype=np.float32)
    return a / (np.linalg.norm(a) + 1e-9)


def test_retrieve_for_subgoals_covers_all():
    """Each sub-goal should be covered by at least one returned doc."""
    # doc0 is similar to sg0; doc1 is similar to sg1
    sg0_emb = _unit([1, 0, 0, 0])
    sg1_emb = _unit([0, 1, 0, 0])
    query_emb = _unit([1, 1, 0, 0])

    doc0_emb = _unit([0.9, 0.1, 0, 0])  # close to sg0
    doc1_emb = _unit([0.1, 0.9, 0, 0])  # close to sg1
    doc2_emb = _unit([0, 0, 1, 0])       # off-topic

    db = _make_db([doc0_emb, doc1_emb, doc2_emb])
    retr = SkylineRetriever(db=db, encoder=_FakeEncoder(), theta_tau=0.5, theta_omega=0.0)

    sg0 = EntitySubGoal(type=AttrType.ENTITY, value="A")
    sg1 = EntitySubGoal(type=AttrType.ENTITY, value="B")
    sg_embs = {0: sg0_emb, 1: sg1_emb}

    hits = retr.retrieve_for_subgoals([sg0, sg1], sg_embs, query_emb, top_k=4)
    doc_ids = {d.doc_id for d, _ in hits}
    assert "doc0" in doc_ids, "sg0-covering doc should be returned"
    assert "doc1" in doc_ids, "sg1-covering doc should be returned"


def test_retrieve_respects_top_k():
    vecs = [_unit([float(i), 0, 0, 0]) for i in range(1, 11)]
    db = _make_db(vecs)
    retr = SkylineRetriever(db=db, encoder=_FakeEncoder(), theta_tau=0.0, theta_omega=0.0)
    sg = EntitySubGoal(type=AttrType.ENTITY, value="X")
    hits = retr.retrieve_for_subgoals([sg], {0: _unit([1, 0, 0, 0])}, _unit([1, 0, 0, 0]), top_k=3)
    assert len(hits) <= 3


def test_time_subgoal_uses_semantic_only():
    """TIME sub-goals with low-dim encoding fall back to omega-only coverage."""
    text_emb = _unit([1, 0, 0, 0])
    db = _make_db([text_emb])
    retr = SkylineRetriever(db=db, encoder=_FakeEncoder(), theta_tau=0.5, theta_omega=0.0)

    sg = TimeSubGoal(type=AttrType.TIME, start="2020", end="2021")
    # 3-dim time encoding — mismatches 4-dim doc space → semantic-only
    time_emb = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    hits = retr.retrieve_for_subgoals([sg], {0: time_emb}, text_emb, top_k=2)
    assert len(hits) >= 1  # should still return a doc via semantic fallback


def test_empty_db_returns_empty():
    db = ContentDB(dim=4)
    retr = SkylineRetriever(db=db, encoder=_FakeEncoder())
    sg = EntitySubGoal(type=AttrType.ENTITY, value="X")
    hits = retr.retrieve_for_subgoals([sg], {0: _unit([1, 0, 0, 0])}, _unit([1, 0, 0, 0]))
    assert hits == []


def test_no_subgoals_returns_dense_fallback():
    vecs = [_unit([float(i), 0, 0, 0]) for i in range(1, 4)]
    db = _make_db(vecs)
    retr = SkylineRetriever(db=db, encoder=_FakeEncoder())
    hits = retr.retrieve_for_subgoals([], {}, _unit([1, 0, 0, 0]), top_k=2)
    # No sub-goals → dense fallback
    assert len(hits) <= 2


def test_typed_phi_time_uses_jaccard():
    """TIME sub-goal uses Jaccard/containment on doc.time_ranges."""
    from datetime import datetime, timezone
    from attrhc.decompose.schema import TimeSubGoal

    ts0 = datetime(2020, 1, 1, tzinfo=timezone.utc).timestamp()
    ts1 = datetime(2021, 1, 1, tzinfo=timezone.utc).timestamp()

    db = ContentDB(dim=4)
    doc_match = Document("d_match", "event in 2020", _unit([1, 0, 0, 0]))
    doc_match.time_ranges = [(ts0, ts1)]   # full-year range
    doc_other = Document("d_no", "other doc", _unit([0, 1, 0, 0]))
    # doc_other has no time_ranges

    db.add_attributed(doc_match)
    db.add_attributed(doc_other)

    retr = SkylineRetriever(db=db, encoder=_FakeEncoder(), theta_tau=0.1, theta_omega=0.0)
    sg = TimeSubGoal(start="2020", end="2021")
    sg_emb = np.array([0.5, 0.5, 0.5], dtype=np.float32)  # low-dim (irrelevant for TIME)

    hits = retr.retrieve_for_subgoals([sg], {0: sg_emb}, _unit([1, 0, 0, 0]), top_k=4)
    doc_ids = [d.doc_id for d, _ in hits]
    assert "d_match" in doc_ids, "doc with matching time_range should be retrieved"


def test_typed_phi_numeric_uses_proximity():
    """NUMERIC sub-goal uses proximity 1/(1+|Δ|) over doc.numeric_vals."""
    from attrhc.decompose.schema import NumericSubGoal

    db = ContentDB(dim=4)
    doc_exact = Document("d_exact", "revenue 100", _unit([1, 0, 0, 0]))
    doc_exact.numeric_vals = [100.0]
    doc_far = Document("d_far", "revenue 9999", _unit([0, 1, 0, 0]))
    doc_far.numeric_vals = [9999.0]

    db.add_attributed(doc_exact)
    db.add_attributed(doc_far)

    retr = SkylineRetriever(db=db, encoder=_FakeEncoder(), theta_tau=0.5, theta_omega=0.0)
    sg = NumericSubGoal(value=100.0)
    sg_emb = np.array([1.0, 0.0, 0.0], dtype=np.float32)  # low-dim dummy

    hits = retr.retrieve_for_subgoals([sg], {0: sg_emb}, _unit([1, 0, 0, 0]), top_k=4)
    doc_ids = [d.doc_id for d, _ in hits]
    assert "d_exact" in doc_ids, "doc with exact numeric value should be retrieved"


def test_typed_phi_entity_uses_entity_embs():
    """ENTITY sub-goal uses max cosine over doc.entity_embs."""
    from attrhc.decompose.schema import EntitySubGoal, AttrType

    apple_emb = _unit([1, 0, 0, 0])
    google_emb = _unit([0, 1, 0, 0])
    goal_emb = _unit([0.95, 0.05, 0, 0])   # close to apple

    db = ContentDB(dim=4)
    doc_apple = Document("d_apple", "Apple Inc", _unit([0.5, 0.5, 0, 0]))
    doc_apple.entity_embs = [apple_emb]
    doc_google = Document("d_google", "Google LLC", _unit([0.5, 0.5, 0, 0]))
    doc_google.entity_embs = [google_emb]

    db.add_attributed(doc_apple)
    db.add_attributed(doc_google)

    retr = SkylineRetriever(db=db, encoder=_FakeEncoder(), theta_tau=0.7, theta_omega=0.0)
    sg = EntitySubGoal(type=AttrType.ENTITY, value="Apple")

    # top_k=1: only the set-cover pick (d_apple) should appear, not omega-fill d_google
    hits = retr.retrieve_for_subgoals([sg], {0: goal_emb}, _unit([1, 0, 0, 0]), top_k=1)
    assert len(hits) == 1
    assert hits[0][0].doc_id == "d_apple", "set-cover should prefer the Apple doc"


def test_typed_phi_fallback_when_no_enrichment():
    """When doc has no typed attrs, phi falls back to text cosine."""
    from attrhc.decompose.schema import EntitySubGoal, AttrType

    goal_emb = _unit([1, 0, 0, 0])
    db = ContentDB(dim=4)
    db.add("d0", "relevant doc", _unit([0.95, 0.05, 0, 0]))   # no entity_embs

    retr = SkylineRetriever(db=db, encoder=_FakeEncoder(), theta_tau=0.5, theta_omega=0.0)
    sg = EntitySubGoal(type=AttrType.ENTITY, value="test")
    hits = retr.retrieve_for_subgoals([sg], {0: goal_emb}, _unit([1, 0, 0, 0]), top_k=2)
    assert len(hits) >= 1, "should still retrieve via text-cosine fallback"


def test_set_cover_picks_minimum_docs():
    """A single doc covering both sub-goals should be preferred over two separate docs."""
    sg0_emb = _unit([1, 0, 0, 0])
    sg1_emb = _unit([0, 1, 0, 0])
    query_emb = _unit([1, 1, 0, 0])

    # doc0 covers both sg0 and sg1 well; doc1/doc2 cover only one each
    doc_both = _unit([0.8, 0.8, 0, 0])
    doc_sg0  = _unit([1.0, 0.0, 0, 0])
    doc_sg1  = _unit([0.0, 1.0, 0, 0])

    db = _make_db([doc_both, doc_sg0, doc_sg1])
    retr = SkylineRetriever(db=db, encoder=_FakeEncoder(), theta_tau=0.5, theta_omega=0.0)

    sg0 = EntitySubGoal(type=AttrType.ENTITY, value="A")
    sg1 = EntitySubGoal(type=AttrType.ENTITY, value="B")
    hits = retr.retrieve_for_subgoals([sg0, sg1], {0: sg0_emb, 1: sg1_emb}, query_emb, top_k=3)

    # doc0 (doc_both) should be the first pick (covers 2 sub-goals in one doc)
    assert hits[0][0].doc_id == "doc0"


def test_retrieve_ranks_by_omega_within_skyline():
    """Within Pareto skyline, results are ordered by ω (highest first)."""
    import numpy as np
    from attrhc.retrieval.content_db import ContentDB
    from attrhc.retrieval.skyline_retriever import SkylineRetriever
    from attrhc.decompose.schema import AttrType, EntitySubGoal

    dim = 4
    db = ContentDB(dim=dim)
    # doc_a: perfect semantic match with query
    emb_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    # doc_b: lower semantic match (cosine ≈ 0.707)
    emb_b = np.array([0.707, 0.707, 0.0, 0.0], dtype=np.float32)
    emb_b = emb_b / np.linalg.norm(emb_b)
    db.add("doc_a", "text about revenue", emb_a)
    db.add("doc_b", "Apple Inc revenue text", emb_b)

    class _Enc:
        def encode(self, texts):
            return [emb_a] * len(texts)

    retr = SkylineRetriever(db=db, encoder=_Enc())
    sg = EntitySubGoal(type=AttrType.ENTITY, value="Apple")
    results = retr.retrieve_for_subgoals([sg], {0: emb_a}, emb_a, top_k=2)

    assert len(results) >= 1
    # doc_a has cosine 1.0 with query emb_a — must rank first
    assert results[0][0].doc_id == "doc_a"
    # returned score is ω (not a combined score)
    assert results[0][1] <= 1.0
