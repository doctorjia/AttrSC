# tests/test_unified_setcover.py — GeoCoordLookup tests + unified set-cover tests
"""Tests for GeoCoordLookup (Task 0) and unified set-cover over mixed doc+cache candidates (Task 1)."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from attrhc.retrieval.geo_lookup import GeoCoordLookup
from attrhc.encoders.geo_encoder import GeoEncoder
from attrhc.decompose.schema import (
    EntitySubGoal,
    GeoSubGoal,
    NumericSubGoal,
    SemanticSubGoal,
    TimeSubGoal,
)
from attrhc.retrieval.content_db import Document
from attrhc.retrieval.set_cover import CandidateItem, phi_doc, unified_set_cover


# ── GeoCoordLookup (Task 0) ──────────────────────────────────────────────────

def test_geo_coord_lookup_returns_float_pair_or_none():
    lookup = GeoCoordLookup()
    result = lookup.lookup("Paris")
    if result is not None:
        lat, lon = result
        assert -90 <= lat <= 90
        assert -180 <= lon <= 180


def test_geo_coord_lookup_caches_result():
    lookup = GeoCoordLookup()
    r1 = lookup.lookup("London")
    r2 = lookup.lookup("London")
    assert r1 == r2


def test_geo_coord_lookup_unknown_name():
    lookup = GeoCoordLookup()
    result = lookup.lookup("xyzzy_not_a_real_place_12345")
    assert result is None


def test_geo_coord_lookup_encode_batch_produces_8d():
    lookup = GeoCoordLookup()
    enc = GeoEncoder()
    embs = lookup.encode_batch(["Paris", "London"], enc)
    assert len(embs) == 2
    for emb in embs:
        assert emb.shape == (8,)


def test_geo_coord_lookup_encode_batch_consistent_space():
    """Encoding with known lat/lon directly and via lookup give same xyz component."""
    lookup = GeoCoordLookup()
    enc = GeoEncoder()
    coords = lookup.lookup("Paris")
    if coords is None:
        pytest.skip("network unavailable")
    lat, lon = coords
    direct = enc.encode(lat=lat, lon=lon, name="Paris")
    batch_result = lookup.encode_batch(["Paris"], enc)[0]
    np.testing.assert_allclose(direct, batch_result, atol=1e-6)


# ── helpers ───────────────────────────────────────────────────────────────────

def _doc(doc_id, text, embedding, *, entity_embs=(), time_ranges=(), numeric_vals=(), geo_embs=()):
    return Document(
        doc_id=doc_id,
        text=text,
        embedding=np.asarray(embedding, dtype=np.float32),
        entity_embs=list(entity_embs),
        time_ranges=list(time_ranges),
        numeric_vals=list(numeric_vals),
        geo_embs=list(geo_embs),
    )


# ── CandidateItem ─────────────────────────────────────────────────────────────

def test_candidate_item_doc():
    doc = _doc("d1", "hello", [1.0, 0.0])
    item = CandidateItem(source="doc", doc_ids=["d1"], _doc=doc)
    assert item.source == "doc"
    assert item.doc_ids == ["d1"]
    assert item._doc is doc


# ── phi_doc ─────────────────────────────────────────────────────────────────

def test_phi_doc_semantic():
    doc = _doc("d1", "hello", [1.0, 0.0])
    sg = SemanticSubGoal(description="hello", confidence=1.0)
    sg_emb = np.array([0.9, 0.1], dtype=np.float32)
    score = phi_doc(doc, sg, sg_emb)
    assert score is not None
    assert 0.0 <= score <= 1.0


def test_phi_doc_semantic_no_emb_returns_none():
    doc = _doc("d1", "hello", [1.0, 0.0])
    sg = SemanticSubGoal(description="hello", confidence=1.0)
    assert phi_doc(doc, sg, None) is None


def test_phi_doc_entity_with_entity_embs():
    ent_emb = np.array([1.0, 0.0] * 32, dtype=np.float32)  # dim=64 >= _TEXT_DIM_MIN
    doc = _doc("d1", "Alice info", [1.0] + [0.0] * 63, entity_embs=[ent_emb])
    sg = EntitySubGoal(type="entity", value="Alice", confidence=1.0)
    sg_emb = np.array([0.99, 0.01] * 32, dtype=np.float32)
    score = phi_doc(doc, sg, sg_emb)
    assert score is not None and score > 0.5


def test_phi_doc_entity_falls_back_to_text_emb():
    # No entity_embs: falls back to doc.embedding cosine
    emb = np.array([1.0] + [0.0] * 63, dtype=np.float32)
    doc = _doc("d1", "hello", emb)
    sg = EntitySubGoal(type="entity", value="Alice", confidence=1.0)
    sg_emb = np.array([1.0] + [0.0] * 63, dtype=np.float32)
    score = phi_doc(doc, sg, sg_emb)
    assert score is not None and score > 0.9


def test_phi_doc_time_perfect_match():
    ts0 = datetime(2020, 1, 1, tzinfo=timezone.utc).timestamp()
    ts1 = datetime(2021, 1, 1, tzinfo=timezone.utc).timestamp()
    doc = _doc("d1", "2020 event", [1.0, 0.0], time_ranges=[(ts0, ts1)])
    sg = TimeSubGoal(start="2020", end="2021", confidence=1.0)
    score = phi_doc(doc, sg, None)
    assert score is not None and score > 0.9


def test_phi_doc_time_no_ranges_returns_none():
    doc = _doc("d1", "hello", [1.0, 0.0])
    sg = TimeSubGoal(start="2020", end="2021", confidence=1.0)
    assert phi_doc(doc, sg, None) is None


def test_phi_doc_numeric_exact():
    doc = _doc("d1", "42 items", [1.0, 0.0], numeric_vals=[42.0])
    sg = NumericSubGoal(value=42.0, unit="", confidence=1.0)
    score = phi_doc(doc, sg, None)
    assert score == 1.0


def test_phi_doc_numeric_no_vals_returns_none():
    doc = _doc("d1", "hello", [1.0, 0.0])
    sg = NumericSubGoal(value=42.0, unit="", confidence=1.0)
    assert phi_doc(doc, sg, None) is None


# ── unified_set_cover ─────────────────────────────────────────────────────────

def test_set_cover_picks_covering_doc():
    emb_a = np.array([1.0] + [0.0] * 63, dtype=np.float32)
    emb_b = np.array([0.0] + [1.0] + [0.0] * 62, dtype=np.float32)
    query_emb = np.array([1.0] + [0.0] * 63, dtype=np.float32)

    doc1 = _doc("d1", "alice", emb_a, entity_embs=[emb_a])
    doc2 = _doc("d2", "other", emb_b)

    sg = EntitySubGoal(type="entity", value="Alice", confidence=1.0)
    c1 = CandidateItem(source="doc", doc_ids=["d1"], _doc=doc1)
    c2 = CandidateItem(source="doc", doc_ids=["d2"], _doc=doc2)

    selected = unified_set_cover(
        [c1, c2], [sg], {0: emb_a}, query_emb,
        top_k=2, theta_tau=0.5, theta_omega=0.0,
    )
    assert any(item.doc_ids == ["d1"] for item in selected)


def test_set_cover_fills_with_omega_when_no_coverage():
    emb = np.array([1.0] + [0.0] * 63, dtype=np.float32)
    query_emb = np.array([1.0] + [0.0] * 63, dtype=np.float32)
    doc = _doc("d1", "hello", emb)
    sg = EntitySubGoal(type="entity", value="Alice", confidence=1.0)
    c1 = CandidateItem(source="doc", doc_ids=["d1"], _doc=doc)

    # theta_tau=0.99 so nothing covers — but item still included via omega fill
    selected = unified_set_cover(
        [c1], [sg], {0: emb}, query_emb,
        top_k=1, theta_tau=0.99, theta_omega=0.0,
    )
    assert len(selected) == 1


def test_set_cover_empty_candidates():
    query_emb = np.array([1.0, 0.0], dtype=np.float32)
    sg = SemanticSubGoal(description="hello", confidence=1.0)
    selected = unified_set_cover([], [sg], {0: np.array([1.0, 0.0])}, query_emb, top_k=5)
    assert selected == []


def test_set_cover_respects_top_k():
    emb = np.array([1.0] + [0.0] * 63, dtype=np.float32)
    query_emb = emb.copy()
    docs = [_doc(f"d{i}", f"doc {i}", emb) for i in range(10)]
    cands = [CandidateItem(source="doc", doc_ids=[d.doc_id], _doc=d) for d in docs]
    sg = SemanticSubGoal(description="hello", confidence=1.0)
    selected = unified_set_cover(cands, [sg], {0: emb}, query_emb, top_k=3, theta_omega=0.0)
    assert len(selected) == 3


# ── SkylineRetriever.get_doc_candidates ─────────────────────────────────────

from attrhc.retrieval.content_db import ContentDB
from attrhc.retrieval.skyline_retriever import SkylineRetriever


def _make_retriever(docs: list):
    """Build a SkylineRetriever with given docs, no real encoder needed."""
    dim = docs[0].embedding.shape[0] if docs else 2
    db = ContentDB(dim=dim)
    for doc in docs:
        db.add_attributed(doc)
    return SkylineRetriever(db=db, encoder=None, theta_tau=0.5, theta_omega=0.0)


def test_get_doc_candidates_returns_candidate_items():
    emb = np.array([1.0] + [0.0] * 63, dtype=np.float32)
    docs = [_doc(f"d{i}", f"doc {i}", emb) for i in range(5)]
    retr = _make_retriever(docs)
    items = retr.get_doc_candidates(emb, top_k=3)
    assert len(items) == 3
    assert all(item.source == "doc" for item in items)
    assert all(len(item.doc_ids) == 1 for item in items)
    assert all(item._doc is not None for item in items)


def test_get_doc_candidates_empty_db():
    db = ContentDB(dim=64)
    retr = SkylineRetriever(db=db, encoder=None, theta_tau=0.5, theta_omega=0.0)
    items = retr.get_doc_candidates(np.zeros(64, dtype=np.float32), top_k=5)
    assert items == []


# ── AttrHC.get_cache_candidates ──────────────────────────────────────────────

from attrhc.cache import AttrHC
from attrhc.cache.entry import AttrPayload, CacheEntry


def _make_cache_with_entry(query: str, q_emb: np.ndarray, entity_val: str, entity_emb: np.ndarray):
    cache = AttrHC(max_capacity=100, theta_tau=0.5, theta_omega=0.0)
    entry = CacheEntry(
        query=query,
        answer="test answer",
        query_embedding=q_emb,
        evidence_ids=["doc_a"],
        confidence=0.9,
    )
    from attrhc.decompose.schema import AttrType
    entry.add_attribute(
        AttrType.ENTITY,
        AttrPayload(value=entity_val, embedding=entity_emb, raw_text=entity_val),
    )
    cache.insert(entry)
    return cache


def test_get_cache_candidates_returns_items():
    emb = np.array([1.0] + [0.0] * 63, dtype=np.float32)
    cache = _make_cache_with_entry("Alice director", emb, "Alice", emb)
    sg = EntitySubGoal(type="entity", value="Alice", confidence=1.0)
    items = cache.get_cache_candidates([sg], emb, top_k=5)
    assert len(items) == 1
    assert items[0].source == "cache"
    assert items[0].doc_ids == ["doc_a"]
    assert items[0]._entry is not None


def test_get_cache_candidates_empty_cache():
    cache = AttrHC(max_capacity=100)
    emb = np.array([1.0, 0.0], dtype=np.float32)
    sg = SemanticSubGoal(description="test", confidence=1.0)
    items = cache.get_cache_candidates([sg], emb, top_k=5)
    assert items == []


def test_get_cache_candidates_phi_omega_ordering():
    """Entry with matching attribute type ranks above unrelated entry."""
    emb_a = np.array([1.0] + [0.0] * 63, dtype=np.float32)
    emb_b = np.array([0.0] + [1.0] + [0.0] * 62, dtype=np.float32)
    query_emb = emb_a.copy()

    from attrhc.decompose.schema import AttrType
    cache = AttrHC(max_capacity=100, theta_tau=0.3, theta_omega=0.0)

    # Entry A: has matching entity payload, high entity phi
    entry_a = CacheEntry(query="Alice q", answer="ans_a", query_embedding=emb_a,
                         evidence_ids=["doc_a"], confidence=0.9)
    entry_a.add_attribute(AttrType.ENTITY, AttrPayload(value="Alice", embedding=emb_a, raw_text="Alice"))
    cache.insert(entry_a)

    # Entry B: no entity payload, low phi for EntitySubGoal
    entry_b = CacheEntry(query="Bob q", answer="ans_b", query_embedding=emb_b,
                         evidence_ids=["doc_b"], confidence=0.9)
    cache.insert(entry_b)

    sg = EntitySubGoal(type="entity", value="Alice", confidence=1.0)
    items = cache.get_cache_candidates([sg], query_emb, top_k=2)
    assert items[0].doc_ids == ["doc_a"]


# ── Pipeline integration ─────────────────────────────────────────────────────

from unittest.mock import MagicMock
from attrhc.rag.pipeline import AttrHCPipeline, CacheMode


def _make_pipeline(cache_mode=CacheMode.ENABLED):
    """Build a minimal pipeline with mock LLM/evaluator."""
    emb_dim = 64
    emb = np.zeros(emb_dim, dtype=np.float32)
    emb[0] = 1.0

    db = ContentDB(dim=emb_dim)
    doc = _doc("d1", "Alice directed it", emb, entity_embs=[emb])
    db.add_attributed(doc)

    retr = SkylineRetriever(db=db, encoder=None, theta_tau=0.5, theta_omega=0.0)

    from attrhc.cache.entry import AttrPayload, CacheEntry
    cache = AttrHC(max_capacity=100, theta_tau=0.5, theta_omega=0.0)

    # Inject a cache entry with doc_ids
    entry = CacheEntry(
        query="Who directed Alice?",
        answer="Bob",
        query_embedding=emb,
        evidence_ids=["d1"],
        confidence=0.9,
    )
    from attrhc.decompose.schema import AttrType
    entry.add_attribute(
        AttrType.ENTITY,
        AttrPayload(value="Alice", embedding=emb, raw_text="Alice"),
    )
    cache.insert(entry)

    mock_decomposer = MagicMock()
    from attrhc.decompose.schema import Decomposition
    mock_decomp = Decomposition(
        sub_goals=[EntitySubGoal(type="entity", value="Alice", confidence=1.0)],
        raw_query="Who directed Alice?",
    )
    mock_decomposer.return_value = mock_decomp
    mock_decomposer._last_usage = {}

    mock_llm = MagicMock()
    mock_resp = MagicMock()
    mock_resp.text = "Bob"
    mock_resp.usage = {}
    mock_llm.generate.return_value = mock_resp

    mock_eval = MagicMock()
    from attrhc.evaluator import EvalReport, ASRReport
    mock_eval.evaluate.return_value = EvalReport(
        asr=ASRReport(asr=0.9, hcvr=0.8, overall=0.85, per_goal=[])
    )
    mock_eval._last_usage = {}

    mock_text_enc = MagicMock()
    mock_text_enc.encode.return_value = [emb]

    pipeline = AttrHCPipeline(
        decomposer=mock_decomposer,
        cache=cache,
        retriever=retr,
        gen_llm=mock_llm,
        evaluator=mock_eval,
        text_encoder=mock_text_enc,
        cache_mode=cache_mode,
        top_k=5,
        write_back=False,
        soft_top_k=0,
    )
    return pipeline


def test_pipeline_run_cache_none_when_disabled():
    pipeline = _make_pipeline(cache_mode=CacheMode.DISABLED)
    result = pipeline.run("Who directed Alice?")
    assert result.state == "cache_none"


def test_pipeline_run_state_is_valid():
    pipeline = _make_pipeline(cache_mode=CacheMode.ENABLED)
    result = pipeline.run("Who directed Alice?")
    assert result.state in ("cache_all", "cache_partial", "cache_none")
