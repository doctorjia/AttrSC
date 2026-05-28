"""Tests for offline synthetic QA generation."""
import json
import numpy as np
import pytest
from unittest.mock import MagicMock
from attrhc.offline.synthetic_qa import generate_synthetic_qa, warmup_cache_from_db
from attrhc.retrieval.content_db import ContentDB, Document


def _make_doc(doc_id, text):
    d = Document(doc_id=doc_id, text=text, embedding=np.zeros(4, dtype=np.float32))
    d.entity_embs = []
    d.time_ranges = []
    d.numeric_vals = []
    d.geo_embs = []
    return d


def _make_llm(qa_pairs: list[tuple[str, str]]):
    llm = MagicMock()
    resp = MagicMock()
    resp.text = json.dumps([{"question": q, "answer": a} for q, a in qa_pairs])
    llm.generate.return_value = resp
    return llm


def test_generate_synthetic_qa_returns_pairs():
    doc = _make_doc("d1", "Apple was founded in 1976 by Steve Jobs.")
    llm = _make_llm([("Who founded Apple?", "Steve Jobs"), ("When was Apple founded?", "1976")])
    pairs = generate_synthetic_qa(doc, llm, n_questions=2)
    assert len(pairs) == 2
    assert pairs[0] == ("Who founded Apple?", "Steve Jobs")


def test_generate_synthetic_qa_invalid_json_returns_empty():
    doc = _make_doc("d1", "some text")
    llm = MagicMock()
    resp = MagicMock()
    resp.text = "not json at all"
    llm.generate.return_value = resp
    pairs = generate_synthetic_qa(doc, llm)
    assert pairs == []


def test_warmup_cache_from_db_inserts_entries():
    from attrhc.cache.attrhc import AttrHC
    from attrhc.decompose.schema import Decomposition, EntitySubGoal, AttrType

    db = ContentDB(dim=4)
    db.add_attributed(_make_doc("d1", "Apple was founded by Steve Jobs."))

    cache = AttrHC()
    assert len(cache.entries) == 0

    decomposer = MagicMock()
    sg = EntitySubGoal(type=AttrType.ENTITY, value="Steve Jobs")
    decomposer.return_value = Decomposition(sub_goals=[sg], raw_query="Who founded Apple?")
    decomposer._last_usage = {}

    text_enc = MagicMock()
    text_enc.encode.return_value = [np.zeros(4, dtype=np.float32)]

    llm = _make_llm([("Who founded Apple?", "Steve Jobs")])

    inserted = warmup_cache_from_db(db, cache, decomposer, text_enc, llm, n_questions_per_doc=1)
    assert inserted == 1
    assert len(cache.entries) == 1
    entry = next(iter(cache.entries.values()))
    assert entry.query == "Who founded Apple?"
    assert entry.answer == "Steve Jobs"
    assert entry.evidence_ids == ["d1"]
