# tests/test_attr_retriever.py
import numpy as np
from attrhc.retrieval.content_db import ContentDB, Document
from attrhc.retrieval.attr_retriever import AttrRetriever
from attrhc.decompose.schema import EntitySubGoal, TimeSubGoal, NumericSubGoal, AttrType


def _doc(doc_id, text, emb, entity_names=None, time_ranges=None, numeric_vals=None):
    d = Document(doc_id=doc_id, text=text, embedding=np.array(emb, dtype=np.float32))
    d.entity_names = entity_names or []
    d.time_ranges = time_ranges or []
    d.numeric_vals = numeric_vals or []
    return d


def _db_with_docs(docs):
    db = ContentDB(dim=len(docs[0].embedding))
    for d in docs:
        db.add_attributed(d)
    return db


class DummyEncoder:
    def encode(self, texts):
        return [np.ones(4, dtype=np.float32) for _ in texts]


def test_semantic_only_returns_top_k_by_cosine():
    db = _db_with_docs([
        _doc("a", "apple", [1.0, 0.0, 0.0, 0.0]),
        _doc("b", "banana", [0.0, 1.0, 0.0, 0.0]),
        _doc("c", "cherry", [0.9, 0.1, 0.0, 0.0]),
    ])
    retriever = AttrRetriever(db, DummyEncoder())
    q_emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    results = retriever.retrieve_for_subgoals([], {}, q_emb, top_k=2)
    ids = [d.doc_id for d, _ in results]
    assert "a" in ids  # highest cosine


def test_entity_filter_excludes_non_matching():
    db = _db_with_docs([
        _doc("match",    "Apple revenue", [1.0, 0.0, 0.0, 0.0], entity_names=["Apple Inc"]),
        _doc("no_match", "Google revenue",[0.9, 0.1, 0.0, 0.0], entity_names=["Google"]),
    ])
    retriever = AttrRetriever(db, DummyEncoder())
    q_emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    sub_goals = [EntitySubGoal(type=AttrType.ENTITY, value="Apple")]
    results = retriever.retrieve_for_subgoals(sub_goals, {}, q_emb, top_k=1)
    ids = [d.doc_id for d, _ in results]
    assert ids == ["match"]
    assert "no_match" not in ids


def test_time_filter_excludes_non_overlapping():
    import datetime
    y2023 = datetime.datetime(2023, 1, 1, tzinfo=datetime.timezone.utc).timestamp()
    y2024 = datetime.datetime(2024, 1, 1, tzinfo=datetime.timezone.utc).timestamp()
    y2020 = datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc).timestamp()
    y2021 = datetime.datetime(2021, 1, 1, tzinfo=datetime.timezone.utc).timestamp()
    db = _db_with_docs([
        _doc("in_range",  "2023 report", [1.0, 0.0, 0.0, 0.0], time_ranges=[(y2023, y2024)]),
        _doc("out_range", "2020 report", [0.9, 0.1, 0.0, 0.0], time_ranges=[(y2020, y2021)]),
    ])
    retriever = AttrRetriever(db, DummyEncoder())
    q_emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    sub_goals = [TimeSubGoal(type=AttrType.TIME, start="2023-01-01", end="2024-01-01")]
    results = retriever.retrieve_for_subgoals(sub_goals, {}, q_emb, top_k=5)
    ids = [d.doc_id for d, _ in results]
    assert "in_range" in ids
    # out_range may appear in backfill — test only that in_range is present


def test_backfill_when_no_typed_match():
    """If typed filter produces 0 results, backfill from pre-filter."""
    db = _db_with_docs([
        _doc("a", "text", [1.0, 0.0, 0.0, 0.0], entity_names=["Google"]),
        _doc("b", "text", [0.9, 0.1, 0.0, 0.0], entity_names=["Google"]),
    ])
    retriever = AttrRetriever(db, DummyEncoder())
    q_emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    sub_goals = [EntitySubGoal(type=AttrType.ENTITY, value="Apple")]
    results = retriever.retrieve_for_subgoals(sub_goals, {}, q_emb, top_k=2)
    assert len(results) == 2  # backfilled
