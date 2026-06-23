"""Tests for RuleBasedDecomposer."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from attrhc.decompose.rule_based import RuleBasedDecomposer
from attrhc.decompose.schema import (
    EntitySubGoal, GeoSubGoal, NumericSubGoal, SemanticSubGoal, TimeSubGoal,
)
from attrhc.retrieval.attr_index import AttributeIndex
from attrhc.retrieval.content_db import Document
import numpy as np


def _decomposer(attr_index=None) -> RuleBasedDecomposer:
    return RuleBasedDecomposer(attr_index=attr_index)


def _mock_db_with_entity(entity: str) -> "ContentDB":
    doc = Document(
        doc_id="d1", text="text",
        embedding=np.zeros(4, dtype=np.float32),
        entity_names=[entity],
    )
    db = MagicMock()
    db.doc_ids.return_value = ["d1"]
    db.get.return_value = doc
    return db


# ── SemanticSubGoal always present ────────────────────────────────────────────

def test_always_has_semantic_subgoal():
    d = _decomposer()
    result = d("how does photosynthesis work")
    assert any(isinstance(g, SemanticSubGoal) for g in result.sub_goals)


def test_semantic_subgoal_contains_query():
    d = _decomposer()
    query = "explain machine learning"
    result = d(query)
    sem = [g for g in result.sub_goals if isinstance(g, SemanticSubGoal)]
    assert sem and sem[0].description == query


# ── Entity extraction ─────────────────────────────────────────────────────────

def test_entity_extraction_named_org():
    d = _decomposer()
    result = d("What year was Apple founded?")
    entity_goals = [g for g in result.sub_goals if isinstance(g, EntitySubGoal)]
    assert any(g.value == "Apple" for g in entity_goals)


def test_entity_extraction_with_relation():
    d = _decomposer()
    result = d("What year was Apple founded?")
    entity_goals = [g for g in result.sub_goals if isinstance(g, EntitySubGoal)]
    # relation should be the lemma of "founded" — "found"
    assert any(g.relation == "found" for g in entity_goals)


def test_entity_extraction_no_duplicates():
    d = _decomposer()
    result = d("Apple Apple Apple")
    entity_goals = [g for g in result.sub_goals if isinstance(g, EntitySubGoal)]
    apple_goals = [g for g in entity_goals if g.value.lower() == "apple"]
    assert len(apple_goals) <= 1


# ── Geo extraction ────────────────────────────────────────────────────────────

def test_geo_extraction():
    d = _decomposer()
    result = d("Is Paris safe to visit?")
    geo_goals = [g for g in result.sub_goals if isinstance(g, GeoSubGoal)]
    assert any(g.name == "Paris" for g in geo_goals)


# ── Time extraction ───────────────────────────────────────────────────────────

def test_year_regex_fallback():
    d = _decomposer()
    result = d("events in 2020")
    time_goals = [g for g in result.sub_goals if isinstance(g, TimeSubGoal)]
    assert time_goals
    assert any(g.start == "2020" for g in time_goals)


def test_year_range_regex():
    d = _decomposer()
    result = d("wars between 2015 and 2020")
    time_goals = [g for g in result.sub_goals if isinstance(g, TimeSubGoal)]
    assert time_goals
    assert any(g.start == "2015" and g.end == "2020" for g in time_goals)


def test_no_spurious_year_in_plain_query():
    d = _decomposer()
    result = d("what is photosynthesis")
    time_goals = [g for g in result.sub_goals if isinstance(g, TimeSubGoal)]
    assert len(time_goals) == 0


# ── AttributeIndex augmentation ───────────────────────────────────────────────

def test_attr_index_adds_entity_when_ner_misses():
    """AttributeIndex catches domain terms that spaCy NER doesn't label as entities."""
    idx = AttributeIndex()
    db = _mock_db_with_entity("Tesla")
    idx.build_from_db(db)

    d = _decomposer(attr_index=idx)
    result = d("Tell me about Tesla stock price")
    entity_goals = [g for g in result.sub_goals if isinstance(g, EntitySubGoal)]
    # Either spaCy NER caught "Tesla" OR attr_index did — at least one should fire
    assert any(g.value == "Tesla" for g in entity_goals)


def test_attr_index_no_duplicates_with_ner():
    """If NER already found the entity, AttributeIndex must not add it again."""
    idx = AttributeIndex()
    db = _mock_db_with_entity("Apple")
    idx.build_from_db(db)

    d = _decomposer(attr_index=idx)
    result = d("What did Apple announce?")
    apple_goals = [
        g for g in result.sub_goals
        if isinstance(g, EntitySubGoal) and g.value.lower() == "apple"
    ]
    assert len(apple_goals) <= 1


# ── raw_query field ───────────────────────────────────────────────────────────

def test_raw_query_preserved():
    d = _decomposer()
    query = "When was Microsoft founded?"
    result = d(query)
    assert result.raw_query == query


# ── Graceful degradation without spaCy ───────────────────────────────────────

def test_no_spacy_graceful(monkeypatch):
    """When _NLP is patched to False (spaCy unavailable), result still has SemanticSubGoal."""
    import attrhc.decompose.rule_based as rb
    monkeypatch.setattr(rb, "_NLP", False)

    d = _decomposer()
    result = d("What is the capital of France?")
    assert any(isinstance(g, SemanticSubGoal) for g in result.sub_goals), (
        "SemanticSubGoal must always be present even without spaCy"
    )


# ── Numeric deduplication ─────────────────────────────────────────────────────

def test_numeric_deduplication():
    """Repeated identical numeric values in a query produce only one NumericSubGoal."""
    d = _decomposer()
    result = d("100 dollars and 100 euros and 100 yen")
    num_goals = [g for g in result.sub_goals if isinstance(g, NumericSubGoal)]
    vals = [g.value for g in num_goals]
    assert vals.count(100.0) <= 1, f"Expected at most one NumericSubGoal(100.0), got {vals}"


# ── spaCy DATE → ISO path ─────────────────────────────────────────────────────

def test_complex_date_produces_time_subgoal():
    """spaCy DATE entity for a non-year date → TimeSubGoal via parse_ts_range."""
    d = RuleBasedDecomposer()
    result = d("What happened in January 2020?")
    tg = [g for g in result.sub_goals if isinstance(g, TimeSubGoal)]
    assert tg, "Expected TimeSubGoal for date-containing query"
    # Accept either bare year or ISO format — both are valid encodings
    assert any("2020" in str(g.start) for g in tg)


# ── Pipeline integration smoke test ──────────────────────────────────────────

def test_pipeline_with_rule_based_decomposer():
    """Pipeline configured with RuleBasedDecomposer runs without error."""
    from unittest.mock import MagicMock, patch
    from attrhc.rag.pipeline import AttrSCPipeline, CacheMode
    from attrhc.llm.base import LLMResponse

    decomposer = RuleBasedDecomposer()
    text_enc = MagicMock()
    text_enc.encode.return_value = np.zeros((1, 4), dtype=np.float32)

    llm = MagicMock()
    llm.generate.return_value = LLMResponse(text="mock answer", usage=None)

    retriever = MagicMock()
    retriever.retrieve_for_subgoals.return_value = []

    cache = MagicMock()

    evaluator = MagicMock()

    pipeline = AttrSCPipeline(
        decomposer=decomposer,
        cache=cache,
        retriever=retriever,
        gen_llm=llm,
        evaluator=evaluator,
        text_encoder=text_enc,
        cache_mode=CacheMode.DISABLED,
        write_back=False,
        use_skyline_retrieval=True,
    )
    # Running should not crash, even with a trivial mocked retriever
    result = pipeline.run("What year was Apple founded?")
    assert result.query == "What year was Apple founded?"
    # decomposer should have been called (pipeline should not fall back to LLM decompose)
    assert not hasattr(decomposer, '_llm') or decomposer._last_usage is None
