"""Tests for RuleBasedDecomposer.

The AttributeIndex / Document / attrhc.rag.pipeline imports from the
legacy tree have been removed in the no-RAG refactor (see
``docs/superpowers/specs/2026-08-18-attrsc-no-rag-refactor-design.md``).
Tests that depend on AttributeIndex are skipped. The pipeline integration
smoke test is rewritten to use ``attrsc.pipeline.AttrSCPipeline``.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from attrsc.decompose.rule_based import RuleBasedDecomposer
from attrsc.decompose.schema import (
    EntitySubGoal,
    GeoSubGoal,
    NumericSubGoal,
    SemanticSubGoal,
    TimeSubGoal,
)

# AttributeIndex lives under deprecated/attrhc in the refactor; the no-RAG
# pipeline does not augment RuleBasedDecomposer with an external index.
attrsc_no_attr_index = pytest.mark.skip(
    reason="AttributeIndex removed in the no-RAG refactor; lives under deprecated/attrhc."
)


def _decomposer(attr_index=None) -> RuleBasedDecomposer:
    # attr_index is preserved on the constructor signature for backwards
    # compatibility but is ignored — RuleBasedDecomposer is pure (NER only).
    return RuleBasedDecomposer(attr_index=attr_index)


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


# ── AttributeIndex augmentation (skipped — removed) ──────────────────────────


@attrsc_no_attr_index
def test_attr_index_adds_entity_when_ner_misses():
    """AttributeIndex catches domain terms that spaCy NER doesn't label as entities."""
    pytest.skip("AttributeIndex removed in the no-RAG refactor.")


@attrsc_no_attr_index
def test_attr_index_no_duplicates_with_ner():
    """If NER already found the entity, AttributeIndex must not add it again."""
    pytest.skip("AttributeIndex removed in the no-RAG refactor.")


# ── raw_query field ───────────────────────────────────────────────────────────


def test_raw_query_preserved():
    d = _decomposer()
    query = "When was Microsoft founded?"
    result = d(query)
    assert result.raw_query == query


# ── Graceful degradation without spaCy ───────────────────────────────────────


def test_no_spacy_graceful(monkeypatch):
    """When _NLP is patched to False (spaCy unavailable), result still has SemanticSubGoal."""
    import attrsc.decompose.rule_based as rb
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


def test_pipeline_with_rule_based_decomposer(tmp_path):
    """Pipeline configured with RuleBasedDecomposer runs without error."""
    from attrsc.llm.base import HashEchoLLM
    from attrsc.persistence import JSONStore
    from attrsc.pipeline import AttrSCPipeline

    store = JSONStore(tmp_path / "cache.json")
    pipeline = AttrSCPipeline(
        llm=HashEchoLLM(),
        cache_store=store,
        decomposer=RuleBasedDecomposer(),
    )
    result = pipeline.run("What year was Apple founded?")
    assert result.answer is not None
    assert result.cache_hit is False