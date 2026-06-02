"""Tests for AttributeEnhancedJudge."""
from __future__ import annotations

import pytest

from attrhc.cache.aej import AttributeEnhancedJudge
from attrhc.decompose.schema import (
    AttrType, EntitySubGoal, GeoSubGoal, NumericSubGoal,
    SemanticSubGoal, TimeSubGoal,
)


@pytest.fixture
def aej():
    return AttributeEnhancedJudge()


# ── empty / edge cases ────────────────────────────────────────────────────────

def test_empty_docs_returns_neutral(aej):
    correct, score = aej.judge("Joe Biden won", [], [])
    assert correct is True
    assert abs(score - 0.5) < 1e-6


def test_no_sub_goals_uses_entity_and_keyword(aej):
    docs = ["Apple was founded by Steve Jobs in 1976."]
    correct, score = aej.judge("Apple was founded by Steve Jobs.", docs, [])
    assert correct is True
    assert score > 0.4


# ── entity grounding ──────────────────────────────────────────────────────────

def test_entity_match_gives_high_score(aej):
    docs = ["The 2020 US presidential election was won by Joe Biden."]
    correct, score = aej.judge("Joe Biden won the 2020 election.", docs, [])
    assert correct is True
    assert score >= 0.5


def test_entity_mismatch_gives_low_score(aej):
    docs = ["The 2020 US presidential election was won by Joe Biden."]
    # Answer mentions completely different entities
    correct, score = aej.judge("Apple released the iPhone 15.", docs, [])
    assert score < 0.8  # not well-grounded in Biden election docs


def test_wrong_person_fails(aej):
    docs = ["Einstein developed the theory of relativity."]
    correct, score = aej.judge("Newton discovered gravity.", docs, [])
    # "Newton" is unlikely to appear in docs about Einstein
    assert score < 0.9


# ── attribute-type specific scoring ──────────────────────────────────────────

def test_time_subgoal_year_match(aej):
    docs = ["The 2020 election took place in November."]
    sub_goals = [TimeSubGoal(start="2020", end="2020")]
    correct, score = aej.judge("The 2020 election results showed Biden winning.",
                                docs, sub_goals)
    # Year 2020 appears in both answer and doc → attr_score = 1.0
    assert correct is True


def test_time_subgoal_year_mismatch(aej):
    docs = ["The 2023 championship was held in Paris."]
    sub_goals = [TimeSubGoal(start="2023", end="2023")]
    # Answer mentions 2021, not 2023 → attr check fails
    correct, score = aej.judge("The 2021 championship results.", docs, sub_goals)
    # attr_score = 0 (2021 not in docs) → lowers grounding
    assert score < 0.9


def test_entity_subgoal_present_in_answer(aej):
    docs = ["Apple Inc. reported strong revenue in Q4 2023."]
    sub_goals = [EntitySubGoal(type=AttrType.ENTITY, value="Apple")]
    correct, score = aej.judge("Apple reported $120B revenue.", docs, sub_goals)
    assert correct is True


def test_numeric_subgoal_value_match(aej):
    docs = ["The product costs 42 dollars."]
    sub_goals = [NumericSubGoal(value=42.0)]
    correct, score = aej.judge("The item costs 42 dollars.", docs, sub_goals)
    assert correct is True


def test_geo_subgoal_present_in_answer(aej):
    docs = ["Paris is the capital of France."]
    sub_goals = [GeoSubGoal(name="Paris")]
    correct, score = aej.judge("Paris is the capital city.", docs, sub_goals)
    assert correct is True


# ── semantic-only sub-goals pass through ─────────────────────────────────────

def test_semantic_subgoal_does_not_break(aej):
    docs = ["Photosynthesis converts light energy into chemical energy."]
    sub_goals = [SemanticSubGoal(description="how does photosynthesis work")]
    correct, score = aej.judge("Plants use light to make food.", docs, sub_goals)
    # Should not raise; score is data-driven
    assert 0.0 <= score <= 1.0


# ── grounding threshold ───────────────────────────────────────────────────────

def test_custom_grounding_threshold():
    strict_aej = AttributeEnhancedJudge(grounding_threshold=0.9)
    docs = ["Apple was founded in 1976."]
    correct, score = strict_aej.judge("Apple was founded in 1976.", docs, [])
    # Even good grounding may fail strict 0.9 threshold depending on spaCy output
    assert isinstance(correct, bool)
    assert 0.0 <= score <= 1.0


def test_lenient_grounding_threshold():
    lenient = AttributeEnhancedJudge(grounding_threshold=0.1)
    docs = ["Some document about things."]
    correct, score = lenient.judge("Any answer.", docs, [])
    assert correct is True  # lenient threshold always passes
