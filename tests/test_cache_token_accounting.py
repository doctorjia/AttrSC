from __future__ import annotations

import pytest

from scripts.cache_token_accounting import token_savings


def test_incorrect_hits_receive_no_credit_and_all_costs_remain():
    result = token_savings(
        generation_avoided_tokens=10_000,
        correct_hit_avoided_tokens=0,
        evaluated_query_events=5,
        judge_tokens=20,
        cache_construction_tokens=10,
    )
    assert result["incorrect_hit_avoided_tokens"] == 10_000
    assert result["net_saved_tokens"] == -30
    assert result["net_tokens_saved_per_evaluated_query"] == -6


def test_denominator_includes_misses_and_empty_evaluation_is_defined():
    result = token_savings(
        generation_avoided_tokens=500,
        correct_hit_avoided_tokens=100,
        evaluated_query_events=20,
    )
    assert result["net_tokens_saved_per_evaluated_query"] == 5
    assert token_savings(
        generation_avoided_tokens=0, correct_hit_avoided_tokens=0, evaluated_query_events=0
    )["net_tokens_saved_per_evaluated_query"] == 0


def test_correct_hit_savings_cannot_exceed_gross_savings():
    with pytest.raises(ValueError, match="cannot exceed"):
        token_savings(
            generation_avoided_tokens=10,
            correct_hit_avoided_tokens=11,
            evaluated_query_events=1,
        )
