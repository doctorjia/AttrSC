from __future__ import annotations

import pytest

from scripts.recompute_attrsc_lmarena_token_savings import reaccount_mvr_round


def test_mvr_reaccounting_uses_returned_answer_and_keeps_all_request_denominator():
    summary = {
        "tp": 1, "fp": 1, "tn": 1, "fn": 0, "events": 3,
        "high_level_metrics": {
            "generation_avoided_tokens": 1000,
            "judge_tokens": 10,
            "cache_construction_tokens": 30,
        },
    }
    records = [
        {"query_id": 10, "hit": True, "returned_correct": True},
        {"query_id": 20, "hit": True, "returned_correct": False},
        {"query_id": 30, "hit": False, "reusable_answer_available": False},
    ]
    actual = reaccount_mvr_round(summary, records, {10: 100, 20: 900, 30: 50})
    assert actual["correct_hit_avoided_tokens"] == 100
    assert actual["incorrect_hit_avoided_tokens"] == 900
    assert actual["net_saved_tokens"] == 60
    assert actual["net_tokens_saved_per_evaluated_query"] == 20
    # A changed trace cannot silently rewrite an existing confusion summary.
    records[1]["returned_correct"] = True
    with pytest.raises(AssertionError):
        reaccount_mvr_round(summary, records, {10: 100, 20: 900, 30: 50})
