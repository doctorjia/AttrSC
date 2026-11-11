"""Token accounting shared by the cache evaluation scripts."""
from __future__ import annotations


TOKEN_ACCOUNTING_VERSION = "correct-hits-only-v1"
NET_SAVINGS_FORMULA = (
    "correct_hit_avoided_tokens - judge_tokens - cache_construction_tokens"
)
HIGH_LEVEL_METRIC_DEFINITIONS = {
    "generation_avoided_tokens": "correct_hit_avoided_tokens + incorrect_hit_avoided_tokens",
    "net_saved_tokens": NET_SAVINGS_FORMULA,
    "net_tokens_saved_per_evaluated_query": "net_saved_tokens / evaluated_query_events",
    "fpr": "fp / (fp + tn)",
}


def token_savings(
    *,
    generation_avoided_tokens: int,
    correct_hit_avoided_tokens: int,
    evaluated_query_events: int,
    judge_tokens: int = 0,
    cache_construction_tokens: int = 0,
) -> dict[str, int | float]:
    """Keep gross avoided generation for audit; credit only correct cache hits.

    Incorrect hits receive no savings credit. All judge/construction costs and
    all evaluated requests remain in the numerator/denominator respectively.
    """
    if min(
        generation_avoided_tokens,
        correct_hit_avoided_tokens,
        evaluated_query_events,
        judge_tokens,
        cache_construction_tokens,
    ) < 0:
        raise ValueError("Token counts and evaluated-query counts must be nonnegative")
    if correct_hit_avoided_tokens > generation_avoided_tokens:
        raise ValueError("Correct-hit savings cannot exceed gross avoided generation")
    net = correct_hit_avoided_tokens - judge_tokens - cache_construction_tokens
    return {
        "generation_avoided_tokens": generation_avoided_tokens,
        "correct_hit_avoided_tokens": correct_hit_avoided_tokens,
        "incorrect_hit_avoided_tokens": generation_avoided_tokens - correct_hit_avoided_tokens,
        "judge_tokens": judge_tokens,
        "cache_construction_tokens": cache_construction_tokens,
        "net_saved_tokens": net,
        "evaluated_query_events": evaluated_query_events,
        "net_tokens_saved_per_evaluated_query": net / evaluated_query_events if evaluated_query_events else 0.0,
    }
