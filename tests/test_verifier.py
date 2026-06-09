"""Tests for the verifier abstraction layer (A7 + selective escalation)."""
from __future__ import annotations

import pytest

from attrhc.verifier.aej import (
    AEJVerifier,
    LLMJudgeVerifier,
)


def test_judge_works_without_features_kwarg():
    """Existing call sites that don't pass features still work (backward compat)."""
    v = AEJVerifier()
    correct, score = v.judge(
        cached_answer="Apple was founded in 1976.",
        retrieved_docs=["Apple was founded in 1976 by Steve Jobs."],
        sub_goals=[],
    )
    assert isinstance(correct, bool)
    assert 0.0 <= score <= 1.0


def test_judge_accepts_features_kwarg():
    """AEJVerifier accepts the features kwarg (and ignores it)."""
    v = AEJVerifier()
    features = (0.90, 0.5, 0.5)  # (omega, phi_attr, phi_pres)
    correct, score = v.judge(
        cached_answer="Apple was founded in 1976.",
        retrieved_docs=["Apple was founded in 1976 by Steve Jobs."],
        sub_goals=[],
        features=features,
    )
    assert isinstance(correct, bool)
    assert 0.0 <= score <= 1.0
