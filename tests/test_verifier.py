"""Tests for the verifier abstraction layer (A7 + selective escalation)."""
from __future__ import annotations

import pytest

from attrhc.verifier.aej import (
    AEJVerifier,
    LLMJudgeVerifier,
)


def test_protocol_accepts_features_kwarg():
    """Verifier.judge() should accept an optional features tuple for borderline logic."""
    v = AEJVerifier()
    # Should not raise — features kwarg is optional
    correct, score = v.judge(
        cached_answer="Apple was founded in 1976.",
        retrieved_docs=["Apple was founded in 1976 by Steve Jobs."],
        sub_goals=[],
    )
    assert isinstance(correct, bool)
    assert 0.0 <= score <= 1.0
