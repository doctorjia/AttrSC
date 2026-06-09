"""Tests for the verifier abstraction layer (A7 + selective escalation)."""
from __future__ import annotations

import pytest

from attrhc.verifier.aej import (
    AEJVerifier,
    LLMJudgeVerifier,
    SelectiveLLMVerifier,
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


def test_selective_skips_llm_when_aej_accepts():
    """When AEJ accepts, no LLM call should be made (regardless of features)."""
    call_count = {"n": 0}

    class FakeLLMJudge:
        def generate(self, *args, **kwargs):
            call_count["n"] += 1
            class R: text = "YES 0.9"; usage = {}
            return R()

    primary = AEJVerifier()
    secondary = LLMJudgeVerifier(llm=FakeLLMJudge())

    selective = SelectiveLLMVerifier(
        primary=primary,
        secondary=secondary,
        cos_min=0.85, cos_max=0.95,
        phi_attr_min=0.3, phi_attr_max=0.6,
    )
    # AEJ likely accepts (cached answer is supported by doc)
    selective.judge(
        cached_answer="Apple was founded in 1976.",
        retrieved_docs=["Apple was founded in 1976 by Steve Jobs."],
        sub_goals=[],
        features=(0.90, 0.5, 0.5),
    )
    assert call_count["n"] == 0, "LLM called even though AEJ accepted"


def test_selective_skips_llm_outside_borderline():
    """When features are outside the borderline zone, never call LLM (even on reject)."""
    call_count = {"n": 0}

    class FakeLLMJudge:
        def generate(self, *args, **kwargs):
            call_count["n"] += 1
            class R: text = "YES 0.9"; usage = {}
            return R()

    primary = AEJVerifier()
    secondary = LLMJudgeVerifier(llm=FakeLLMJudge())

    selective = SelectiveLLMVerifier(
        primary=primary,
        secondary=secondary,
        cos_min=0.85, cos_max=0.95,
        phi_attr_min=0.3, phi_attr_max=0.6,
    )
    # Force AEJ to reject with unrelated answer/docs
    bad_args = dict(
        cached_answer="Quantum mechanics is the study of subatomic particles.",
        retrieved_docs=["Apple was founded in 1976 by Steve Jobs."],
        sub_goals=[],
    )
    # cos=0.99 is ABOVE borderline zone (cos_max=0.95) → no LLM
    selective.judge(features=(0.99, 0.5, 0.5), **bad_args)
    # cos=0.70 is BELOW borderline zone (cos_min=0.85) → no LLM
    selective.judge(features=(0.70, 0.5, 0.5), **bad_args)
    # phi_attr=0.1 is BELOW borderline zone → no LLM
    selective.judge(features=(0.90, 0.1, 0.5), **bad_args)
    # phi_attr=0.8 is ABOVE borderline zone → no LLM
    selective.judge(features=(0.90, 0.8, 0.5), **bad_args)
    assert call_count["n"] == 0, "LLM was called outside borderline zone"


def test_selective_escalates_to_llm_on_borderline_aej_reject():
    """When AEJ rejects in borderline zone, escalate to LLM and trust LLM's verdict."""
    class FakeLLMJudge:
        def generate(self, *args, **kwargs):
            class R: text = "YES 0.9"; usage = {}
            return R()

    primary = AEJVerifier()
    secondary = LLMJudgeVerifier(llm=FakeLLMJudge())

    selective = SelectiveLLMVerifier(
        primary=primary,
        secondary=secondary,
        cos_min=0.85, cos_max=0.95,
        phi_attr_min=0.3, phi_attr_max=0.6,
    )
    # AEJ will reject (cached answer mentions "quantum mechanics", docs about "Apple")
    correct, score = selective.judge(
        cached_answer="Quantum mechanics is the study of subatomic particles.",
        retrieved_docs=["Apple was founded in 1976 by Steve Jobs."],
        sub_goals=[],
        features=(0.90, 0.5, 0.5),  # in borderline zone
    )
    assert correct is True, "LLM said YES but Selective returned False"
    assert score == 0.9
    assert selective.llm_call_count == 1
    assert selective.llm_skip_count == 0


def test_selective_tracks_skip_count_when_aej_accepts_in_borderline():
    """When AEJ accepts inside borderline zone, llm_skip_count is incremented (no LLM call)."""
    call_count = {"n": 0}

    class FakeLLMJudge:
        def generate(self, *args, **kwargs):
            call_count["n"] += 1
            class R: text = "YES 0.9"; usage = {}
            return R()

    primary = AEJVerifier()
    secondary = LLMJudgeVerifier(llm=FakeLLMJudge())

    selective = SelectiveLLMVerifier(
        primary=primary,
        secondary=secondary,
        cos_min=0.85, cos_max=0.95,
        phi_attr_min=0.3, phi_attr_max=0.6,
    )
    # AEJ likely accepts (answer is supported by doc)
    selective.judge(
        cached_answer="Apple was founded in 1976.",
        retrieved_docs=["Apple was founded in 1976 by Steve Jobs."],
        sub_goals=[],
        features=(0.90, 0.5, 0.5),
    )
    assert selective.llm_call_count == 0
    assert selective.llm_skip_count == 1, "Should track AEJ-accepts-in-borderline"
    assert call_count["n"] == 0
