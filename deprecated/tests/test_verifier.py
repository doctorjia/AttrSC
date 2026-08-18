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


@pytest.mark.parametrize("features,desc", [
    ((0.85, 0.5, 0.5), "cos at lower boundary (inclusive)"),
    ((0.95, 0.5, 0.5), "cos at upper boundary (inclusive)"),
    ((0.90, 0.3, 0.5), "phi_attr at lower boundary (inclusive)"),
    ((0.90, 0.6, 0.5), "phi_attr at upper boundary (inclusive)"),
    ((0.8499, 0.5, 0.5), "cos just below lower boundary"),
    ((0.9501, 0.5, 0.5), "cos just above upper boundary"),
    ((0.90, 0.2999, 0.5), "phi_attr just below lower boundary"),
    ((0.90, 0.6001, 0.5), "phi_attr just above upper boundary"),
])
def test_selective_borderline_inclusive_boundaries(features, desc):
    """Pin down inclusive vs exclusive comparison semantics at the boundaries.

    Default zone is cos ∈ [0.85, 0.95] AND phi_attr ∈ [0.3, 0.6].
    """
    call_count = {"n": 0}

    class FakeLLMJudge:
        def generate(self, *args, **kwargs):
            call_count["n"] += 1
            class R: text = "YES 0.9"; usage = {}
            return R()

    primary = AEJVerifier()
    secondary = LLMJudgeVerifier(llm=FakeLLMJudge())

    selective = SelectiveLLMVerifier(
        primary=primary, secondary=secondary,
        cos_min=0.85, cos_max=0.95,
        phi_attr_min=0.3, phi_attr_max=0.6,
    )
    # Force AEJ to reject so we'd escalate if borderline
    selective.judge(
        cached_answer="Quantum mechanics is the study of subatomic particles.",
        retrieved_docs=["Apple was founded in 1976 by Steve Jobs."],
        sub_goals=[],
        features=features,
    )
    # All in-borderline cases should escalate (LLM called once)
    in_borderline = (0.85 <= features[0] <= 0.95) and (0.3 <= features[1] <= 0.6)
    if in_borderline:
        assert call_count["n"] == 1, f"{desc}: should escalate (in borderline)"
    else:
        assert call_count["n"] == 0, f"{desc}: should NOT escalate (out of borderline)"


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


def test_selective_skips_llm_when_features_none():
    """When features=None (e.g. some caller paths), treat as outside borderline.

    Pins down the documented behavior: a None features tuple is never
    considered borderline, so the LLM is never called. This matters because
    in exp_msmarco_balanced.py the MISS-path verifier.judge() call may
    historically have been called without features=; with the fix it now
    passes features=t2.features, but the fallback behavior is part of the
    contract.
    """
    call_count = {"n": 0}

    class FakeLLMJudge:
        def generate(self, *args, **kwargs):
            call_count["n"] += 1
            class R: text = "YES 0.9"; usage = {}
            return R()

    primary = AEJVerifier()
    secondary = LLMJudgeVerifier(llm=FakeLLMJudge())

    selective = SelectiveLLMVerifier(
        primary=primary, secondary=secondary,
        cos_min=0.85, cos_max=0.95,
        phi_attr_min=0.3, phi_attr_max=0.6,
    )
    # Force AEJ to reject with unrelated answer/docs
    selective.judge(
        cached_answer="Quantum mechanics is the study of subatomic particles.",
        retrieved_docs=["Apple was founded in 1976 by Steve Jobs."],
        sub_goals=[],
        features=None,
    )
    # No LLM call even though AEJ rejected
    assert call_count["n"] == 0, "LLM called despite features=None"
    assert selective.llm_call_count == 0
    assert selective.llm_skip_count == 0  # not "skipped" — wasn't borderline


def test_selective_high_cos_risk_zone():
    """Path 2 risk zone: escalate when cos >= 0.93, no phi_attr constraint.

    Used by deprecated attrsc_adaptive_LLM. The "risk zone" is the high-cos region
    where the v6v2 hn FPs cluster (49/49 have hit_score >= 0.93 — see
    future-directions.md §1). Constructed with cos_min=0.93, cos_max=2.0
    (no upper bound), phi_attr_min=-1, phi_attr_max=2 (no constraint).
    """
    call_count = {"n": 0}

    class FakeLLMJudge:
        def generate(self, *args, **kwargs):
            call_count["n"] += 1
            class R: text = "NO 0.1"; usage = {}
            return R()

    primary = AEJVerifier()
    secondary = LLMJudgeVerifier(llm=FakeLLMJudge())
    selective = SelectiveLLMVerifier(
        primary=primary, secondary=secondary,
        cos_min=0.93, cos_max=2.0,        # no upper bound on cos
        phi_attr_min=-1.0, phi_attr_max=2.0,  # no phi_attr constraint
    )

    # cos = 0.99 (above 0.93) AND AEJ rejects → LLM called
    selective.judge(
        cached_answer="Apple's closing price was $150.",
        retrieved_docs=["Microsoft makes software for enterprises."],
        sub_goals=[],
        features=(0.99, 0.8, 0.5),  # high cos, high phi_attr (not "borderline")
    )
    assert call_count["n"] == 1, "LLM should be called in high-cos risk zone"
    assert selective.llm_call_count == 1

    # cos = 0.85 (below 0.93) AND AEJ rejects → NO LLM call
    selective.judge(
        cached_answer="Apple's closing price was $150.",
        retrieved_docs=["Microsoft makes software for enterprises."],
        sub_goals=[],
        features=(0.85, 0.8, 0.5),  # low cos, outside risk zone
    )
    assert call_count["n"] == 1, "LLM should NOT be called below cos threshold"
    assert selective.llm_call_count == 1  # unchanged

    # cos = 0.97 AND AEJ ACCEPTS → LLM not called (no escalation needed)
    selective.judge(
        cached_answer="Apple's closing price was $150.",
        retrieved_docs=["Apple's closing price on March 1 was $150."],
        sub_goals=[],
        features=(0.97, 0.8, 0.5),
    )
    assert call_count["n"] == 1, "LLM should not be called when AEJ accepts"
    assert selective.llm_call_count == 1  # unchanged
    assert selective.llm_skip_count == 1  # AEJ-accept-in-risk-zone counted
