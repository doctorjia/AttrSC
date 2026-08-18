"""DEPRECATED for production — verifier abstraction is ablation-only in
AttrSC v5 (`docs/AttrSC_design_v5.md` §2.2.6).

Reason: AEJ / LLM-judge / selective-LLM verifiers are correctness oracles
designed to label observations for the v4 online learner. v5 replaces
the online learner with the closed-form τ(e, q) formula, which does not
need verifiers.

Kept in place because `experiments/exp_v7_main.py` and the
`attrsc_adaptive` ablation runner still use these verifiers. Do not use
in new code.

---

Verifier abstraction layer (A7) — pluggable cache-hit correctness oracle
(historical reference).

Different verifiers trade off cost vs accuracy:
  - AEJVerifier:    zero-LLM spaCy + fuzzy + attribute match (default v6)
  - EntityOnlyVerifier: AEJ with weights forced to entity-only (ablation)
  - LLMJudgeVerifier: GPT-4o-mini as oracle (1 LLM call per decision)
  - SelectiveLLMVerifier: AEJ first, escalate to LLM only on borderline rejects
  - NoVerifier:    skip verification (maximize FPR, accept all hits)

All implement `judge(cached_answer, retrieved_docs, sub_goals) -> (correct, score)`.
"""
from __future__ import annotations

import logging
import re
import warnings
from typing import Protocol

warnings.warn(
    "attrhc.verifier.aej is DEPRECATED for production — verifier "
    "abstraction is ablation-only in AttrSC v5 (see "
    "docs/AttrSC_design_v5.md §2.2.6).",
    DeprecationWarning,
    stacklevel=2,
)

log = logging.getLogger(__name__)


class Verifier(Protocol):
    def judge(
        self,
        cached_answer: str,
        retrieved_docs: list[str],
        sub_goals: list,
        features: tuple[float, float, float] | None = None,
    ) -> tuple[bool, float]:
        """Return (correct, score) where correct=True if cache hit should be served.

        features: (omega, phi_attr, phi_pres) for the query-vs-entry match.
        Optional — only used by verifiers that make borderline decisions
        (e.g. SelectiveLLMVerifier). All other verifiers ignore it.
        """
        ...


class AEJVerifier:
    """Production verifier: spaCy NER + fuzzy + attribute match. Zero LLM cost."""

    def __init__(
        self,
        grounding_threshold: float = 0.50,
        # EXP-N6: weight sweep. If all three are None (default), use the
        # AttributeEnhancedJudge defaults (0.45, 0.30, 0.25).
        entity_weight: float | None = None,
        keyword_weight: float | None = None,
        attr_weight: float | None = None,
    ):
        from attrhc.cache.aej import AttributeEnhancedJudge
        kwargs = {"grounding_threshold": grounding_threshold}
        if entity_weight is not None:
            kwargs["entity_weight"] = entity_weight
        if keyword_weight is not None:
            kwargs["keyword_weight"] = keyword_weight
        if attr_weight is not None:
            kwargs["attr_weight"] = attr_weight
        self._impl = AttributeEnhancedJudge(**kwargs)

    def judge(self, cached_answer, retrieved_docs, sub_goals, features=None):
        return self._impl.judge(cached_answer, retrieved_docs, sub_goals)


class EntityOnlyVerifier:
    """AEJ with entity-only weighting (w_ent=1, w_kw=0, w_attr=0).

    Tests whether keyword + attribute components are necessary.
    """

    def __init__(self, grounding_threshold: float = 0.50):
        from attrhc.cache.aej import AttributeEnhancedJudge
        self._impl = AttributeEnhancedJudge(
            entity_weight=1.0, keyword_weight=0.0, attr_weight=0.0,
            grounding_threshold=grounding_threshold,
        )

    def judge(self, cached_answer, retrieved_docs, sub_goals, features=None):
        return self._impl.judge(cached_answer, retrieved_docs, sub_goals)


class NoVerifier:
    """Skip verification: accept all cache hits. Maximizes FPR."""

    def __init__(self, **kwargs):
        pass

    def judge(self, cached_answer, retrieved_docs, sub_goals, features=None):
        # Always accept, no score
        return True, 1.0


class LLMJudgeVerifier:
    """LLM-as-judge oracle: GPT-4o-mini decides groundedness.

    Mimics vCache-verified (Bergman et al. 2025) but with explicit cost tracking.

    IMPORTANT: the judge LLM should be a SEPARATE model from the answer
    generator. Reusing the same LLM introduces self-consistency bias — the
    judge tends to confirm its own previous answers, inflating hit rate.
    Pass `judge_llm` distinct from the gen LLM for a meaningful ablation.
    """

    _SYSTEM = (
        "You are a strict cache-hit evaluator. "
        "Decide whether the cached answer is well-supported by the retrieved documents. "
        "Reply with exactly one line: 'YES' or 'NO' followed by a confidence score in [0, 1]."
    )
    _TMPL = """\
Cached answer: __CACHED_ANSWER__

Retrieved documents:
__RETRIEVED_DOCS__

Is the cached answer correct and well-supported by the documents above?
Reply format: "<YES|NO> <score>" (e.g., "YES 0.85" or "NO 0.20")"""

    def __init__(self, llm, grounding_threshold: float = 0.50):
        self.llm = llm
        self.grounding_thr = grounding_threshold

    def _safe_format(self, answer: str, doc_text: str) -> str:
        """Replace-style templating to avoid KeyError on '{' in user input."""
        return self._TMPL.replace("__CACHED_ANSWER__", answer).replace(
            "__RETRIEVED_DOCS__", doc_text
        )

    def judge(self, cached_answer, retrieved_docs, sub_goals, features=None):
        cached_answer = str(cached_answer or "")
        retrieved_docs = [str(d) for d in retrieved_docs]
        if not retrieved_docs:
            # No docs to verify against — reject (default conservative)
            return False, 0.0
        # Take top-3 docs to keep prompt short
        doc_text = "\n---\n".join(retrieved_docs[:3])[:3000]
        prompt = self._safe_format(cached_answer[:500], doc_text)
        try:
            resp = self.llm.generate(prompt, system=self._SYSTEM)
            text = resp.text.strip().upper()
            if text.startswith("YES"):
                parts = text.split()
                try:
                    score = float(parts[1])
                except (IndexError, ValueError):
                    score = 1.0
                return score >= self.grounding_thr, score
            else:
                parts = text.split()
                try:
                    score = float(parts[1]) if len(parts) > 1 else 0.0
                except ValueError:
                    score = 0.0
                return False, score
        except Exception as e:
            log.warning("LLMJudgeVerifier failed: %s — fallback to reject", e)
            return False, 0.0


class SelectiveLLMVerifier:
    """Two-stage verifier: AEJ first, escalate to LLM only on borderline AEJ rejects.

    Used by attrsc_adaptive_escalation. The idea is to keep AEJ's zero-LLM
    cost for the easy cases (AEJ accepts or features are clearly outside the
    borderline zone) and only spend an LLM call on queries where AEJ is
    most likely to be wrong — those with cos in [cos_min, cos_max] and
    phi_attr in [phi_attr_min, phi_attr_max].

    The runner passes features=(omega, phi_attr, phi_pres) to judge().
    When features is None (e.g. some test paths), we treat it as outside
    the borderline zone and never call the LLM.
    """

    def __init__(
        self,
        primary: "AEJVerifier | EntityOnlyVerifier",
        secondary: "LLMJudgeVerifier",
        cos_min: float = 0.85,
        cos_max: float = 0.95,
        phi_attr_min: float = 0.3,
        phi_attr_max: float = 0.6,
    ):
        self.primary = primary
        self.secondary = secondary
        self.cos_min = cos_min
        self.cos_max = cos_max
        self.phi_attr_min = phi_attr_min
        self.phi_attr_max = phi_attr_max
        self.llm_call_count: int = 0
        self.llm_skip_count: int = 0  # times we were in borderline but AEJ accepted

    def _is_borderline(self, features: tuple[float, float, float] | None) -> bool:
        if features is None:
            return False
        omega, phi_attr, _phi_pres = features
        return (self.cos_min <= omega <= self.cos_max
                and self.phi_attr_min <= phi_attr <= self.phi_attr_max)

    def judge(
        self,
        cached_answer,
        retrieved_docs,
        sub_goals,
        features: tuple[float, float, float] | None = None,
    ):
        # Stage 1: AEJ (zero-LLM)
        correct, score = self.primary.judge(
            cached_answer, retrieved_docs, sub_goals, features=features,
        )
        if correct:
            # AEJ accepted — no need to escalate
            if self._is_borderline(features):
                self.llm_skip_count += 1
            return correct, score

        # AEJ rejected. Only escalate to LLM if features are in borderline zone.
        if not self._is_borderline(features):
            return correct, score  # stay rejected

        # Stage 2: LLM judge
        self.llm_call_count += 1
        return self.secondary.judge(
            cached_answer, retrieved_docs, sub_goals, features=features,
        )
