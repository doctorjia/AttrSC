"""LLM-as-judge evaluator (PDF slide 21).

Outputs:
- per-sub-goal satisfaction & hard-constraint violation
- aggregate ASR (Attribute Satisfaction Rate)
- aggregate HCVR (Hard Constraint Violation Rate)
- overall confidence in [0,1] used to drive EWMA confidence updates on the
  cache entries that contributed to the answer.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from ..decompose.schema import Decomposition
from ..llm.base import LLMBackend
from .prompts import EVAL_SYSTEM, EVAL_USER_TMPL

log = logging.getLogger(__name__)


@dataclass
class ASRReport:
    asr: float
    hcvr: float
    overall: float
    per_goal: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class EvalReport:
    asr: ASRReport
    raw: dict[str, Any] = field(default_factory=dict)


def _strip_fence(text: str) -> str:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.+?)\s*```", text, re.S)
    return m.group(1) if m else text


class Evaluator:
    def __init__(self, llm: LLMBackend) -> None:
        self.llm = llm
        self._last_usage: dict | None = None  # usage from the most recent LLM call

    def evaluate(
        self,
        query: str,
        decomp: Decomposition,
        answer: str,
        evidence_snippets: list[str] | None = None,
    ) -> EvalReport:
        sg_json = json.dumps(
            [g.model_dump() for g in decomp.sub_goals], default=str, ensure_ascii=False
        )
        evidence = "\n".join(f"- {s}" for s in (evidence_snippets or []))
        prompt = EVAL_USER_TMPL.format(
            query=query, subgoals_json=sg_json, answer=answer, evidence=evidence or "(none)"
        )
        try:
            resp = self.llm.generate(prompt, system=EVAL_SYSTEM, json_mode=True)
            self._last_usage = resp.usage
            data = json.loads(_strip_fence(resp.text))
        except Exception as e:
            log.warning("evaluator LLM failed: %s; falling back to heuristic", e)
            data = self._heuristic(decomp, answer)

        per_goal = [g for g in data.get("per_goal", []) if g is not None]
        asr = float(data.get("asr") if data.get("asr") is not None else _safe_asr(per_goal))
        hcvr = float(data.get("hcvr", _safe_hcvr(per_goal)))
        overall = float(data.get("overall", max(0.0, min(1.0, asr - 0.5 * hcvr))))
        return EvalReport(
            asr=ASRReport(asr=asr, hcvr=hcvr, overall=overall, per_goal=per_goal),
            raw=data,
        )

    @staticmethod
    def _heuristic(decomp: Decomposition, answer: str) -> dict[str, Any]:
        # crude fallback: substring containment for entity/category/numeric goals
        per_goal: list[dict[str, Any]] = []
        a = (answer or "").lower()
        for i, g in enumerate(decomp.sub_goals):
            payload = g.model_dump()
            text = ""
            for key in ("value", "name", "description", "start", "end"):
                v = payload.get(key)
                if v:
                    text = str(v)
                    break
            sat = bool(text) and text.lower() in a
            per_goal.append(
                {"id": i, "satisfied": sat, "hard_violation": False, "rationale": "heuristic"}
            )
        asr = _safe_asr(per_goal)
        return {"per_goal": per_goal, "asr": asr, "hcvr": 0.0, "overall": asr}


def _safe_asr(per_goal: list[dict[str, Any]]) -> float:
    if not per_goal:
        return 0.0
    valid = [g for g in per_goal if isinstance(g, dict) and g is not None]
    if not valid:
        return 0.0
    return sum(1 for g in valid if g.get("satisfied")) / len(valid)


def _safe_hcvr(per_goal: list[dict[str, Any]]) -> float:
    if not per_goal:
        return 0.0
    valid = [g for g in per_goal if isinstance(g, dict) and g is not None]
    if not valid:
        return 0.0
    return sum(1 for g in valid if g.get("hard_violation")) / len(valid)
