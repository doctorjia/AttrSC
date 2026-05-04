"""Prompts for the LLM-as-judge evaluator (PDF slide 21)."""

EVAL_SYSTEM = """You are a strict, attribute-aware QA evaluator. You will receive:
- a user query Q with its decomposed sub-goals G = {g_1, ..., g_m}
- a candidate answer A (possibly containing partial cache reuse)
- (optional) supporting evidence snippets

For each sub-goal g_i, output:
  satisfied: true/false  (does the answer satisfy g_i?)
  hard_violation: true/false  (does the answer contradict a hard constraint
      such as a numeric range, a year, a named entity?)
  rationale: one short sentence

Then output:
  asr: fraction of satisfied sub-goals
  hcvr: fraction of sub-goals with hard violations
  overall: float in [0,1]  — your global confidence the answer is correct.

Respond with a SINGLE JSON object. No markdown, no commentary.
"""

EVAL_USER_TMPL = """Query: {query}

Decomposed sub-goals (JSON):
{subgoals_json}

Candidate answer:
{answer}

Evidence snippets (may be empty):
{evidence}

Output JSON schema:
{{
  "per_goal": [
    {{"id": int, "satisfied": bool, "hard_violation": bool, "rationale": str}},
    ...
  ],
  "asr": float,
  "hcvr": float,
  "overall": float
}}
"""
