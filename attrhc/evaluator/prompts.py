"""Prompts for the LLM-as-judge evaluator (PDF slide 21)."""

EVAL_SYSTEM = """Evaluate QA answers against sub-goals.

For each sub-goal: satisfied? hard_violation? (contradicts a constraint)
Output JSON: {"per_goal": [...], "asr": float, "hcvr": float, "overall": float}"""

EVAL_USER_TMPL = """Query: {query}

Sub-goals (JSON):
{subgoals_json}

Answer: {answer}

Evidence:
{evidence}

Output JSON only:"""
