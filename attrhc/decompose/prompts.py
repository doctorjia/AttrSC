"""Schema-constrained 2-shot ICL prompts for query decomposition (PDF slide 11)."""

from __future__ import annotations

DECOMPOSE_SYSTEM = """You are a query decomposition module for a RAG system.
Given a user query, output a JSON object that conforms exactly to the provided schema.
Decompose the query into atomic sub-goals; each sub-goal must declare its type.

Allowed types: entity, category, time, numeric, geo, raw.
Allowed ops: existence, comparison, aggregation, ranking, clustering, temporal_diff, lookup.

Rules:
- Prefer typed sub-goals (entity / time / numeric / geo) whenever extractable.
- Use raw only as a fallback when no structure can be recovered.
- Time intervals must use ISO 8601 (e.g. "2023-01-01" .. "2023-03-31").
- Numeric values must be unit-normalised; record the unit separately.
- Output STRICT JSON, no markdown fencing.
"""


ICL_EXAMPLES = [
    {
        "query": "How did Apple's revenue change from Q1 to Q2 2023?",
        "decomposition": {
            "sub_goals": [
                {"type": "entity", "value": "Apple Inc.", "op": "lookup", "confidence": 0.98},
                {
                    "type": "time",
                    "start": "2023-01-01",
                    "end": "2023-03-31",
                    "granularity": "quarter",
                    "op": "lookup",
                    "confidence": 0.95,
                },
                {
                    "type": "time",
                    "start": "2023-04-01",
                    "end": "2023-06-30",
                    "granularity": "quarter",
                    "op": "temporal_diff",
                    "confidence": 0.95,
                },
                {"type": "category", "value": "revenue", "op": "comparison", "confidence": 0.92},
            ]
        },
    },
    {
        "query": "Which European country had the highest GDP in 2022?",
        "decomposition": {
            "sub_goals": [
                {"type": "geo", "name": "Europe", "op": "ranking", "confidence": 0.9},
                {"type": "category", "value": "GDP", "op": "ranking", "confidence": 0.95},
                {
                    "type": "time",
                    "start": "2022-01-01",
                    "end": "2022-12-31",
                    "granularity": "year",
                    "op": "lookup",
                    "confidence": 0.95,
                },
            ]
        },
    },
]


def build_user_prompt(query: str, shots: int = 2) -> str:
    parts: list[str] = []
    for ex in ICL_EXAMPLES[:shots]:
        parts.append(f'QUERY: {ex["query"]}')
        import json as _json

        parts.append(f"OUTPUT: {_json.dumps(ex['decomposition'], ensure_ascii=False)}")
    parts.append(f"QUERY: {query}")
    parts.append("OUTPUT:")
    return "\n".join(parts)
