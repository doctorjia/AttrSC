"""Pure local helper for extracting key terms from sub-goals.

Verbatim copy of `_key_terms` from `attrhc.retrieval.skyline_retriever`. Does
not depend on ContentDB — only consumes sub-goals.
"""
from __future__ import annotations

from ..decompose.schema import EntitySubGoal, GeoSubGoal, NumericSubGoal, TimeSubGoal


def _key_terms(sub_goals: list) -> list[str]:
    """Extract lowercase key terms from sub-goals for string matching."""
    terms: list[str] = []
    for g in sub_goals:
        if isinstance(g, EntitySubGoal) and g.value:
            terms.append(str(g.value).lower())
        elif isinstance(g, TimeSubGoal) and g.start:
            year = str(g.start)[:4]
            if year.isdigit():
                terms.append(year)
        elif isinstance(g, NumericSubGoal) and g.value is not None:
            v = g.value
            terms.append(str(int(v)) if v == int(v) else str(v))
        elif isinstance(g, GeoSubGoal) and g.name:
            terms.append(g.name.lower())
    return terms
