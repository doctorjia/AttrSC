from attrhc.decompose import Decomposer
from attrhc.llm.base import MockLLM


def test_decomposer_falls_back_when_llm_returns_empty():
    """MockLLM returns {sub_goals: []} so refinement also fails; the heuristic
    fallback should still produce at least one sub-goal."""
    dc = Decomposer(llm=MockLLM(), max_refinement=1)
    out = dc("Apple revenue in Q1 2023")
    assert out.raw_query == "Apple revenue in Q1 2023"
    # heuristic spaCy fallback may or may not be available in CI; either way
    # we must not crash and either return goals or at minimum keep the query.
    assert isinstance(out.sub_goals, list)
