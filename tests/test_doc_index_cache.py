"""Tests for doc-index cache refactor."""
import numpy as np
from unittest.mock import MagicMock, patch
from attrhc.cache.attrhc import LookupResult, LookupState
from attrhc.decompose.schema import Decomposition, SemanticSubGoal
from attrhc.rag.pipeline import AttrSCPipeline, CacheMode


def test_cache_mode_no_answer_modes():
    assert {m.name for m in CacheMode} == {"ENABLED", "DISABLED"}


def test_prompt_template_no_memory_section():
    from attrhc.rag.prompts import GEN_USER_TMPL
    assert "{memory_section}" not in GEN_USER_TMPL


def test_prompt_renders_without_memory_section():
    from attrhc.rag.prompts import GEN_USER_TMPL
    rendered = GEN_USER_TMPL.format(query="What year?", evidence="[0] doc text")
    assert "What year?" in rendered
    assert "[0] doc text" in rendered


def _make_pipeline(cache_mode: CacheMode) -> AttrSCPipeline:
    """Minimal pipeline with all dependencies mocked."""
    decomposer = MagicMock()
    decomp = Decomposition(
        sub_goals=[SemanticSubGoal(description="test", confidence=1.0)],
        raw_query="test query",
    )
    decomposer.return_value = decomp
    decomposer._last_usage = {}

    cache = MagicMock()
    cache.soft_lookup.return_value = []
    cache._numeric_scale = 1.0

    retriever = MagicMock()
    retriever.retrieve_for_subgoals.return_value = []
    retriever.db = MagicMock()
    retriever.db.get.return_value = None

    gen_llm = MagicMock()
    resp = MagicMock()
    resp.text = "generated answer"
    resp.usage = {}
    gen_llm.generate.return_value = resp

    evaluator = MagicMock()
    eval_report = MagicMock()
    eval_report.asr.asr = 0.8
    eval_report.asr.hcvr = 0.0
    eval_report.asr.overall = 0.8
    eval_report.asr.per_goal = []
    evaluator.evaluate.return_value = eval_report
    evaluator._last_usage = {}

    text_encoder = MagicMock()
    text_encoder.encode.return_value = [np.zeros(128, dtype=np.float32)]

    pipeline = AttrSCPipeline(
        decomposer=decomposer,
        cache=cache,
        retriever=retriever,
        gen_llm=gen_llm,
        evaluator=evaluator,
        text_encoder=text_encoder,
        cache_mode=cache_mode,
        write_back=False,
    )
    return pipeline


def test_skyline_cache_hit_skips_llm():
    """Cache hit from lookup_two_tier returns cached answer, skips LLM."""
    from attrhc.cache.attrhc import LookupResult, LookupState

    pipeline = _make_pipeline(CacheMode.ENABLED)

    # Simulate lookup_two_tier returning ALL (cache hit)
    pipeline.cache.lookup_two_tier.return_value = LookupResult(
        state=LookupState.ALL,
        answer="cached answer",
        evidence_ids=["doc1"],
        chosen_entries=[],
        covered_goal_idx={0},
        residual_goals=[],
    )

    result = pipeline.run("test query")

    assert result.state == "cache_all"
    assert result.answer == "cached answer"
    pipeline.gen_llm.generate.assert_not_called()


def test_disabled_never_calls_cache_lookup():
    """DISABLED mode must skip cache.lookup() entirely."""
    pipeline = _make_pipeline(CacheMode.DISABLED)
    pipeline.cache.lookup.return_value = LookupResult(
        state=LookupState.NONE,
        chosen_entries=[],
        covered_goal_idx=set(),
        residual_goals=[],
        evidence_ids=[],
        answer=None,
    )
    result = pipeline.run("test query")
    pipeline.cache.lookup.assert_not_called()
    pipeline.cache.lookup_two_tier.assert_not_called()
    assert result.state == "cache_none"


# ---------------------------------------------------------------------------
# Task 3: TIME / NUMERIC _covers_subgoal metric tests
# ---------------------------------------------------------------------------

from attrhc.cache.attrhc import AttrSC
from attrhc.cache.entry import AttrPayload, CacheEntry
from attrhc.decompose.schema import AttrType, TimeSubGoal, NumericSubGoal


def _make_time_entry(start_iso: str, end_iso: str) -> CacheEntry:
    """CacheEntry with one TIME bucket payload using ISO string tuple values."""
    from attrhc.encoders.time_encoder import TimeEncoder
    enc = TimeEncoder()
    emb = enc.encode(start_iso, end_iso)
    entry = CacheEntry(
        query="dummy",
        answer="",
        query_embedding=np.zeros(128, dtype=np.float32),
    )
    payload = AttrPayload(value=(start_iso, end_iso), embedding=emb, raw_text=f"{start_iso}..{end_iso}")
    entry.add_attribute(AttrType.TIME, payload)
    return entry


def _make_numeric_entry(val: float) -> CacheEntry:
    """CacheEntry with one NUMERIC bucket payload."""
    from attrhc.encoders.numeric_encoder import NumericEncoder
    enc = NumericEncoder()
    emb = enc.encode(val, "")
    entry = CacheEntry(
        query="dummy",
        answer="",
        query_embedding=np.zeros(128, dtype=np.float32),
    )
    payload = AttrPayload(value=val, embedding=emb, raw_text=str(val))
    entry.add_attribute(AttrType.NUMERIC, payload)
    return entry


def test_time_matching_overlapping_intervals():
    """Goal interval fully within cached interval → Jaccard = 6/10 = 0.6 ≥ 0.5."""
    cache = AttrSC()
    entry = _make_time_entry("2010-01-01", "2020-12-31")
    goal = TimeSubGoal(start="2012-01-01", end="2018-12-31", confidence=1.0)
    result = cache._covers_subgoal(entry, goal, None)
    assert result is True


def test_time_matching_non_overlapping_intervals():
    """Non-overlapping time intervals should not match."""
    cache = AttrSC()
    entry = _make_time_entry("1990-01-01", "1999-12-31")
    goal = TimeSubGoal(start="2010-01-01", end="2020-12-31", confidence=1.0)
    result = cache._covers_subgoal(entry, goal, None)
    assert result is False


def test_numeric_matching_close_values():
    """|Δ|=0.5 → proximity=0.67 ≥ 0.5."""
    cache = AttrSC()
    entry = _make_numeric_entry(42.0)
    goal = NumericSubGoal(value=42.5, unit="", confidence=1.0)
    result = cache._covers_subgoal(entry, goal, None)
    assert result is True


def test_numeric_matching_far_values():
    """|Δ|=58 → proximity≈0.017 < 0.5."""
    cache = AttrSC()
    entry = _make_numeric_entry(42.0)
    goal = NumericSubGoal(value=100.0, unit="", confidence=1.0)
    result = cache._covers_subgoal(entry, goal, None)
    assert result is False


def test_time_matching_point_goal_contained():
    """Point goal (start == end) contained within cached interval → True."""
    cache = AttrSC()
    entry = _make_time_entry("2010-01-01", "2020-12-31")
    # Point goal: same start and end
    goal = TimeSubGoal(start="2015-06-01", end="2015-06-01", confidence=1.0)
    result = cache._covers_subgoal(entry, goal, None)
    assert result is True


def test_numeric_matching_with_scale():
    """Proximity with scale=10: |Δ|=5, proximity=1/(1+5/10)=0.67 ≥ 0.5 → True."""
    from attrhc.cache.attrhc import AttrSC
    cache = AttrSC(numeric_scale=10.0)
    entry = _make_numeric_entry(100.0)
    goal = NumericSubGoal(value=105.0, unit="", confidence=1.0)
    # Without scale: 1/(1+5) = 0.17 < 0.5 → False
    # With scale=10: 1/(1+5/10) = 0.67 ≥ 0.5 → True
    result = cache._covers_subgoal(entry, goal, None)
    assert result is True


def test_exp_cache_modes_configs_are_valid():
    """All CONFIGS in exp_cache_modes use valid CacheMode values.

    exp_cache_modes.py was moved to deprecated/experiments/ on 2026-06-12
    (consolidation: v5 + cache_eviction_theory + retrieval_theory are source
    of truth). The import path is updated accordingly.
    """
    from deprecated.experiments.exp_cache_modes import CONFIGS
    from attrhc.rag.pipeline import CacheMode
    valid_modes = {m.value for m in CacheMode}
    for cfg in CONFIGS:
        assert cfg["cache_mode"].value in valid_modes, (
            f"Config {cfg['name']!r} uses invalid mode {cfg['cache_mode']!r}"
        )
    names = [cfg["name"] for cfg in CONFIGS]
    assert "rag_base" in names
    assert "skyline_new" in names, "skyline_new config must be present"
    assert len(CONFIGS) >= 4, f"Expected at least 4 configs, got {len(CONFIGS)}: {names}"
