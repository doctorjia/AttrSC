"""Tests for WarmupCalibrator."""
from __future__ import annotations

import json
import numpy as np
import pytest

from attrhc.cache.attrhc import AttrHC
from attrhc.cache.aej import AttributeEnhancedJudge
from attrhc.cache.entry import AttrPayload, CacheEntry
from attrhc.cache.online_learner import FALLBACK_THRESHOLD, PerEntryOnlineLearner
from attrhc.cache.warmup_calibrator import (
    CalibrationQuery,
    WarmupCalibrator,
)
from attrhc.decompose.schema import AttrType, EntitySubGoal, SemanticSubGoal


# ── helpers ────────────────────────────────────────────────────────────────────

def _vec(val: float, dim: int = 16) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[0] = val
    return v / (np.linalg.norm(v) + 1e-9)


def _make_cache_with_entry(entity: str | None = None) -> tuple[AttrHC, CacheEntry]:
    cache = AttrHC(max_capacity=50)
    entry = CacheEntry(
        query="Apple history",
        answer="Apple was founded in 1976 by Steve Jobs.",
        query_embedding=_vec(1.0),
        evidence_ids=["doc1"],
    )
    if entity:
        entry.add_attribute(
            AttrType.ENTITY,
            AttrPayload(value=entity, embedding=np.ones(8, dtype=np.float32),
                        raw_text=entity),
        )
    cache.insert(entry)
    return cache, entry


def _identity_embedder(query: str) -> np.ndarray:
    """Returns fixed _vec(1.0) for all queries (high cosine for testing)."""
    return _vec(1.0)


def _trivial_decomposer(query: str):
    from attrhc.decompose.schema import Decomposition
    return Decomposition(sub_goals=[SemanticSubGoal(description=query)],
                         raw_query=query)


def _good_retriever(query: str) -> list[str]:
    return ["Apple was founded in 1976 by Steve Jobs in Cupertino California."]


def _empty_retriever(query: str) -> list[str]:
    return []


# ── basic run ─────────────────────────────────────────────────────────────────

def test_calibrator_produces_records():
    cache, _ = _make_cache_with_entry(entity="Apple")
    learner = PerEntryOnlineLearner()
    aej = AttributeEnhancedJudge()

    calibrator = WarmupCalibrator(
        cache=cache, learner=learner, aej=aej,
        decomposer=_trivial_decomposer,
        embedder=_identity_embedder,
        retriever=_good_retriever,
    )
    queries = [
        CalibrationQuery(qid="q1", question="When was Apple founded?",
                         answers=["1976"], type="paraphrase"),
        CalibrationQuery(qid="q2", question="Who started Apple?",
                         answers=["Steve Jobs"], type="paraphrase"),
    ]
    records = calibrator.run(queries)
    assert len(records) == 2
    for r in records:
        assert 0.0 <= r.cos <= 1.0
        assert isinstance(r.correct, bool)
        assert 0.0 <= r.aej_score <= 1.0


def test_calibrator_updates_learner():
    cache, entry = _make_cache_with_entry(entity="Apple")
    learner = PerEntryOnlineLearner()
    aej = AttributeEnhancedJudge()

    calibrator = WarmupCalibrator(
        cache=cache, learner=learner, aej=aej,
        decomposer=_trivial_decomposer,
        embedder=_identity_embedder,
        retriever=_good_retriever,
    )
    queries = [
        CalibrationQuery(qid=f"q{i}", question="Apple history query",
                         answers=["1976"], type="paraphrase")
        for i in range(10)
    ]
    calibrator.run(queries)
    # Learner should have data for the entry
    assert learner.n_observations(entry) == 10


# ── cold start elimination ────────────────────────────────────────────────────

def test_population_prior_set_after_warmup():
    cache, _ = _make_cache_with_entry(entity="Apple")
    learner = PerEntryOnlineLearner()
    aej = AttributeEnhancedJudge()

    calibrator = WarmupCalibrator(
        cache=cache, learner=learner, aej=aej,
        decomposer=_trivial_decomposer,
        embedder=_identity_embedder,
        retriever=_good_retriever,
    )
    # 25 queries to populate population prior (needs >= 20)
    queries = [
        CalibrationQuery(qid=f"q{i}", question="Apple history",
                         answers=["1976"], type="paraphrase")
        for i in range(25)
    ]
    calibrator.run(queries)
    # Population prior should be something — either fitted or fallback
    assert isinstance(learner._population_threshold, float)
    assert 0.5 <= learner._population_threshold <= 1.0


def test_no_retriever_gives_neutral_aej():
    cache, _ = _make_cache_with_entry()
    learner = PerEntryOnlineLearner()
    aej = AttributeEnhancedJudge()

    calibrator = WarmupCalibrator(
        cache=cache, learner=learner, aej=aej,
        decomposer=_trivial_decomposer,
        embedder=_identity_embedder,
        retriever=None,  # no retriever
    )
    queries = [CalibrationQuery(qid="q1", question="test", answers=[], type="paraphrase")]
    records = calibrator.run(queries)
    assert len(records) == 1
    # AEJ without docs now returns (False, 0.0) — conservative default
    # (the old "True, 0.5" neutral was removed because it silently accepted
    # any cache hit when retrieval failed, inflating hit rate).
    assert records[0].correct is False
    assert abs(records[0].aej_score - 0.0) < 1e-6


# ── no candidates ─────────────────────────────────────────────────────────────

def test_no_tier1_candidates_skips_query():
    cache, _ = _make_cache_with_entry(entity="Microsoft")
    learner = PerEntryOnlineLearner()
    aej = AttributeEnhancedJudge()

    def _entity_decomposer(query: str):
        from attrhc.decompose.schema import Decomposition
        return Decomposition(
            sub_goals=[EntitySubGoal(type=AttrType.ENTITY, value="Apple")],
            raw_query=query,
        )

    calibrator = WarmupCalibrator(
        cache=cache, learner=learner, aej=aej,
        decomposer=_entity_decomposer,
        embedder=_identity_embedder,
    )
    # Query asks about Apple but cache has Microsoft → Tier 1 blocks → skip
    queries = [CalibrationQuery(qid="q1", question="Apple question",
                                answers=[], type="hard_negative")]
    records = calibrator.run(queries)
    assert len(records) == 0


# ── load_jsonl ────────────────────────────────────────────────────────────────

def test_load_jsonl(tmp_path):
    path = tmp_path / "cal.jsonl"
    data = [
        {"qid": "q1", "question": "Q1", "answers": ["A1"], "type": "paraphrase",
         "original_qid": "orig1"},
        {"qid": "q2", "question": "Q2", "answers": [], "type": "hard_negative"},
    ]
    with path.open("w") as f:
        for d in data:
            f.write(json.dumps(d) + "\n")

    queries = WarmupCalibrator.load_jsonl(path)
    assert len(queries) == 2
    assert queries[0].qid == "q1"
    assert queries[0].type == "paraphrase"
    assert queries[1].type == "hard_negative"


# ── save_records ──────────────────────────────────────────────────────────────

def test_save_records(tmp_path):
    from attrhc.cache.warmup_calibrator import CalibrationRecord
    records = [
        CalibrationRecord(entry_id="e1", qid="q1", query_type="paraphrase",
                          cos=0.9, phi_attr=0.9, phi_pres=0.8,
                          correct=True, aej_score=0.8),
        CalibrationRecord(entry_id="e1", qid="q2", query_type="hard_negative",
                          cos=0.6, phi_attr=0.3, phi_pres=0.4,
                          correct=False, aej_score=0.2),
    ]
    path = tmp_path / "records.jsonl"
    WarmupCalibrator.save_records(records, path)

    with path.open() as f:
        lines = [json.loads(l) for l in f if l.strip()]
    assert len(lines) == 2
    assert lines[0]["qid"] == "q1"
    assert lines[1]["correct"] is False
