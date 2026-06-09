"""Tests for _inject_warmup_with_calibration (v6 main v2 spec component 1)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from attrhc.cache import AttrHC
from attrhc.cache.online_learner import PerEntryOnlineLearner
from attrhc.decompose.rule_based import RuleBasedDecomposer
from experiments.exp_msmarco_balanced import _inject_warmup_with_calibration
from experiments.exp_v7_main import _load_warmup_set

CACHE_CRAG_BALANCED = Path("cache/crag_balanced")
CACHE_CRAG_BALANCED_V2 = Path("cache/crag_balanced_v2")


@pytest.fixture(scope="module")
def decomposer():
    return RuleBasedDecomposer()


@pytest.fixture(scope="module")
def text_enc():
    from attrhc.encoders.text_encoder import TextEncoder
    return TextEncoder(model_name="BAAI/bge-base-en-v1.5", normalize=True, device="cpu")


@pytest.fixture(scope="module")
def warmup_set():
    """Load real warmup set from disk (skip if missing)."""
    orig = CACHE_CRAG_BALANCED / "warmup.jsonl"
    para = CACHE_CRAG_BALANCED_V2 / "warmup/calibration_paras.jsonl"
    hn = CACHE_CRAG_BALANCED_V2 / "warmup/calibration_hn.jsonl"
    if not (orig.exists() and para.exists() and hn.exists()):
        pytest.skip("v6-v2 warmup data not on disk")
    return _load_warmup_set(str(orig), paraphrase_path=str(para), hard_neg_path=str(hn))


def test_injects_all_1983_entries(decomposer, text_enc, warmup_set):
    """cache receives the full warmup set (cap=200 → at least 200 survive)."""
    cache = AttrHC(max_capacity=200)
    learner = PerEntryOnlineLearner(delta=0.05)
    _inject_warmup_with_calibration(cache, decomposer, text_enc, warmup_set, learner)
    assert len(cache.entries) >= 200  # cap


def test_learner_has_data_for_many_entries(decomposer, text_enc, warmup_set):
    """After injection, learner has observations for >=100 original entries with at
    least one derived example (the warmup data covers ~120-200 originals)."""
    cache = AttrHC(max_capacity=200)
    learner = PerEntryOnlineLearner(delta=0.05)
    _inject_warmup_with_calibration(cache, decomposer, text_enc, warmup_set, learner)
    st = learner.stats()
    assert st["entries_with_data"] >= 100, st


def test_fit_produces_per_entry_and_population_models(decomposer, text_enc, warmup_set):
    """After fit_all_after_warmup, >=20 entries are fitted per-entry and pop model exists."""
    cache = AttrHC(max_capacity=200)
    learner = PerEntryOnlineLearner(delta=0.05)
    _inject_warmup_with_calibration(cache, decomposer, text_enc, warmup_set, learner)
    st = learner.stats()
    assert st["entries_fitted"] >= 20, st
    assert st["has_pop_model"] is True, st


def test_per_entry_thresholds_differ_from_fallback(decomposer, text_enc, warmup_set):
    """Per-entry thresholds (when fitted) should differ from 0.85 fallback."""
    cache = AttrHC(max_capacity=200)
    learner = PerEntryOnlineLearner(delta=0.05)
    _inject_warmup_with_calibration(cache, decomposer, text_enc, warmup_set, learner)
    st = learner.stats()
    pop_thr = st["population_threshold"]
    assert pop_thr != 0.85, f"pop threshold = {pop_thr} == fallback; calibration is no-op"


def test_qid_to_entry_id_map_present_for_originals(decomposer, text_enc, warmup_set):
    """Returned map contains all 200 original qids (even if entry got evicted, map
    should not raise; just return a dict with original qids as keys)."""
    cache = AttrHC(max_capacity=200)
    learner = PerEntryOnlineLearner(delta=0.05)
    result = _inject_warmup_with_calibration(
        cache, decomposer, text_enc, warmup_set, learner,
    )
    assert isinstance(result, dict)
    orig_qids = [e["qid"] for e in warmup_set if e["type"] == "original"]
    assert len(orig_qids) == 200
    for qid in orig_qids:
        assert qid in result
