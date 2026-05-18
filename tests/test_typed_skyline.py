"""Tests for AttrHC v2 typed skyline retrieval."""
import numpy as np
import pytest
from attrhc.cache.entry import CacheEntry


def _base_entry(**kwargs):
    defaults = dict(
        query="test",
        answer="answer text",
        query_embedding=np.ones(768, dtype=np.float32),
        confidence=0.8,
    )
    defaults.update(kwargs)
    return CacheEntry(**defaults)


def test_entry_has_time_ranges_field():
    e = _base_entry()
    assert hasattr(e, "time_ranges")
    assert e.time_ranges == []


def test_entry_has_numeric_vals_field():
    e = _base_entry()
    assert hasattr(e, "numeric_vals")
    assert e.numeric_vals == []


def test_entry_has_answer_token_len():
    e = _base_entry()
    assert hasattr(e, "answer_token_len")
    assert e.answer_token_len == 0


def test_cache_config_v2_params():
    from attrhc.config import CacheConfig
    cfg = CacheConfig()
    assert hasattr(cfg, "theta_tau")
    assert hasattr(cfg, "theta_omega")
    assert hasattr(cfg, "score_plateau_bins")
    assert hasattr(cfg, "eviction_alpha")
    assert hasattr(cfg, "lookup_batch_size")
    assert cfg.theta_tau == 0.5
    assert cfg.theta_omega == 0.7
    assert cfg.score_plateau_bins == 10
    assert cfg.eviction_alpha == 0.3
    assert cfg.lookup_batch_size == 16
