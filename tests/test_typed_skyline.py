"""Tests for AttrHC v2 typed skyline retrieval."""
import numpy as np
import pytest
from attrhc.cache.entry import CacheEntry, AttrPayload, AttributeBucket
from attrhc.decompose.schema import AttrType
from attrhc.cache.skyline.typed_skyline import compute_phi, compute_omega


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


def _bucket_with_emb(attr_type, emb):
    bk = AttributeBucket(attr_type=attr_type)
    bk.add(AttrPayload(value="x", embedding=np.asarray(emb, dtype=np.float32)))
    return bk


class FakeSubGoal:
    def __init__(self, tau, emb=None, val=None, start=None, end=None):
        self.type = tau
        self.embedding = np.asarray(emb, dtype=np.float32) if emb is not None else None
        self.value = val
        self.start = start
        self.end = end


def test_phi_entity_identical_embedding():
    emb = np.ones(768, dtype=np.float32)
    entry = _base_entry()
    entry.buckets[AttrType.ENTITY] = _bucket_with_emb(AttrType.ENTITY, emb)
    goal = FakeSubGoal(AttrType.ENTITY, emb=emb)
    phi = compute_phi(AttrType.ENTITY, entry, goal)
    assert abs(phi - 1.0) < 1e-4


def test_phi_entity_orthogonal_embedding():
    emb_a = np.zeros(768, dtype=np.float32); emb_a[0] = 1.0
    emb_b = np.zeros(768, dtype=np.float32); emb_b[1] = 1.0
    entry = _base_entry()
    entry.buckets[AttrType.ENTITY] = _bucket_with_emb(AttrType.ENTITY, emb_a)
    goal = FakeSubGoal(AttrType.ENTITY, emb=emb_b)
    phi = compute_phi(AttrType.ENTITY, entry, goal)
    # cosine=0 → (0+1)/2 = 0.5
    assert abs(phi - 0.5) < 1e-4


def test_phi_entity_empty_bucket_returns_zero():
    entry = _base_entry()
    goal = FakeSubGoal(AttrType.ENTITY, emb=np.ones(768, dtype=np.float32))
    phi = compute_phi(AttrType.ENTITY, entry, goal)
    assert phi == 0.0


def test_phi_time_full_overlap():
    entry = _base_entry(time_ranges=[(1000.0, 2000.0)])
    goal = FakeSubGoal(AttrType.TIME, start="1970-01-01T00:16:40", end="1970-01-01T00:33:20")
    # start=1000, end=2000 same as entry
    phi = compute_phi(AttrType.TIME, entry, goal)
    assert abs(phi - 1.0) < 1e-4


def test_phi_time_no_overlap():
    entry = _base_entry(time_ranges=[(0.0, 1000.0)])
    goal = FakeSubGoal(AttrType.TIME, start="1970-01-01T00:33:20", end="1970-01-01T01:00:00")
    # entry [0,1000], goal [2000, 3600] — no overlap
    phi = compute_phi(AttrType.TIME, entry, goal)
    assert phi == 0.0


def test_phi_numeric_exact_match():
    entry = _base_entry(numeric_vals=[42.0])
    goal = FakeSubGoal(AttrType.NUMERIC, val=42.0)
    phi = compute_phi(AttrType.NUMERIC, entry, goal, numeric_scale=10.0)
    assert abs(phi - 1.0) < 1e-4


def test_phi_numeric_far_value():
    entry = _base_entry(numeric_vals=[0.0])
    goal = FakeSubGoal(AttrType.NUMERIC, val=1000.0)
    phi = compute_phi(AttrType.NUMERIC, entry, goal, numeric_scale=10.0)
    # 1/(1+1000/10) = 1/101 ≈ 0.0099
    assert phi < 0.02


def test_phi_empty_numeric_vals_returns_zero():
    entry = _base_entry(numeric_vals=[])
    goal = FakeSubGoal(AttrType.NUMERIC, val=5.0)
    phi = compute_phi(AttrType.NUMERIC, entry, goal, numeric_scale=10.0)
    assert phi == 0.0


def test_compute_omega_identical_returns_one():
    emb = np.ones(768, dtype=np.float32)
    entry = _base_entry(query_embedding=emb)
    omega = compute_omega(entry, emb, B=10)
    assert omega == 1.0


def test_compute_omega_score_plateau_bins():
    emb_a = np.ones(768, dtype=np.float32)
    emb_b = np.ones(768, dtype=np.float32)
    emb_b[0] += 0.001  # very slightly different
    entry = _base_entry(query_embedding=emb_a)
    # Both should land in same bin
    o1 = compute_omega(entry, emb_a, B=10)
    o2 = compute_omega(entry, emb_b, B=10)
    assert o1 == o2  # score plateau: same bin → same ω
