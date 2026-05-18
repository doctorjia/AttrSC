"""Tests for greedy batch cache merge."""
import numpy as np
import pytest
from attrhc.cache.entry import CacheEntry
from attrhc.cache.batch_merge import compute_covers, greedy_batch_merge


def _entry(answer_token_len=100, entry_id=None):
    e = CacheEntry(
        query="q",
        answer="a",
        query_embedding=np.ones(768, dtype=np.float32),
        answer_token_len=answer_token_len,
    )
    if entry_id:
        e.entry_id = entry_id
    return e


def test_compute_covers_returns_pairs_above_threshold():
    e = _entry(entry_id="e1")
    all_pairs = {(0, 0), (1, 0)}
    phi_fn = lambda entry, j, k: 1.0
    omega_fn = lambda entry, j: 1.0
    covered = compute_covers(e, all_pairs, phi_fn, omega_fn, theta_tau=0.5, theta_omega=0.7)
    assert covered == {(0, 0), (1, 0)}


def test_compute_covers_below_threshold_excluded():
    e = _entry(entry_id="e1")
    all_pairs = {(0, 0)}
    phi_fn = lambda entry, j, k: 0.3   # below theta_tau=0.5
    omega_fn = lambda entry, j: 1.0
    covered = compute_covers(e, all_pairs, phi_fn, omega_fn, theta_tau=0.5, theta_omega=0.7)
    assert covered == set()


def test_greedy_picks_cheapest_covering_entry():
    e_cheap = _entry(answer_token_len=50, entry_id="cheap")
    e_expensive = _entry(answer_token_len=200, entry_id="expensive")
    all_pairs = {(0, 0)}
    covers_map = {"cheap": {(0, 0)}, "expensive": {(0, 0)}}
    result = greedy_batch_merge(
        [e_cheap, e_expensive],
        all_pairs,
        precomputed_covers=covers_map,
    )
    assert len(result) == 1
    assert result[0].entry_id == "cheap"


def test_greedy_selects_minimum_set():
    e1 = _entry(answer_token_len=100, entry_id="e1")
    e2 = _entry(answer_token_len=100, entry_id="e2")
    e3 = _entry(answer_token_len=100, entry_id="e3")
    all_pairs = {(0, 0), (1, 0)}
    covers_map = {"e1": {(0, 0), (1, 0)}, "e2": {(0, 0)}, "e3": {(1, 0)}}
    result = greedy_batch_merge([e1, e2, e3], all_pairs, precomputed_covers=covers_map)
    assert len(result) == 1
    assert result[0].entry_id == "e1"


def test_greedy_partial_cover_returns_what_it_can():
    e1 = _entry(answer_token_len=100, entry_id="e1")
    all_pairs = {(0, 0), (1, 0)}
    covers_map = {"e1": {(0, 0)}}
    result = greedy_batch_merge([e1], all_pairs, precomputed_covers=covers_map)
    assert len(result) == 1
    assert result[0].entry_id == "e1"
