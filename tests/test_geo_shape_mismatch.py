"""Regression test for shape-mismatch bug in _geo_match / _entity_match.

Background
----------
When `build_crag_db.py` enriches the doc DB with `DocEnricher(text_enc)` (no
`geo_encoder` passed), `doc.geo_embs` is the 768-dim text-encoder fallback.
But on the sub-goal side, `pipeline._encode_sub_goals` *always* calls
`self.geo_enc.encode(...)` which returns an 8-dim vector. Calling
`np.dot(sg_n_8, e_n_768)` raises:

  ValueError: shapes (8,) and (768,) not aligned: 8 (dim 0) != 768 (dim 0)

The error propagates out of `SkylineRetriever.retrieve_for_subgoals` and is
caught (broad except) by the eval loop, silently killing 61/700 CRAG queries
(8.7%). All 61 are queries with a `GeoSubGoal`.

This test pins the fix: both `_geo_match` and `_entity_match` should silently
return 0.0 (no match) when sg_emb shape is incompatible with doc emb shape,
mirroring the existing defensive check in `_phi_pres_vector` (L433-434).
"""
from __future__ import annotations

import numpy as np
import pytest

from attrhc.decompose.schema import (
    AttrType,
    EntitySubGoal,
    GeoSubGoal,
)
from attrhc.retrieval.skyline_retriever import _entity_match, _geo_match


# ── Repro the exact failure from production ────────────────────────────────


def test_geo_match_with_mismatched_dims_returns_zero_not_raises():
    """The pre-fix bug: 8-dim sg_emb × 768-dim doc.geo_embs raises ValueError.

    Post-fix: returns 0.0 (no match) and does not raise.
    """
    doc_emb_768 = np.random.RandomState(0).randn(768).astype(np.float32)
    sg_emb_8 = np.random.RandomState(1).randn(8).astype(np.float32)

    # Minimal stub matching the legacy retrieval document protocol.
    class _Doc:
        pass

    doc = _Doc()
    doc.geo_embs = [doc_emb_768]
    doc.geo_names = ["Vancouver"]  # name-based fallback could match, but we want embedding=True
    g = GeoSubGoal(name="California", lat=None, lon=None)

    # Before the fix this raises ValueError; after the fix it returns 0.0
    score = _geo_match(g, doc, sg_emb_8, embedding=True)
    assert score == 0.0, f"expected 0.0 (no embedding match) when dims mismatch, got {score}"


def test_entity_match_with_mismatched_dims_returns_zero_not_raises():
    """Same defensive check should apply to _entity_match (precaution).

    Use a sub-goal value that does NOT substring-match the doc's entity
    names, so the only way the function could return a non-zero score is
    via the embedding cosine — which must be skipped due to dim mismatch.
    """
    doc_emb_768 = np.random.RandomState(0).randn(768).astype(np.float32)
    sg_emb_8 = np.random.RandomState(1).randn(8).astype(np.float32)

    class _Doc:
        pass

    doc = _Doc()
    doc.entity_embs = [doc_emb_768]
    doc.entity_names = ["Apple Inc"]   # no overlap with "Microsoft"
    g = EntitySubGoal(type=AttrType.ENTITY, value="Microsoft")

    score = _entity_match(g, doc, sg_emb_8, embedding=True)
    assert score == 0.0, f"expected 0.0 (no embedding match) when dims mismatch, got {score}"


# ── Verify matching dims still work normally ──────────────────────────────


def test_geo_match_with_matched_dims_still_works():
    """When both sides are 8-dim, the match should compute a real cosine."""
    np.random.seed(0)
    sg_emb = np.random.randn(8).astype(np.float32)
    doc_emb_close = sg_emb + 0.01 * np.random.randn(8).astype(np.float32)  # very close

    class _Doc:
        pass

    doc = _Doc()
    doc.geo_embs = [doc_emb_close]
    doc.geo_names = ["Vancouver"]
    g = GeoSubGoal(name="California", lat=None, lon=None)

    score = _geo_match(g, doc, sg_emb, embedding=True)
    assert 0.0 < score <= 1.0, f"expected positive cosine, got {score}"


def test_entity_match_with_matched_dims_still_works():
    """When both sides are 768-dim, the match should compute a real cosine."""
    np.random.seed(0)
    sg_emb = np.random.randn(768).astype(np.float32)
    doc_emb_close = sg_emb + 0.01 * np.random.randn(768).astype(np.float32)

    class _Doc:
        pass

    doc = _Doc()
    doc.entity_embs = [doc_emb_close]
    doc.entity_names = ["Apple Inc"]
    g = EntitySubGoal(type=AttrType.ENTITY, value="Apple")

    score = _entity_match(g, doc, sg_emb, embedding=True)
    assert 0.0 < score <= 1.0, f"expected positive cosine, got {score}"


# ── Substring fallback should still work when embedding is off ────────────


def test_geo_match_substring_fallback_still_works():
    """When embedding=False (A2 text-only mode), substring match on names."""
    class _Doc:
        pass

    doc = _Doc()
    doc.geo_embs = [np.zeros(768, dtype=np.float32)]  # irrelevant
    doc.geo_names = ["Vancouver, Canada"]
    g = GeoSubGoal(name="vancouver", lat=None, lon=None)

    # embedding=False forces substring path
    score = _geo_match(g, doc, sg_emb=None, embedding=False)
    assert score == 1.0, "substring match should score 1.0"


def test_entity_match_substring_fallback_still_works():
    class _Doc:
        pass

    doc = _Doc()
    doc.entity_embs = [np.zeros(768, dtype=np.float32)]
    doc.entity_names = ["Apple Inc"]
    g = EntitySubGoal(type=AttrType.ENTITY, value="apple")

    score = _entity_match(g, doc, sg_emb=None, embedding=False)
    assert score == 1.0, "substring match should score 1.0"
