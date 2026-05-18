"""Integration tests for AttrHC v2 lookup_batch."""
import numpy as np
import pytest
from attrhc.cache.attrhc import AttrHC, BatchLookupResult
from attrhc.cache.entry import AttrPayload, AttributeBucket, CacheEntry
from attrhc.decompose.schema import AttrType, Decomposition


def _cache(skyline_mode="v2", **kwargs):
    return AttrHC(max_capacity=100, skyline_mode=skyline_mode, **kwargs)


def _emb(val=1.0, dim=768):
    return np.full(dim, val, dtype=np.float32)


def _entry_with_entity(entity_emb, query_emb, answer="answer", confidence=0.9):
    e = CacheEntry(
        query="q", answer=answer,
        query_embedding=query_emb,
        confidence=confidence,
        answer_token_len=len(answer.split()),
    )
    bk = AttributeBucket(attr_type=AttrType.ENTITY)
    bk.add(AttrPayload(value="entity", embedding=entity_emb))
    e.buckets[AttrType.ENTITY] = bk
    return e


def _decomp_with_entity(entity_emb):
    """Create a Decomposition with one ENTITY sub-goal."""
    # Read attrhc/decompose/schema.py to get the correct subgoal class name
    # This uses a simple object with .type and .embedding attributes
    class SimpleSubGoal:
        def __init__(self, tau, emb):
            self.type = tau
            self.embedding = emb
    class SimpleDecomp:
        def __init__(self, sub_goals):
            self.sub_goals = sub_goals
    sg = SimpleSubGoal(AttrType.ENTITY, entity_emb)
    return SimpleDecomp([sg])


def test_lookup_batch_returns_list_of_results():
    cache = _cache()
    entity_emb = _emb(1.0)
    entry = _entry_with_entity(entity_emb, _emb(1.0))
    cache.insert(entry)

    decomp = _decomp_with_entity(entity_emb)
    results = cache.lookup_batch(
        decomps=[decomp],
        query_embeddings=[_emb(1.0)],
    )
    assert isinstance(results, list)
    assert len(results) == 1


def test_lookup_batch_hit_returns_answer():
    cache = _cache()
    entity_emb = _emb(1.0)
    entry = _entry_with_entity(entity_emb, _emb(1.0), answer="cached answer")
    cache.insert(entry)

    decomp = _decomp_with_entity(entity_emb)
    results = cache.lookup_batch(
        decomps=[decomp],
        query_embeddings=[_emb(1.0)],
    )
    assert results[0].covered_pairs  # non-empty means cache contributed


def test_lookup_batch_empty_cache_returns_empty_coverage():
    cache = _cache()
    decomp = _decomp_with_entity(_emb(1.0))
    results = cache.lookup_batch(
        decomps=[decomp],
        query_embeddings=[_emb(1.0)],
    )
    assert results[0].covered_pairs == set()
    assert results[0].chosen_entries == []


def test_lookup_batch_two_queries_shared_entry():
    cache = _cache()
    entity_emb = _emb(1.0)
    entry = _entry_with_entity(entity_emb, _emb(1.0), answer="shared answer")
    cache.insert(entry)

    decomp = _decomp_with_entity(entity_emb)
    results = cache.lookup_batch(
        decomps=[decomp, decomp],
        query_embeddings=[_emb(1.0), _emb(1.0)],
    )
    assert len(results) == 2
    all_chosen_ids = {e.entry_id for r in results for e in r.chosen_entries}
    assert len(all_chosen_ids) == 1  # single shared entry
