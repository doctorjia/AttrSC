import numpy as np

from attrhc.cache import AttrHC, AttrPayload, CacheEntry, LookupState
from attrhc.decompose.schema import (
    AttrType,
    Decomposition,
    EntitySubGoal,
)


def _entry_with_entity(name: str, answer: str, emb: np.ndarray) -> CacheEntry:
    e = CacheEntry(
        query=f"who is {name}",
        answer=answer,
        query_embedding=emb,
        evidence_ids=[f"doc::{name}"],
        confidence=0.8,
    )
    e.add_attribute(
        AttrType.ENTITY,
        AttrPayload(value=name, embedding=emb, raw_text=name),
    )
    return e


def test_lookup_all_when_single_entity_covered():
    cache = AttrHC(max_capacity=10, sim_threshold=0.95)
    emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    cache.insert(_entry_with_entity("Apple", "tech company", emb))

    decomp = Decomposition(
        raw_query="What is Apple?",
        sub_goals=[EntitySubGoal(value="Apple", confidence=0.9)],
    )
    res = cache.lookup(decomp, sub_goal_embeddings={0: emb})
    assert res.state == LookupState.ALL
    assert res.answer == "tech company"


def test_lookup_none_when_disjoint():
    cache = AttrHC(max_capacity=10, sim_threshold=0.95)
    emb_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    emb_b = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    cache.insert(_entry_with_entity("Apple", "tech company", emb_a))
    decomp = Decomposition(
        raw_query="What is Banana?",
        sub_goals=[EntitySubGoal(value="Banana", confidence=0.9)],
    )
    res = cache.lookup(decomp, sub_goal_embeddings={0: emb_b})
    assert res.state == LookupState.NONE
