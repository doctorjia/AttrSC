from __future__ import annotations

import numpy as np

from attrhc.cache import AttrSC
from attrhc.cache.entry import CacheEntry
from experiments.exp_v7_main import _load_attrsc_warmup_state


def test_load_attrsc_warmup_state_refits_population_learner(tmp_path):
    cache = AttrSC(max_capacity=2)
    entry = CacheEntry(
        query="who won the test event in 2024?",
        answer="example answer",
        query_embedding=np.ones(8, dtype=np.float32),
    )
    entry.learner_observations = [
        ((0.95, 0.8, 0.8), 1),
        ((0.94, 0.8, 0.8), 1),
        ((0.93, 0.7, 0.7), 1),
        ((0.92, 0.7, 0.7), 1),
        ((0.91, 0.6, 0.6), 1),
        ((0.90, 0.6, 0.6), 1),
        ((0.89, 0.7, 0.7), 1),
        ((0.88, 0.7, 0.7), 1),
        ((0.87, 0.6, 0.6), 1),
        ((0.86, 0.6, 0.6), 1),
        ((0.85, 0.5, 0.5), 1),
        ((0.84, 0.5, 0.5), 1),
        ((0.62, 0.2, 0.2), 0),
        ((0.61, 0.2, 0.2), 0),
        ((0.60, 0.1, 0.1), 0),
        ((0.59, 0.1, 0.1), 0),
        ((0.58, 0.2, 0.2), 0),
        ((0.57, 0.2, 0.2), 0),
        ((0.56, 0.1, 0.1), 0),
        ((0.55, 0.1, 0.1), 0),
        ((0.54, 0.2, 0.2), 0),
        ((0.53, 0.2, 0.2), 0),
        ((0.52, 0.1, 0.1), 0),
        ((0.51, 0.1, 0.1), 0),
    ]
    cache.entries[entry.entry_id] = entry

    state_path = tmp_path / "warmup_state.pkl"
    cache.save_state(state_path)

    loaded_cache, learner = _load_attrsc_warmup_state(
        str(state_path),
        capacity=2,
        fallback_threshold=0.85,
        label="test",
    )

    stats = learner.stats(loaded_cache)
    assert len(loaded_cache.entries) == 1
    assert stats["entries_with_data"] == 1
    assert stats["entries_fitted"] == 1
    assert stats["has_pop_model"] is True
    assert loaded_cache.entries[entry.entry_id].learner_coefs is not None
