"""Day-one baseline evidence: real capacity boundary and time-aware recovery.

Synthetic inputs and deterministic service fixtures only. These checks do not
claim equivalence to an acceleration implementation that has not been built.
"""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from attrsc.decompose.schema import Decomposition
from attrsc.cache.eviction import evict_to_capacity
from benchmarks.lmarena_paper.adapters import make_policy, export_policy, restore_policy
from benchmarks.lmarena_paper.capacity import EVICTION_POLICIES
from benchmarks.lmarena_stream.checkpoint import CheckpointStore
from benchmarks.lmarena_stream.contracts import CurrentQuery
from tests.test_lmarena_paper_capacity import Encoder, policy, step
from tests.test_lmarena_paper_runtime import LLM, NativeFixture


class DistinctCapacityEncoder:
    """Unique grouped vectors, without the small fixture's 32-request wraparound."""

    def __init__(self, request_count):
        self.request_count = request_count
        self.groups = 32
        self.members = (request_count + self.groups - 1) // self.groups

    def encode(self, text):
        position = int(text.rsplit(' ', 1)[-1])
        if not 0 <= position < self.request_count:
            raise ValueError('request ID is outside the capacity fixture')
        vector = np.zeros(self.groups + self.members, dtype=np.float32)
        vector[position % self.groups] = np.sqrt(0.9)
        vector[self.groups + position // self.groups] = np.sqrt(0.1)
        return vector


@pytest.mark.parametrize('method', list(EVICTION_POLICIES))
def test_all_eight_cross_actual_capacity_1000(method):
    request_count = 1007
    parameters = {'capacity': 1000}
    encoder = Encoder()
    if method in {'gptcache', 'filtered_gptcache', 'attrsc', 'cortex'}:
        parameters['cosine_threshold'] = 1.1  # Synthetic forced admission.
    if method in {'gencache', 'krites'}:
        # Different IDs have cosine <= .9: no GenCache exact duplicates and
        # below Krites' .92 grey-zone floor. GenCache keeps at most 32 clusters
        # instead of creating a separate cluster for every orthogonal vector.
        encoder = DistinctCapacityEncoder(request_count)
    if method == 'krites':
        parameters.update(cosine_threshold=0.95, grey_zone_width=0.03)
    if method == 'gencache':
        parameters['min_examples'] = 1000000
    if method in {'vcache', 'mvr_cache_online'}:
        parameters['min_real_observations'] = 1000000
    llm = LLM()
    adapter = make_policy(method, parameters, encoder=encoder, llm=llm,
                          decomposer=lambda text: Decomposition(raw_query=text),
                          backend_factory=NativeFixture,
                          training={'first_update_real_pairs': 1000000})
    adapter.initialize(142)
    try:
        for position in range(request_count):
            action, report = step(adapter, position)
            assert action.kind == 'miss'
            assert report.admissions == 1
            assert adapter.size == report.memory.entries == min(position + 1, 1000)
            assert len(adapter._answers) <= 1000
            assert len(adapter._query_origins) <= 1000
        assert adapter.evictions == 7
        assert adapter.diagnostics()['eviction'] == EVICTION_POLICIES[method]
        assert not llm.prompts
        if method == 'krites':
            assert len(adapter.cache._static) == 512
            assert len(adapter.cache._dynamic) == 488
        if method == 'vcache':
            assert adapter.vector_db.index.get_current_count() == 1000
            assert set(adapter._vectors) == set(adapter._origins) == set(adapter._lru)
        if method == 'mvr_cache_online':
            assert set(adapter._state.entries) == set(adapter._state.index) == set(adapter._lru)
    finally:
        adapter.close()


@pytest.mark.parametrize('method', ['attrsc', 'filtered_gptcache'])
def test_checkpoint_preserves_eviction_timestamps_and_fixed_clock_decision(method, tmp_path, monkeypatch):
    import attrsc.cache.eviction as eviction
    original, restored = policy(method), policy(method)
    original.initialize(142)
    restored.initialize(142)
    try:
        for position in range(3):
            step(original, position)
        for index, entry in enumerate(original.cache.entries.values()):
            entry.created_at = 100. + index
            entry.last_hit_at = 1000. + index * 1000
            entry.hit_count = 0
            entry.tier2_exposure_count = 1
            entry.tier2_cos_sum = .8
        saved = deepcopy(export_policy(original))
        store = CheckpointStore(tmp_path, 'day1-timestamp-check', reserve_bytes=0)
        store.save({'engine': {'cursor': 3}, 'policy': saved})
        restore_policy(restored, store.load()['policy'])
        def clocks(adapter):
            return {k: (e.created_at, e.last_hit_at, e.hit_count,
                        e.tier2_exposure_count, e.tier2_cos_sum)
                    for k, e in adapter.cache.entries.items()}
        assert clocks(original) == clocks(restored)
        # Patch only the eviction module's clock, not global process time.
        monkeypatch.setattr(eviction, 'time', SimpleNamespace(time=lambda: 20000.))
        left = evict_to_capacity(original.cache.entries, 2, global_lookup_count=3)
        right = evict_to_capacity(restored.cache.entries, 2, global_lookup_count=3)
        assert left == right == {'attrsc:0'}
        # A timestamp mutation must be visible to the independent comparison,
        # even though the legacy state_digest omits these timestamps.
        restored.cache.entries['attrsc:0'].last_hit_at = 20000.
        assert clocks(original) != clocks(restored)
        assert evict_to_capacity(restored.cache.entries, 2, global_lookup_count=3) == {'attrsc:1'}
    finally:
        original.close()
        restored.close()


@pytest.mark.parametrize('method', ['attrsc', 'filtered_gptcache'])
@pytest.mark.parametrize('threshold_side', ['below', 'equal', 'above'])
def test_float_boundary_preserves_first_candidate_and_readonly_lookup(method, threshold_side):
    adapter = policy(method)
    adapter.initialize(142)
    try:
        adapter.threshold = 1.1
        step(adapter, 0)
        step(adapter, 1, prompt_id=0)  # Equal vectors with different answers.
        score = np.float64(1.)
        adapter.threshold = float(np.nextafter(score, -np.inf) if threshold_side == 'below'
                                  else np.nextafter(score, np.inf) if threshold_side == 'above' else score)
        before = [(k, e.created_at, e.last_hit_at, e.hit_count, e.tier2_exposure_count, e.tier2_cos_sum)
                  for k, e in adapter.cache.entries.items()]
        count = adapter.cache._lookup_count
        decision = adapter.decide(CurrentQuery(2, 2, 'question 0')).action
        assert decision.candidate.entry_id == 'attrsc:0'
        assert decision.candidate.answer == 'answer 0'
        assert decision.kind == ('miss' if threshold_side == 'above' else 'hit')
        assert adapter.cache._lookup_count == count
        assert before == [(k, e.created_at, e.last_hit_at, e.hit_count, e.tier2_exposure_count, e.tier2_cos_sum)
                          for k, e in adapter.cache.entries.items()]
    finally:
        adapter.close()
