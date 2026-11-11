"""Bounded cache behavior: native replacement, fallback LRU, and recovery."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from attrsc.decompose.schema import Decomposition
from benchmarks.lmarena_paper.adapters import make_policy, export_policy, restore_policy
from benchmarks.lmarena_paper.capacity import EVICTION_POLICIES
from benchmarks.lmarena_paper.runtime import state_digest
from benchmarks.lmarena_stream.checkpoint import CheckpointStore
from benchmarks.lmarena_stream.contracts import CurrentQuery, Feedback, Observation, Update
from tests.test_lmarena_paper_runtime import NativeFixture, LLM, Source, run, trace


class Encoder:
    def encode(self, text):
        # Orthogonal questions and answers force genuine insertions.
        vector = np.zeros(32, dtype=np.float32)
        vector[int(text.rsplit(' ', 1)[-1]) % 32] = 1
        return vector


def policy(method, capacity=3):
    options = {'capacity': capacity}
    if method == 'krites':
        options['static_prefix_requests'] = 1
    if method == 'gencache':
        options['min_examples'] = 100
    if method in {'vcache', 'mvr_cache_online'}:
        options['min_real_observations'] = 100
    return make_policy(method, options, encoder=Encoder(), llm=LLM(),
                       decomposer=lambda text: Decomposition(raw_query=text),
                       backend_factory=NativeFixture, training={'first_update_real_pairs': 1000})


def step(adapter, position, prompt_id=None, equivalent=False):
    query = CurrentQuery(position, position, f'question {position if prompt_id is None else prompt_id}')
    action = adapter.decide(query).action
    feedback = None if action.kind == 'hit' else Feedback(
        'miss', f'answer {position}', Observation(action.candidate, equivalent) if action.candidate else None)
    report = adapter.update(Update(query, action, feedback))
    return action, report


@pytest.mark.parametrize('method', EVICTION_POLICIES)
def test_capacity_eviction_cleans_payload_and_survives_checkpoint(method, tmp_path):
    original = policy(method)
    original.initialize(142)
    admissions = 0
    for position in range(8):
        action, report = step(original, position)
        assert action.kind == 'miss'
        admissions += report.admissions
        assert report.memory.entries <= 3
        assert len(original._answers) <= 3
        assert len(original._query_origins) <= 3
    assert original.size == 3
    assert admissions == 8
    assert original.evictions == 5
    assert original.diagnostics()['eviction'] == EVICTION_POLICIES[method]
    saved = deepcopy(export_policy(original))
    store = CheckpointStore(tmp_path, 'bounded-fixture', reserve_bytes=0)
    store.save({'engine': {'cursor': 8}, 'policy': saved})
    restored = policy(method)
    restored.initialize(142)
    restore_policy(restored, store.load()['policy'])
    assert state_digest(export_policy(restored)) == state_digest(saved)
    for position in range(8, 14):
        left, l_report = step(original, position)
        right, r_report = step(restored, position)
        assert left == right
        assert l_report.admissions == r_report.admissions == 1
        assert original.size == restored.size == 3
        assert state_digest(export_policy(original)) == state_digest(export_policy(restored))
    if method == 'vcache':
        assert set(original._vectors) == set(original._origins) == set(original._lru)
        assert original.vector_db.index.get_current_count() == 3
        assert min(original._vectors) > 0  # IDs have gaps after eviction/recovery.
    if method == 'mvr_cache_online':
        assert set(original._state.entries) == set(original._state.index) == set(original._lru)


@pytest.mark.parametrize('method', ['gptcache', 'cortex', 'gencache'])
def test_native_fifo_keeps_insertion_order_after_access(method):
    adapter = policy(method, capacity=2)
    adapter.initialize(142)
    step(adapter, 0)
    step(adapter, 1)
    # GenCache has no ready program yet, so access its existing exemplar only.
    if method != 'gencache':
        assert step(adapter, 2, prompt_id=0)[0].kind == 'hit'
        step(adapter, 3)
    else:
        adapter.cache.lookup('question 0')
        step(adapter, 2)
    assert 'question 0' not in {q for q, _, _ in adapter._resident_items()}
    assert 'question 1' in {q for q, _, _ in adapter._resident_items()}


@pytest.mark.parametrize('method', ['vcache', 'mvr_cache_online'])
def test_lru_touches_selected_candidate_and_preserves_it(method):
    adapter = policy(method, capacity=2)
    adapter.initialize(142)
    step(adapter, 0)
    step(adapter, 1)
    # Select the oldest entry. A paid equivalent observation also counts as an
    # access, even when the Bayesian gate has not yet learned to serve a HIT.
    step(adapter, 2, prompt_id=0, equivalent=True)
    assert list(adapter._lru) == [1, 0]
    step(adapter, 3, prompt_id=0)
    assert set(adapter._lru) == {0, 2 if method == 'vcache' else 3}
    assert 'question 1' not in {q for q, _, _ in adapter._resident_items()}


def test_krites_total_budget_counts_static_tier_and_full_cache_promotion():
    adapter = policy('krites', capacity=2)
    adapter.threshold = .95
    adapter.width = .1
    class GreyEncoder:
        def encode(self, text):
            return np.array([1., 0.]) if text == 'question 0' else np.array([.9, np.sqrt(.19)])
    adapter.encoder.encoder = GreyEncoder()
    adapter.initialize(142)
    step(adapter, 0)
    _, report = step(adapter, 1)
    assert report.admissions == 2  # Both the MISS answer and promotion are admitted.
    assert adapter.size == 2
    assert len(adapter.cache._static) == len(adapter.cache._dynamic) == 1
    assert adapter.cache.capacity == 1 and adapter.evictions == 1


@pytest.mark.parametrize('method', ['attrsc', 'filtered_gptcache'])
def test_lookup_aligned_statistics_commit_before_eviction(method):
    adapter = policy(method, capacity=2)
    adapter.initialize(142)
    step(adapter, 0)
    entry = next(iter(adapter.cache.entries.values()))
    step(adapter, 1, prompt_id=0)
    assert adapter.cache.eviction_policy == 'lookup_aligned'
    assert adapter.cache._lookup_count == 2
    assert entry.hit_count == entry.tier2_exposure_count == 1
    assert entry.tier2_cos_sum == pytest.approx(1.)


@pytest.mark.parametrize('method', EVICTION_POLICIES)
def test_reject_checkpoint_with_old_or_different_capacity(method):
    original = policy(method, capacity=3)
    original.initialize(142)
    state = export_policy(original)
    restored = policy(method, capacity=2)
    restored.initialize(142)
    with pytest.raises(ValueError, match='capacity/eviction'):
        restore_policy(restored, state)
    state.pop('capacity')
    state.pop('eviction')
    with pytest.raises(ValueError, match='capacity/eviction'):
        restore_policy(restored, state)


def test_paper_configuration_and_default_factory_are_bounded():
    path = Path(__file__).resolve().parents[1] / 'configs/attrsc_lmarena_paper_runtime_v1.json'
    config = json.loads(path.read_text())
    assert config['cache']['capacity_entries'] == 1000
    for method, specification in config['methods'].items():
        assert specification['parameters']['capacity'] == 1000
        assert specification['eviction_policy'] == EVICTION_POLICIES[method]
        assert make_policy(method, {}, encoder=Encoder(), llm=LLM()).capacity == 1000


def test_actual_thousand_entry_boundary():
    adapter = policy('gptcache', capacity=1000)
    adapter.threshold = 1.1  # Force insertion without an expensive live service.
    adapter.initialize(142)
    for position in range(1007):
        step(adapter, position)
        assert adapter.size == min(position + 1, 1000)
    assert adapter.evictions == 7
    assert adapter.cache._queries[0] == 'question 7'


@pytest.mark.parametrize('method', ['vcache', 'mvr_cache_online'])
def test_runtime_manifest_and_resume_after_eviction(tmp_path, method):
    class AnswerEncoder:
        def encode(self, text):
            vector = np.zeros(12, dtype=np.float32)
            vector[int(text.split()[-1])] = 1
            return vector
    def execute(path, stop_after=None):
        return run(Source(12), path, method=method,
                   parameters={'capacity': 3, 'min_real_observations': 100},
                   split='calibration', seed=142, answer_encoder=AnswerEncoder(),
                   backend_factory=NativeFixture,
                   training={'first_update_real_pairs': 5, 'subsequent_update_new_pairs': 3},
                   checkpoint_every=2, stop_after=stop_after)
    full, resumed = tmp_path / 'full', tmp_path / 'resumed'
    assert execute(full)['status'] == 'COMPLETE'
    assert execute(resumed, 8)['status'] == 'INTERRUPTED'
    assert execute(resumed)['status'] == 'COMPLETE'
    manifest = json.loads((full / 'run_manifest.json').read_text())
    assert manifest['capacity'] == 3 and manifest['eviction'] is True
    assert manifest['eviction_policy'] == 'lru'
    left, right = trace(full), trace(resumed)
    assert [(e['kind'], e['answer'], e['pre_state_sha256']) for e in left] == [
        (e['kind'], e['answer'], e['pre_state_sha256']) for e in right]
    assert max(e['report']['memory']['entries'] for e in left) == 3
