"""Paper replay semantics; real local cache adapters, deterministic external services."""
from collections import OrderedDict
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from attrsc.decompose.schema import Decomposition
from benchmarks.lmarena_paper.adapters import METHODS, CausalEncoder
from benchmarks.lmarena_paper.contracts import JudgeTask
from benchmarks.lmarena_paper.runtime import run
from benchmarks.lmarena_stream.adapters.mvr_native import FitResult
from benchmarks.lmarena_stream.contracts import Cost

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / 'configs/attrsc_lmarena_paper_runtime_v1.json').read_text())


class Encoder:
    def encode(self, text):
        return np.array([1., 0.], dtype=np.float32)


class LLM:
    model_id = 'qwen3.5:9b'
    def __init__(self, verdict='YES', unknown=False):
        self.prompts, self.verdict, self.unknown = [], verdict, unknown

    def generate(self, prompt, **kwargs):
        self.prompts.append(prompt)
        if prompt.startswith('Infer the common prompt structure'):
            text = 'print(True)'
        elif prompt.startswith('Infer the common mapping'):
            text = "print('actual synthesized output')"
        elif prompt.startswith('Validate every comparison'):
            text = json.dumps({'valid': [1] * prompt.count('PROGRAM OUTPUT:\n'), 'reason': 'fixture'})
        else:
            text = self.verdict
        return SimpleNamespace(text=text, usage=None if self.unknown else {'prompt_tokens': 7, 'completion_tokens': 3})


class Source:
    def __init__(self, count=8):
        self.verification = {'dataset_manifest_sha256': 'fixture'}
        self.rows, self.references, self.tokens = {}, {}, {}
        self.vectors = np.array([[1, i / 50] for i in range(count)], dtype=np.float32)
        self.vectors /= np.linalg.norm(self.vectors, axis=1, keepdims=True)
        self.embedding_rows = dict(zip(range(count), range(count)))
        for i in range(count):
            row = {'query_id': i, 'query': f'question {i}', 'context_json': json.dumps([
                    {'role': 'user', 'content': 'remember seven'}, {'role': 'assistant', 'content': 'OK'}]),
                   'temporal_reference': 'unknown', 'application_scope': 'assistant',
                   'source_group_id': f'g{i}', 'source_battle_id': f'b{i}', 'evaluation_session_id': f's{i}',
                   'source_winner': 'both_bad', 'private_offline_verdict': 'invalid'}
            task = JudgeTask(row['query'], row['context_json'], row['temporal_reference'], row['application_scope'], f'answer {i}')
            self.rows[i] = row
            self.references[i] = {'answer': task.answer, 'reference_task_id': task.task_id}
            self.tokens[i] = {'baseline_tokens': (i + 1) * 100}

    def order(self, split, seed):
        return list(self.rows)


class NativeFixture:
    """CPU neural state exercises the existing actor/optimizer/reindex checkpoint code."""
    provenance = {'kind': 'synthetic native backend fixture'}
    def __init__(self):
        self.memo = OrderedDict()

    def fresh(self, seed):
        import torch
        torch.manual_seed(seed)
        return SimpleNamespace(version=0, actor=torch.nn.Linear(2, 2), calibrator=torch.nn.Linear(2, 1),
                               optimizer={'steps': 0})

    def measure(self, category, fn):
        return fn(), Cost(category, calls=1, seconds=.01, gpu_seconds=0)

    def encode(self, model, text):
        return np.array([[model.version, 1.]], dtype=np.float32), np.array([1., 0.], dtype=np.float32)

    def score(self, a, b):
        assert a[0][0, 0] == b[0][0, 0]
        return .7

    def new_index(self):
        return {}

    def add_index(self, index, key, representation):
        index[key] = representation

    def candidates(self, index, representation, k):
        return sorted(index)[:k]

    def train(self, model, train, monitor, options, seed):
        import torch
        if not train or not monitor:
            return FitResult(None, 'insufficient_data')
        model = deepcopy(model)
        model.version += 1
        model.optimizer['steps'] += 2
        with torch.no_grad():
            model.actor.weight.add_(.01)
            model.calibrator.weight.add_(.01)
        return FitResult(model, 'epoch_cap', steps=2, epochs=1, initial_monitor_loss=1.,
                         final_monitor_loss=.9, actor_changed=True, calibrator_changed=True)

    def memory(self, model, index):
        return {'model_bytes': 36, 'token_memo_bytes': 0, 'index_bytes': 8 * len(index), 'peak_vram_bytes': 0}


class BudgetedNativeFixture(NativeFixture):
    def train(self, model, train, monitor, options, seed):
        from dataclasses import replace
        result = super().train(model, train, monitor, options, seed)
        steps = min(result.steps, options.max_optimizer_steps_per_update)
        if result.model is not None:
            result.model.optimizer['steps'] -= result.steps - steps
        return replace(result, steps=steps)


def execute(tmp_path, method, *, count=8, stop_after=None, llm=None, **kwargs):
    parameters = dict(CONFIG['methods'][method]['parameters'])
    if method in {'vcache', 'mvr_cache_online'}:
        parameters['min_real_observations'] = 100
    return run(Source(count), tmp_path, method=method, parameters=parameters,
               split='calibration', seed=142, llm=llm or LLM(), answer_encoder=Encoder(),
               decomposer=lambda q: Decomposition(raw_query=q), backend_factory=NativeFixture,
               training={'first_update_real_pairs': 3, 'subsequent_update_new_pairs': 2},
               stop_after=stop_after, checkpoint_every=2, **kwargs)


def trace(path):
    return [json.loads(l) for l in (path / 'trace.jsonl').read_text().splitlines()]


@pytest.mark.parametrize('method', METHODS)
def test_all_eight_context_permissions_actual_answers_and_resume(tmp_path, method):
    full, resumed = tmp_path / 'full', tmp_path / 'resumed'
    a = execute(full, method)
    assert a['status'] == 'COMPLETE', a
    assert a['accounting_complete']
    partial = execute(resumed, method, stop_after=4)
    assert partial['status'] == 'INTERRUPTED'
    b = execute(resumed, method)
    assert b['status'] == 'COMPLETE', b
    expected, actual = trace(full), trace(resumed)
    for x, y in zip(expected, actual):
        assert (x['kind'], x['answer'], x['online_feedback'], x['report']['admissions']) == \
               (y['kind'], y['answer'], y['online_feedback'], y['report']['admissions'])
        assert set(x['request']) == {'query_id', 'query', 'context_json', 'temporal_reference', 'application_scope'}
        assert x['pre_state_sha256'] == y['pre_state_sha256']
        assert len(x['pre_state_sha256']) == 64
    assert expected[0]['kind'] == 'miss'
    assert sum(e['baseline_tokens'] for e in expected) == 3600
    assert a['physical_llm_usage'] == b['physical_llm_usage']
    assert (resumed / 'checkpoints/current.json').exists()
    assert (resumed / 'answers.parquet').exists()


def test_online_verifier_receives_context_without_current_reference_and_ambiguous_is_unresolved(tmp_path):
    backend = LLM('yesterday maybe YES')
    result = execute(tmp_path, 'cortex', count=2, llm=backend)
    assert result['status'] == 'COMPLETE'
    assert result['physical_llm_usage']['calls'] == 3
    assert result['physical_llm_usage']['input_tokens'] == 21
    assert all('remember seven' in p and 'answer 0' in p and 'answer 1' not in p for p in backend.prompts)
    event = trace(tmp_path)[1]
    assert event['online_verdict'] == 'unresolved' and event['kind'] == 'miss'
    assert sum(c['input_tokens'] + c['output_tokens'] for c in event['costs']) == 30
    assert event['online_feedback'] is None


def test_online_context_overflow_is_unresolved_without_billable_call(tmp_path):
    from benchmarks.lmarena_paper.adapters import ContextOverflow
    class Overflow(LLM):
        def preflight(self, *args, **kwargs):
            raise ContextOverflow('fixture')
    backend = Overflow()
    result = execute(tmp_path, 'cortex', count=2, llm=backend)
    assert result['status'] == 'COMPLETE' and result['accounting_complete']
    assert result['physical_llm_usage']['calls'] == 0 and not backend.prompts
    event = trace(tmp_path)[1]
    assert event['online_verdict'] == 'unresolved' and event['kind'] == 'miss'


@pytest.mark.parametrize('method', METHODS)
def test_reference_reads_are_after_miss_and_future_changes_do_not_change_prefix(tmp_path, monkeypatch, method):
    import benchmarks.lmarena_paper.runtime as runtime
    state = {'miss': False}
    factory = runtime.make_policy
    def wrapped_factory(*args, **kwargs):
        policy = factory(*args, **kwargs)
        original_decide, original_update = policy.decide, policy.update
        def decide(request):
            assert set(vars(request)) == {'query_id', 'query', 'context_json', 'temporal_reference',
                                          'application_scope', 'position'}
            state['miss'] = False
            result = original_decide(request)
            state['miss'] = result.action.kind == 'miss'
            return result
        def update(event):
            if event.decision.kind == 'hit':
                assert event.feedback is None
            return original_update(event)
        policy.decide, policy.update = decide, update
        return policy
    monkeypatch.setattr(runtime, 'make_policy', wrapped_factory)
    class Guard(dict):
        def __getitem__(self, key):
            if key == 'answer':
                assert state['miss'], 'current reference read before committed MISS'
            return super().__getitem__(key)
    prefixes = []
    for variant in ('a', 'b'):
        source = Source(3)
        source.rows[2]['query'] = f'private future {variant}'
        source.references[2]['answer'] = f'private future answer {variant}'
        source.references = {qid: Guard(value) for qid, value in source.references.items()}
        parameters = dict(CONFIG['methods'][method]['parameters'])
        destination = tmp_path / variant
        result = run(source, destination, method=method, parameters=parameters, split='calibration', seed=142,
                     llm=LLM(), answer_encoder=Encoder(), decomposer=lambda q: Decomposition(raw_query=q),
                     backend_factory=NativeFixture, checkpoint_every=2)
        assert result['status'] == 'COMPLETE', result
        prefixes.append([(e['kind'], e['answer'], e['audit']) for e in trace(destination)[:2]])
    assert prefixes[0] == prefixes[1]


def test_unknown_usage_stays_incomplete_across_restart(tmp_path):
    first = execute(tmp_path, 'cortex', count=2, llm=LLM(unknown=True))
    assert first['status'] == 'INCOMPLETE' and not first['accounting_complete']
    assert first['physical_llm_usage']['unknown_calls'] >= 1
    second = execute(tmp_path, 'cortex', count=2)
    assert second['status'] == 'COMPLETE' and not second['accounting_complete']
    assert second['physical_llm_usage']['unknown_calls'] >= 1


def test_gencache_records_actual_new_output_and_program_sources(tmp_path):
    result = execute(tmp_path, 'gencache')
    assert result['status'] == 'COMPLETE', result
    hits = [e for e in trace(tmp_path) if e['kind'] == 'hit']
    assert hits and hits[0]['answer'] == 'actual synthesized output'
    assert hits[0]['served_kind'] == 'program_output'
    assert hits[0]['audit']['program']['program_source'] == "print('actual synthesized output')"
    assert hits[0]['audit']['output_kind'] == 'synthesized_program'


def test_filtered_and_attrsc_share_pure_selection_and_tie_order(tmp_path):
    a, b = tmp_path / 'attrsc', tmp_path / 'filtered'
    execute(a, 'attrsc')
    execute(b, 'filtered_gptcache')
    assert [(e['kind'], e['answer'], e['audit']) for e in trace(a)] == \
           [(e['kind'], e['answer'], e['audit']) for e in trace(b)]


def test_encoder_has_only_exposed_queries():
    encoder = CausalEncoder()
    encoder.expose('seen', np.array([1., 0.]))
    assert encoder.encode('seen').tolist() == [1, 0]
    with pytest.raises(ValueError, match='metered backend'):
        encoder.encode('future')


def test_resume_identity_cannot_change_parameters(tmp_path):
    execute(tmp_path, 'gptcache', stop_after=2)
    with pytest.raises(ValueError, match='identity changed'):
        run(Source(), tmp_path, method='gptcache', parameters={'cosine_threshold': .9},
            split='calibration', seed=142)


def budgeted_mvr(path, *, split='calibration', stop_after=None):
    from benchmarks.lmarena_paper.calibration_budget import default_budget
    budget = default_budget()
    budget.update(max_optimizer_steps_per_update=2, max_optimizer_steps_per_trajectory=5)
    parameters = {**CONFIG['methods']['mvr_cache_online']['parameters'], 'min_real_observations': 100}
    return run(Source(20), path, method='mvr_cache_online', parameters=parameters,
               split=split, seed=142, answer_encoder=Encoder(), backend_factory=BudgetedNativeFixture,
               training={'first_update_real_pairs': 3, 'subsequent_update_new_pairs': 2},
               calibration_budget=budget, stop_after=stop_after, checkpoint_every=2)


def test_calibration_step_cap_continues_full_stream_and_survives_resume(tmp_path):
    full, resumed = tmp_path / 'full-budget', tmp_path / 'resumed-budget'
    result = budgeted_mvr(full)
    assert result['status'] == 'COMPLETE' and result['cursor'] == 20 and result['accounting_complete']
    assert result['calibration_step_budget']['known_actual_steps'] == 5
    assert result['calibration_step_budget']['remaining'] == 0
    assert result['diagnostics']['optimizer_steps_total'] == 5
    assert [u['optimizer_steps'] for u in result['diagnostics']['training_updates'] if u['optimizer_steps']] == [2, 2, 1]
    assert result['diagnostics']['model_version'] == result['diagnostics']['index_version']
    assert budgeted_mvr(resumed, stop_after=6)['status'] == 'INTERRUPTED'
    restored = budgeted_mvr(resumed)
    assert restored['status'] == 'COMPLETE' and restored['accounting_complete']
    assert restored['calibration_step_budget'] == result['calibration_step_budget']
    assert [(e['kind'], e['answer'], e['pre_state_sha256']) for e in trace(full)] == [
        (e['kind'], e['answer'], e['pre_state_sha256']) for e in trace(resumed)]


def test_calibration_budget_does_not_change_test_training(tmp_path):
    result = budgeted_mvr(tmp_path, split='test')
    assert result['status'] == 'COMPLETE'
    assert result['diagnostics']['optimizer_steps_total'] > 5
    assert result['diagnostics']['max_optimizer_steps_per_update'] == 2000
    assert result['diagnostics']['max_optimizer_steps_per_trajectory'] is None
    assert 'calibration_step_budget' not in result
    assert not (tmp_path / 'optimizer-step-budget.json').exists()


@pytest.mark.parametrize('method', [m for m in METHODS if m != 'mvr_cache_online'])
def test_non_neural_methods_process_all_requests_and_use_zero_nn_steps(tmp_path, method):
    from benchmarks.lmarena_paper.calibration_budget import default_budget
    result = execute(tmp_path, method, calibration_budget=default_budget())
    assert result['status'] == 'COMPLETE' and result['cursor'] == 8 and result['accounting_complete']
    assert result['calibration_step_budget']['known_actual_steps'] == 0
    assert result['calibration_step_budget']['remaining'] == 4096
    assert result['calibration_step_budget']['training_applicable'] is False


def test_lost_step_ledger_cannot_replenish_checkpoint_budget(tmp_path):
    budgeted_mvr(tmp_path, stop_after=6)
    (tmp_path / 'optimizer-step-budget.json').unlink()
    with pytest.raises(ValueError, match='ledger missing'):
        budgeted_mvr(tmp_path)


def test_unsettled_reservation_stays_charged_after_recovery(tmp_path):
    from benchmarks.lmarena_paper.step_budget import StepBudget
    control = tmp_path / 'control'
    budgeted_mvr(control)
    partial = budgeted_mvr(tmp_path, stop_after=6)
    ledger = StepBudget(tmp_path / 'optimizer-step-budget.json', partial['binding'], 5)
    assert ledger.remaining > 0
    ledger.reserve(ledger.remaining)  # Simulate a worker crash during its next update.
    result = budgeted_mvr(tmp_path)
    assert result['status'] == 'COMPLETE' and result['cursor'] == 20
    assert not result['accounting_complete']
    assert result['calibration_step_budget']['remaining'] == 0
    assert result['calibration_step_budget']['recovered_unknown_reservations'] == 1
    assert result['calibration_step_budget']['known_actual_steps'] < 5
    # The same restored model with less physical allowance is a different
    # auditable state even though the model checkpoint itself is unchanged.
    assert trace(tmp_path)[6]['pre_calibration_step_budget']['remaining'] == 0
    assert trace(control)[6]['pre_calibration_step_budget']['remaining'] > 0
    assert trace(tmp_path)[6]['pre_state_sha256'] != trace(control)[6]['pre_state_sha256']


def test_completed_run_does_not_accept_changed_physical_ledger(tmp_path):
    from benchmarks.lmarena_paper.step_budget import StepBudget
    from benchmarks.lmarena_paper.calibration_budget import default_budget
    result = execute(tmp_path, 'gptcache', calibration_budget=default_budget())
    ledger = StepBudget(tmp_path / 'optimizer-step-budget.json', result['binding'], 4096)
    token = ledger.reserve(1)
    ledger.settle(token, 1)
    with pytest.raises(ValueError, match='ledger changed'):
        execute(tmp_path, 'gptcache', calibration_budget=default_budget())
