"""Opt-in acceptance of paper-v1 replay with the frozen native BGE/GPU backend."""
from dataclasses import asdict
import json
import os

import numpy as np
import pytest

from benchmarks.lmarena_paper.contracts import JudgeTask
from benchmarks.lmarena_paper.calibration_budget import default_budget
from benchmarks.lmarena_paper.runtime import run
from benchmarks.lmarena_stream.adapters.mvr_native import NativeMVR
from benchmarks.lmarena_stream.adapters.mvr_replay import TrainingOptions

pytestmark = pytest.mark.skipif(os.environ.get('MVR_NATIVE_TESTS') != '1',
                               reason='requires isolated MVR environment and local BGE/GPU')


@pytest.mark.parametrize('capacity', [1000, 3])
def test_paper_native_training_reindex_context_and_resume(tmp_path, capacity):
    class Source:
        verification = {'dataset_manifest_sha256': 'synthetic-native-paper-acceptance'}
        def __init__(self):
            self.rows, self.references, self.tokens = {}, {}, {}
            for i in range(10):
                row = {'query_id': i, 'query': 'Discuss caching. Explain eviction policies. Describe training feedback.',
                       'context_json': '[{"role":"user","content":"Explain semantic caching."},'
                                       '{"role":"assistant","content":"We can reuse prior answers."}]',
                       'temporal_reference': 'unknown', 'application_scope': 'assistant',
                       'source_group_id': f'g{i}', 'source_battle_id': f'b{i}', 'evaluation_session_id': f's{i}'}
                task = JudgeTask(row['query'], row['context_json'], 'unknown', 'assistant', str(i))
                self.rows[i], self.references[i], self.tokens[i] = row, {
                    'answer': str(i), 'reference_task_id': task.task_id}, {'baseline_tokens': 30}

        def order(self, split, seed):
            return list(self.rows)

    class AnswerEncoder:
        def encode(self, text):
            vector = np.zeros(10, dtype=np.float32)
            vector[int(text)] = 1
            return vector

    backend = NativeMVR(device='cuda:0', token_memo_items=8)
    options = TrainingOptions(first_update_real_pairs=5, subsequent_update_new_pairs=3,
                              batch_size=2, gradient_accumulation=2, max_optimizer_steps_per_update=1)
    budget = default_budget()
    budget.update(max_optimizer_steps_per_update=1, max_optimizer_steps_per_trajectory=2)
    def execute(path, stop_after=None):
        backend.memo.clear()
        return run(Source(), path, method='mvr_cache_online', parameters={'min_real_observations': 100, 'capacity': capacity},
                   split='calibration', seed=142, backend_factory=lambda: backend, answer_encoder=AnswerEncoder(),
                   training=asdict(options), calibration_budget=budget, checkpoint_every=2, stop_after=stop_after)
    full = execute(tmp_path / 'full')
    assert full['status'] == 'COMPLETE', full
    assert execute(tmp_path / 'resume', 6)['status'] == 'INTERRUPTED'
    resumed = execute(tmp_path / 'resume')
    assert resumed['status'] == 'COMPLETE', resumed
    assert full['accounting_complete'] and resumed['accounting_complete']
    for result in (full, resumed):
        assert result['calibration_step_budget']['known_actual_steps'] == 2
        assert result['calibration_step_budget']['remaining'] == 0
        assert result['calibration_step_budget']['accounting_complete']
        assert result['diagnostics']['optimizer_steps_total'] == 2
        assert result['diagnostics']['model_version'] == result['diagnostics']['index_version'] == 2
        assert all(t['published'] and t['actor_changed'] and t['calibrator_changed']
                   for t in result['diagnostics']['training_updates'])
    traces = [[json.loads(line) for line in (tmp_path / name / 'trace.jsonl').read_text().splitlines()]
              for name in ('full', 'resume')]
    assert [(e['kind'], e['answer'], e['pre_state_sha256']) for e in traces[0]] == [
           (e['kind'], e['answer'], e['pre_state_sha256']) for e in traces[1]]
    assert max(e['report']['memory']['entries'] for e in traces[0]) <= capacity
    assert sum(c['optimizer_steps'] for e in traces[0] for c in e['costs']) == 2
