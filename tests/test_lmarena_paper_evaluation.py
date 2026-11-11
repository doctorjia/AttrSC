"""Independent judging and a complete replay -> audit -> analysis -> freeze fixture."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from attrsc.cache.attrsc import AttrSC
from attrsc.cache.entry import CacheEntry
from attrsc.decompose.schema import AttrType, Decomposition, EntitySubGoal
from benchmarks.lmarena_paper.adapters import readonly_lookup
from benchmarks.lmarena_paper.contracts import JudgeTask
from benchmarks.lmarena_paper.evaluation import analyze_runs, export_tasks, load_judgments
from benchmarks.lmarena_paper.reporting import main_rows
from benchmarks.lmarena_paper.runtime import run, state_digest
from benchmarks.lmarena_paper.selection import choose, register
from benchmarks.lmarena_paper.services import judge_tasks


def test_readonly_snapshot_gate_and_stable_tie_are_side_effect_free():
    cache = AttrSC(max_capacity=float('inf'), missing_attribute_policy='compatible', gate_profile='typed')
    for i in range(2):
        cache.insert(CacheEntry(query=f'past {i}', answer=f'answer {i}',
                                query_embedding=np.array([1., 0.]), entry_id=str(i)))
    query = Decomposition(raw_query='Alice?', sub_goals=[EntitySubGoal(type=AttrType.ENTITY, value='Alice')])
    before = state_digest(vars(cache))
    best, debug = readonly_lookup(cache, query, np.array([1., 0.]), .85)
    assert best.entry_id == '0' and debug['reason'] == 'accepted'
    strict, rejected = readonly_lookup(cache, query, np.array([1., 0.]), .85, gate='strict')
    assert strict is None and rejected['reason'] == 'gate_reject'
    assert readonly_lookup(cache, query, np.array([1., 0.]), .85, gate='none')[0].entry_id == '0'
    assert before == state_digest(vars(cache))
    assert cache.missing_attribute_policy == 'compatible'
    assert all(e.hit_count == e.tier2_exposure_count == 0 for e in cache.entries.values())


class OfflineLLM:
    model_id = 'fixture-independent-judge'
    def __init__(self):
        self.calls = 0

    def generate(self, prompt, **kwargs):
        self.calls += 1
        text = 'bad json' if self.calls < 3 else json.dumps({'verdict': 'valid', 'reason': 'other',
                                    'rationale': 'Verified fixture answer', 'evidence': []})
        return SimpleNamespace(text=text, usage={'prompt_tokens': 10, 'completion_tokens': 2})


def test_independent_judge_finite_retries_usage_and_resume(tmp_path):
    task = JudgeTask('question', '[]', 'unknown', 'assistant', 'answer')
    path = tmp_path / 'tasks.jsonl'
    path.write_text(json.dumps({'task_id': task.task_id, **task.payload()}) + '\n')
    backend = OfflineLLM()
    result = judge_tasks(path, tmp_path / 'judge', backend, identity={'model': backend.model_id},
                         count_input=lambda *a: 15)
    assert result['physical_usage']['calls'] == 3
    assert result['physical_usage']['input_tokens'] == 30
    assert load_judgments(tmp_path / 'judge/judgments.jsonl')[task.task_id]['verdict'] == 'valid'
    again = judge_tasks(path, tmp_path / 'judge', backend, identity={'model': backend.model_id}, count_input=lambda *a: 15)
    assert backend.calls == 3 and again == result
    with pytest.raises(ValueError, match='changed'):
        judge_tasks(path, tmp_path / 'judge', backend, identity={'model': 'changed'}, count_input=lambda *a: 15)


def test_offline_context_overflow_unresolved_without_truncation_or_call(tmp_path):
    task = JudgeTask('long question', '[]', 'unknown', 'assistant', 'answer')
    path = tmp_path / 'tasks.jsonl'
    path.write_text(json.dumps({'task_id': task.task_id, **task.payload()}) + '\n')
    backend = OfflineLLM()
    result = judge_tasks(path, tmp_path / 'judge', backend, identity={'model': backend.model_id},
                         count_input=lambda *a: 50000)
    assert result['physical_usage']['calls'] == 0
    assert load_judgments(tmp_path / 'judge/judgments.jsonl')[task.task_id]['verdict'] == 'unresolved'


def test_end_to_end_formal_fixture_and_tamper_rejection(tmp_path):
    # Imported fixture definitions contain no service calls or benchmark data.
    import runpy
    ns = runpy.run_path(str(Path(__file__).with_name('test_lmarena_paper_runtime.py')))
    source = ns['Source']()
    config = deepcopy(ns['CONFIG'])
    for spec in config['methods'].values():
        spec['search_grid'] = {k: [spec['parameters'][k]] for k in spec['search_grid']}
    config['selection']['bootstrap_replicates'] = 20
    registration = register(source, config, tmp_path / 'registration.json')
    method = 'gptcache'
    cid, parameters = next(iter(registration['configurations'][method].items()))
    directories = []
    for seed in (142, 143, 144):
        destination = tmp_path / str(seed)
        result = run(source, destination, method=method, parameters=parameters, split='calibration', seed=seed,
                     purpose='formal', registration_id=registration['registration_id'])
        assert result['status'] == 'COMPLETE', result
        directories.append(destination)
    task_dir = tmp_path / 'tasks'
    exported = export_tasks(source, directories, task_dir)
    assert exported['events'] == 24
    rows = [json.loads(l) for l in (task_dir / 'tasks.jsonl').read_text().splitlines()]
    assert all(set(r) == {'task_id', 'query', 'context', 'temporal_reference', 'application_scope', 'answer',
                         'evidence', 'rubric_id'} for r in rows)
    assert len(rows) < exported['events'] * 2
    judgments = {r['task_id']: 'valid' for r in rows}
    audit = {'design_id': 'census', 'sample_kind': 'probability', 'complete': True,
             'frame': {t: {'pi': 1, 'stratum': 'all'} for t in judgments}, 'sample': judgments}
    analysis = analyze_runs(source, registration, directories, judgments, audit=audit)
    assert analysis['summary']['status'] == 'COMPLETE'
    assert analysis['summary']['totals']['N'] == 24
    assert analysis['summary']['totals']['B'] == 10800
    points = choose(registration, {method: {cid: analysis}})
    assert all(p['status'] == ('SELECTED' if p['method'] == method else 'INCOMPLETE') for p in points['operating_points'])
    table = main_rows(registration, points, {})
    assert len(table) == 25 and table[0]['method'] == 'no_cache'
    assert all(row['N'] is None for row in table)
    path = directories[0] / 'trace.jsonl'
    events = [json.loads(l) for l in path.read_text().splitlines()]
    events[0]['baseline_tokens'] += 1
    path.write_text(''.join(json.dumps(e) + '\n' for e in events))
    with pytest.raises(ValueError, match='contract'):
        analyze_runs(source, registration, directories, judgments, audit=audit)
