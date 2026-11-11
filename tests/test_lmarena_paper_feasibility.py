"""A partial, torn, corrupt or under-accounted run must not become a forecast."""
from copy import deepcopy
import hashlib
import json

import pytest

from benchmarks.lmarena_paper.feasibility import project_feasibility, summarize_run


def write_json(path, value):
    path.write_text(json.dumps(value) + '\n')


def fixture_run(directory, count=4, *, method='gptcache', expected=None):
    directory.mkdir()
    expected = count if expected is None else expected
    manifest = {'binding': 'fixture', 'method': method, 'split': 'calibration', 'purpose': 'pilot',
                'expected_requests': expected, 'capacity': 1000, 'eviction_policy': 'fifo'}
    write_json(directory / 'run_manifest.json', manifest)
    cost = {'category': 'training', 'calls': 1, 'seconds': 2., 'gpu_seconds': 1.,
            'optimizer_steps': 3, 'input_tokens': 0, 'output_tokens': 0}
    with (directory / 'trace.jsonl').open('w') as handle:
        for position in range(count):
            event = {'position': position, 'event_id': f'fixture:{position}', 'kind': 'miss',
                'lookup_seconds': .1, 'audit_hash_seconds': .2, 'update_seconds': .3,
                'online_seconds': .4, 'costs': [cost],
                'report': {'costs': [cost], 'memory': {'entries': min(position + 1, 1000)}},
                'answer': 'literal Unicode separator: \u2028 remains inside one JSONL record'}
            handle.write(json.dumps(event, ensure_ascii=False) + '\n')
    (directory / 'embedding-usage.jsonl').write_text('')
    (directory / 'answers.parquet').write_bytes(b'fixture artifact; only hash verification is under test')
    (directory / 'resources.jsonl').write_text('{}\n')
    result = {'status': 'COMPLETE', 'binding': 'fixture', 'cursor': count, 'expected_requests': expected,
        'accounting_complete': True, 'unmeasured_interruption': False, 'error': None,
        'physical_llm_usage': {'calls': 0, 'unknown_calls': 0}, 'setup_costs': [], 'failed_work': [],
        'diagnostics': {'entries': min(count, 1000), 'evictions': max(0, count - 1000)},
        'artifacts': {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                      for name in ('trace.jsonl', 'answers.parquet', 'resources.jsonl')}}
    write_json(directory / 'result.json', result)
    return result


def checkpoint(directory, cursor):
    root = directory / 'checkpoints'
    generation = root / 'generation-fixture'
    generation.mkdir(parents=True)
    lines = (directory / 'trace.jsonl').read_bytes().splitlines(keepends=True)
    write_json(generation / 'state.json', {'@': 'dict', 'items': [
        ['engine', {'@': 'dict', 'items': [['cursor', cursor]]}],
        ['trace_bytes', sum(map(len, lines[:cursor]))]]})
    state = generation / 'state.json'
    write_json(generation / 'manifest.json', {'binding': 'fixture', 'files': {
        'state.json': {'bytes': state.stat().st_size, 'sha256': hashlib.sha256(state.read_bytes()).hexdigest()}}})
    write_json(root / 'current.json', {'generation': generation.name})


def test_complete_segment_boundaries_costs_and_capacity(tmp_path):
    directory = tmp_path / 'run'
    fixture_run(directory, count=4002)
    summary = summarize_run(directory, observed_wall_seconds=5000., expected_requests=4002)
    assert summary['complete'] and summary['accounting_complete']
    assert [part['events'] for part in summary['segments']] == [1000, 1000, 2000, 2]
    assert summary['cost_categories']['training']['calls'] == 4002  # report.costs is duplicate, not additive.
    assert summary['cost_categories']['training']['seconds'] == 8004
    assert summary['segments'][3]['seconds']['online_seconds']['total'] == .8
    assert summary['capacity']['peak_resident_entries'] == 1000
    assert summary['capacity']['evictions'] == 3002
    assert summary['committed_events'] == 4002


@pytest.mark.parametrize('tail', [b'{"position":4', b'{"position":4}\n'])
def test_torn_or_invalid_trace_never_counts_as_complete(tmp_path, tail):
    directory = tmp_path / 'run'
    fixture_run(directory)
    with (directory / 'trace.jsonl').open('ab') as handle:
        handle.write(tail)
    summary = summarize_run(directory, observed_wall_seconds=10., expected_requests=4)
    assert not summary['complete']
    assert summary['committed_events'] == 4
    assert any('trace' in reason for reason in summary['incomplete_reasons'])


def test_running_and_failed_tails_are_not_checkpoint_committed(tmp_path):
    directory = tmp_path / 'run'
    result = fixture_run(directory)
    checkpoint(directory, 2)
    for status in ('RUNNING', 'INCOMPLETE'):
        result.update(status=status, cursor=4)
        write_json(directory / 'result.json', result)
        summary = summarize_run(directory, observed_wall_seconds=10., expected_requests=4)
        assert not summary['complete']
        assert summary['trace_events'] == 4 and summary['committed_events'] == 2
        assert summary['uncommitted_trace_events'] == 2
        assert summary['cost_categories']['training']['calls'] == 2


def test_corrupt_checkpoint_does_not_fall_back_to_success_cursor(tmp_path):
    directory = tmp_path / 'run'
    fixture_run(directory)
    checkpoint(directory, 4)
    (directory / 'checkpoints/generation-fixture/state.json').write_text('{}')
    summary = summarize_run(directory, observed_wall_seconds=10., expected_requests=4)
    assert not summary['complete'] and summary['committed_events'] == 0


def test_unknown_embedding_usage_and_failed_work_are_preserved(tmp_path):
    directory = tmp_path / 'run'
    result = fixture_run(directory)
    result['failed_work'] = [{'reason': 'rolled_back_tail', 'costs': []}]
    write_json(directory / 'result.json', result)
    (directory / 'embedding-usage.jsonl').write_text(
        json.dumps({'success': False, 'seconds': 3, 'input_tokens': None}) + '\n' + '{')
    summary = summarize_run(directory, observed_wall_seconds=10., expected_requests=4)
    assert not summary['complete'] and not summary['accounting_complete']
    assert summary['physical_embedding_usage']['unknown_input_token_calls'] == 1
    assert summary['physical_embedding_usage']['failed_calls'] == 1
    assert summary['physical_embedding_usage']['seconds'] == 3
    assert summary['failed_work'] == result['failed_work']


@pytest.mark.parametrize('mutation', ['count', 'artifact', 'accounting', 'capacity'])
def test_reported_complete_requires_counts_artifacts_accounting_and_capacity(tmp_path, mutation):
    directory = tmp_path / 'run'
    result = fixture_run(directory)
    if mutation == 'count':
        result['cursor'] = 3
    elif mutation == 'artifact':
        (directory / 'answers.parquet').write_bytes(b'changed')
    elif mutation == 'accounting':
        result['physical_llm_usage']['unknown_calls'] = 1
    else:
        manifest = json.loads((directory / 'run_manifest.json').read_text())
        manifest['capacity'] = 3
        write_json(directory / 'run_manifest.json', manifest)
    write_json(directory / 'result.json', result)
    summary = summarize_run(directory, observed_wall_seconds=10., expected_requests=4)
    assert not summary['complete']


def test_only_complete_current_mvr_fullflow_has_conditional_36_run_scenario(tmp_path):
    directory = tmp_path / 'run'
    fixture_run(directory, count=8542, method='mvr_cache_online')
    summary = summarize_run(directory, observed_wall_seconds=3600., expected_requests=8542)
    assert summary['complete']
    partial, other, old_capacity = deepcopy(summary), deepcopy(summary), deepcopy(summary)
    partial.update(complete=False, committed_events=100)
    other['method'] = 'gencache'
    old_capacity['capacity']['limit'] = None
    report = project_feasibility([summary, partial, other, old_capacity], {
        'deadline_budgets_not_estimates': {'total_hours': 168}, 'frozen_plan_id': 'plan'})
    assert report['baseline_only'] and report['status'] == report['one_week_feasibility'] == 'NOT_ESTABLISHED'
    assert report['m2_acceptance_issued'] is False
    assert len(report['mvr_calibration_same_shape_scenarios']) == 1
    assert report['mvr_calibration_same_shape_scenarios'][0]['serial_hours'] == 36
    assert not project_feasibility({'partial': partial}, {})['mvr_calibration_same_shape_scenarios']


def test_missing_run_and_invalid_wall_time_are_not_success(tmp_path):
    summary = summarize_run(tmp_path, observed_wall_seconds=None, expected_requests=8542)
    assert not summary['complete'] and summary['committed_events'] == 0
    assert summary['status'] == 'NOT_STARTED'
    for wall in (-1, 0, float('nan'), float('inf'), True):
        with pytest.raises(ValueError):
            summarize_run(tmp_path, observed_wall_seconds=wall, expected_requests=8542)
