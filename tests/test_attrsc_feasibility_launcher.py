"""Supervisor failure/timeout checks use tiny local children, no model or API."""
import json
import os
from pathlib import Path
import signal
import sys
from types import SimpleNamespace

import pytest

from scripts import run_attrsc_acceleration_feasibility as runner


def setup_bundle(tmp_path, monkeypatch, jobs, summary_body):
    bundle = tmp_path / 'bundle'
    for name in ('harness', 'receipts', 'logs', 'runs', 'frozen_src'):
        (bundle / name).mkdir(parents=True)
    (tmp_path / 'results').mkdir()
    runner.write(bundle / 'status.json', {'status': 'PREPARED'})
    runner.write(bundle / 'runtime-config.json', {'online_model': {'digest': 'fixture'}})
    runner.write(bundle / 'budget.json', {})
    (bundle / 'harness/feasibility.py').write_text(summary_body + '\n' +
        'def project_feasibility(measurements, budget):\n    return {"status": "NOT_ESTABLISHED"}\n')
    plan = {'repository': str(tmp_path), 'plan_id': 'fixture', 'gaps': runner.GAPS,
            'baseline_proof': {}, 'implementation_sha256': 'fixture', 'bge_path': '/unused',
            'wall_limit_seconds': 60, 'minimum_free_disk_gib': 0, 'jobs': jobs}
    monkeypatch.setattr(runner, 'verify', lambda _: plan)
    monkeypatch.setattr(runner, 'resource_sample', lambda child: {'pid': child.pid})
    monkeypatch.setattr(runner.signal, 'signal', lambda *args: None)
    monkeypatch.setattr(runner.subprocess, 'check_output', lambda *args, **kwargs: '0, 0')
    import httpx
    def fake_get(url, **kwargs):
        model = 'qwen3.5:9b' if ':6388/' in url else 'qwen3-embedding:8b'
        digest = 'fixture' if ':6388/' in url else '64b933495768fbd3b87c20583d379728a07471e0c66733a9df87cd1901b3c44b'
        return SimpleNamespace(raise_for_status=lambda: None,
                               json=lambda: {'models': [{'name': model, 'digest': digest}]})
    monkeypatch.setattr(httpx, 'get', fake_get)
    return bundle


def job(name, timeout=10):
    return {'name': name, 'kind': 'baseline', 'method': 'gptcache', 'config_id': 'fixture',
            'stop_after': 1, 'expected_requests': 8542, 'timeout_seconds': timeout}


def test_summary_failure_preserves_receipts_and_continues(tmp_path, monkeypatch):
    bundle = setup_bundle(tmp_path, monkeypatch, [job('one'), job('two')],
        'def summarize_run(*args, **kwargs):\n    raise ValueError("bad measurement")\n')
    monkeypatch.setattr(runner, 'job_command', lambda *args: [sys.executable, '-c', 'print("fixture")'])
    result = runner.run(bundle)
    assert [r['name'] for r in result['jobs']] == ['one', 'two']
    assert all(r['exit_code'] == 0 and 'summary_error' in r for r in result['jobs'])
    assert result['acceleration_acceptance'] == 'NOT_READY'
    assert result['one_week_feasibility'] == 'NOT_ESTABLISHED'
    assert not list((bundle / 'harness').rglob('*.pyc'))


def test_timeout_cannot_accept_a_complete_result(tmp_path, monkeypatch):
    bundle = setup_bundle(tmp_path, monkeypatch, [job('timeout', .01)],
        'def summarize_run(*args, **kwargs):\n    return {"complete": True, "accounting_complete": True, "committed_events": 8542}\n')
    monkeypatch.setattr(runner, 'job_command', lambda *args: [sys.executable, '-c', 'import time; time.sleep(60)'])
    result = runner.run(bundle)
    receipt = result['jobs'][0]
    assert receipt['outcome'] == 'TIMEOUT' and receipt['exit_code'] != 0
    assert not receipt['measurement_complete'] and not receipt['intended_stop_reached']
    assert runner.read(bundle / 'measurements.json')[0]['complete'] is False
    pid = runner.read(bundle / 'receipts/timeout-process.json')['pid']
    with pytest.raises(ProcessLookupError):
        os.killpg(pid, 0)


def test_stop_preserves_active_job_evidence(tmp_path, monkeypatch):
    bundle = setup_bundle(tmp_path, monkeypatch, [job('stop')],
        'def summarize_run(*args, **kwargs):\n    return {"complete": False, "committed_events": 0}\n')
    code = 'from pathlib import Path; import time; Path(' + repr(str(bundle / 'STOP')) + ').touch(); time.sleep(60)'
    monkeypatch.setattr(runner, 'job_command', lambda *args: [sys.executable, '-c', code])
    with pytest.raises(InterruptedError):
        runner.run(bundle)
    state = runner.read(bundle / 'status.json')
    assert state['status'] == 'INCOMPLETE'
    receipt = runner.read(bundle / 'receipts/stop.json')
    assert receipt['outcome'] == 'ABORTED' and receipt['wall_seconds'] > 0
    assert receipt['exit_code'] != 0


def test_api_credentials_do_not_reach_local_model_processes(monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY', 'secret-fixture')
    monkeypatch.setenv('OPENAI_BASE_URL', 'https://api.deepseek.com')
    local = runner.environment(Path('/source'), '/bge')
    assert 'OPENAI_API_KEY' not in local and 'OPENAI_BASE_URL' not in local
    api = runner.environment(Path('/source'), '/bge', api=True)
    assert api['OPENAI_API_KEY'] == 'secret-fixture'


def test_memory_limit_stops_only_owned_job_and_keeps_receipt(tmp_path, monkeypatch):
    bundle = setup_bundle(tmp_path, monkeypatch, [job('memory')],
        'def summarize_run(*args, **kwargs):\n    return {"complete": False, "committed_events": 0}\n')
    runner.verify(bundle)['max_process_tree_rss_gib'] = 30
    monkeypatch.setattr(runner, 'resource_sample', lambda child: {'rss_bytes': 31 * 1024**3})
    monkeypatch.setattr(runner, 'job_command', lambda *args: [sys.executable, '-c', 'import time; time.sleep(60)'])
    result = runner.run(bundle)
    receipt = result['jobs'][0]
    assert receipt['outcome'] == 'MEMORY_LIMIT' and receipt['exit_code'] != 0
    assert not receipt['measurement_complete']
