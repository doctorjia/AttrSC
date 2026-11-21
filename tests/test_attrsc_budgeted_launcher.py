import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.lmarena_paper.contracts import content_id
from scripts import launch_attrsc_budgeted_experiment as launch
from tests.test_attrsc_budgeted_calibration_campaign import prepared


def test_new_monitor_plan_preserves_jobs_and_parent_bytes(prepared):
    args, queue, _, _ = prepared
    parent_path = Path(queue['parent_plan']['path'])
    before = parent_path.read_bytes()
    engineering = Path(queue['frozen_source']).parent
    generated = launch.make_queue(args.root, parent_path, engineering, args.root / 'new-runs')
    assert generated['jobs'] == queue['jobs']
    assert generated['parent_plan'] == queue['parent_plan']
    plan = launch.monitoring_plan(json.loads(before), generated, engineering, {'synthetic': True})
    assert plan['jobs'] == generated['jobs']
    assert plan['registration_id'] == generated['registration_id']
    assert content_id({k: v for k, v in plan.items() if k != 'plan_id'}) == plan['plan_id']
    assert parent_path.read_bytes() == before
    assert all('/new-runs/' in job['output'] for job in plan['jobs'])


@pytest.mark.parametrize('failed_stage', ['M2_SHARED_RESOURCE_ACCEPTANCE',
    'M2_LOADED_MODEL_RESOURCES', 'M2_ISSUE_ACCEPTANCE'])
def test_failed_acceptance_never_starts_formal_controller(prepared, monkeypatch, failed_stage):
    args, queue, _, _ = prepared
    root = args.root
    original_engineering = Path(queue['frozen_source']).parent
    from scripts import run_attrsc_m2_engineering as engineering_module
    monkeypatch.setattr(launch, 'execution_environment', lambda _: {})
    output = root / 'startup'
    config = root / 'config.json'
    config.write_text('{}')
    (root / 'status.json').write_text(json.dumps({'launch_authorization': {'synthetic': True}}))
    (root / 'active-pilot.json').write_text(json.dumps({'terra_directory': '/synthetic/pilot',
                                                      'local_judges_directory': '/synthetic/judges'}))
    settings = SimpleNamespace(root=root, output=output, revision='synthetic', config=config,
                               parent_plan=Path(queue['parent_plan']['path']), audit=root / 'audit')
    supervisor = launch.Supervisor(settings)
    def prepare(destination, *_):
        import shutil
        shutil.copytree(original_engineering, destination, dirs_exist_ok=True)
    monkeypatch.setattr(engineering_module, 'prepare', prepare)
    monkeypatch.setattr(launch, 'make_queue', lambda *_: queue)
    stages = []
    def child(stage, *_, **__):
        stages.append(stage)
        if stage == failed_stage:
            raise RuntimeError('synthetic failed acceptance')
    monkeypatch.setattr(supervisor, 'child', child)
    with pytest.raises(RuntimeError, match='synthetic failed acceptance'):
        supervisor.run()
    assert stages[-1] == failed_stage
    assert 'FORMAL_CALIBRATION' not in stages
    assert not supervisor.formal_started
    assert not (root / 'm2-acceptance.json').exists()


@pytest.mark.parametrize('purpose,expected', [('pilot', False), ('formal', True)])
def test_formal_status_requires_actual_formal_worker(tmp_path, monkeypatch, purpose, expected):
    monkeypatch.setattr(launch, 'execution_environment', lambda _: {})
    args = SimpleNamespace(root=tmp_path, output=tmp_path / 'startup', revision='synthetic')
    supervisor = launch.Supervisor(args)
    supervisor.out.mkdir()
    status = supervisor.controller / 'status.json'
    status.parent.mkdir(parents=True)
    status.write_text(json.dumps({'status': 'RUNNING', 'job_id': 'job'}))
    worker_path = supervisor.controller / 'diagnostics/job/active-worker.json'
    worker_path.parent.mkdir(parents=True)
    worker_path.write_text(json.dumps({'pid': 234, 'command': ['python', '--purpose', purpose]}))
    monkeypatch.setattr(launch.subprocess, 'Popen', lambda *a, **k: SimpleNamespace(pid=123, poll=lambda: 0))
    supervisor.child('FORMAL_CALIBRATION', 'synthetic.py', [], status, formal=True)
    state = launch.read(tmp_path / 'status.json')
    assert state['formal_runs_started'] is expected
    assert state['formal_controller_pid'] == 123
    assert state['active_worker']['pid'] == 234


def test_m2_worker_owns_and_inherits_shared_serial_lock(tmp_path, monkeypatch):
    import fcntl
    monkeypatch.setattr(launch, 'execution_environment', lambda _: {})
    args = SimpleNamespace(root=tmp_path, output=tmp_path / 'startup', revision='synthetic')
    supervisor = launch.Supervisor(args)
    supervisor.out.mkdir()
    def popen(*_, **kwargs):
        assert len(kwargs['pass_fds']) == 1
        with (tmp_path / 'calibration-supervisor.lock').open('a') as competing:
            with pytest.raises(BlockingIOError):
                fcntl.flock(competing, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return SimpleNamespace(pid=123, poll=lambda: 0)
    monkeypatch.setattr(launch.subprocess, 'Popen', popen)
    supervisor.child('M2_EIGHT_LIVE_PROBES', 'synthetic.py', [])
    with (tmp_path / 'calibration-supervisor.lock').open('a') as released:
        fcntl.flock(released, fcntl.LOCK_EX | fcntl.LOCK_NB)
