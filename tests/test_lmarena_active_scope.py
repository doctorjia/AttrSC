import copy
import json
from pathlib import Path
import runpy

import pytest

from benchmarks.lmarena_paper.contracts import content_id, JudgeTask
from benchmarks.lmarena_paper.freeze import record
from benchmarks.lmarena_stream.checkpoint import atomic_json
from scripts import attrsc_campaign_scope as scoped
from scripts import run_attrsc_calibration_campaign as parent
from scripts.collect_attrsc_calibration_pool import Pool
from scripts.monitor_attrsc_paper_campaign import calibration_progress, table
from scripts.profile_attrsc_audit_pool import profile
parent_fixture = runpy.run_path(str(Path(__file__).with_name('test_lmarena_paper_campaign.py')))['fixture']


def fixture(tmp_path, monkeypatch):
    queue, reg = parent_fixture(tmp_path)
    queue['execution'] = 'one trajectory at a time; strictly sequential within every trajectory'
    queue['queue_id'] = content_id({k: v for k, v in queue.items() if k != 'queue_id'})
    atomic_json(tmp_path / 'parent-queue.json', queue)
    acceptance = {'acceptance_id': 'scope-unit-only'}
    atomic_json(tmp_path / 'm2-acceptance.json', acceptance)
    atomic_json(tmp_path / 'pause.json', {'status': 'PAUSED_BY_USER'})
    scope = {'active_methods': list(scoped.ACTIVE_METHODS), 'excluded_methods': ['gencache'],
        'authorization': {'source': 'human_user_message',
            'instruction': '跳过GenCache，暂时不把它列为Baseline，然后继续进行实验。依旧每30分钟更新一次实验进度。'},
        'parent_queue': record(tmp_path / 'parent-queue.json'),
        'parent_registration': record(Path(queue['registration_candidate'])),
        'parent_acceptance': record(tmp_path / 'm2-acceptance.json'),
        'pause_receipt': record(tmp_path / 'pause.json'),
        'parent_queue_id': queue['queue_id'], 'registration_id': reg['registration_id'],
        'acceptance_id': acceptance['acceptance_id'],
        'parent_controller_directory': str(tmp_path / 'm3/controller_v1'),
        'policy_parameters_changed': False, 'test_parameters_changed': False, 'new_acceptance_issued': False}
    scope['scope_id'] = content_id(scope)
    atomic_json(tmp_path / 'scope.json', scope)
    active = {**queue, 'parent_queue_id': queue['queue_id'], 'scope_id': scope['scope_id'],
        'scope_amendment': str(tmp_path / 'scope.json'), 'planned_trajectories': 252,
        'jobs': [j for j in queue['jobs'] if j['method'] in scoped.ACTIVE_METHODS]}
    active['queue_id'] = content_id({k: v for k, v in active.items() if k != 'queue_id'})
    monkeypatch.setattr(scoped, 'validate_acceptance', lambda root, reg: acceptance)
    return active, scope, reg, acceptance


def rehash(queue):
    queue['queue_id'] = content_id({k: v for k, v in queue.items() if k != 'queue_id'})


def test_seven_method_subset_preserves_exact_original_jobs(tmp_path, monkeypatch):
    queue, scope, reg, _ = fixture(tmp_path, monkeypatch)
    assert scoped.validate_scope(tmp_path, queue)[1] == reg
    assert len(queue['jobs']) == 252
    assert all(j['method'] != 'gencache' for j in queue['jobs'])
    assert {m: sum(j['method'] == m for j in queue['jobs']) for m in scoped.ACTIVE_METHODS} \
        == dict.fromkeys(scoped.ACTIVE_METHODS, 36)
    assert parent.read(scope['parent_queue']['path'])['queue_id'] == scope['parent_queue_id']


@pytest.mark.parametrize('change', ['parameter', 'test_split', 'output_prefix', 'include_gencache'])
def test_scoped_queue_cannot_change_parameters_or_adopt_other_prefixes(tmp_path, monkeypatch, change):
    queue, scope, _, _ = fixture(tmp_path, monkeypatch)
    queue = copy.deepcopy(queue)
    if change == 'parameter': queue['jobs'][0]['parameters']['cosine_threshold'] = .1
    elif change == 'test_split': queue['jobs'][0]['split'] = 'test'
    elif change == 'output_prefix': queue['jobs'][0]['output'] = str(tmp_path / 'old-pilot')
    else:
        queue['jobs'].append(next(j for j in parent.read(scope['parent_queue']['path'])['jobs'] if j['method'] == 'gencache'))
    rehash(queue)
    with pytest.raises(ValueError, match='unchanged parent trajectories'):
        scoped.validate_scope(tmp_path, queue)


def test_user_exclusion_does_not_authorize_dropping_another_baseline(tmp_path, monkeypatch):
    queue, scope, _, _ = fixture(tmp_path, monkeypatch)
    scope['active_methods'].remove('mvr_cache_online')
    scope['scope_id'] = content_id({k: v for k, v in scope.items() if k != 'scope_id'})
    atomic_json(tmp_path / 'scope.json', scope)
    queue['scope_id'] = scope['scope_id']; rehash(queue)
    with pytest.raises(ValueError, match='explicit seven-method'):
        scoped.validate_scope(tmp_path, queue)


def test_amendment_does_not_bypass_actual_m2_acceptance(tmp_path, monkeypatch):
    queue, _, _, _ = fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(scoped, 'validate_acceptance', parent.validate_acceptance)
    with pytest.raises(ValueError, match='acceptance identity'):
        scoped.validate_scope(tmp_path, queue)


def test_partial_trajectory_cannot_be_carried_forward(tmp_path, monkeypatch):
    queue, scope, reg, acceptance = fixture(tmp_path, monkeypatch)
    job = queue['jobs'][0]; path = Path(job['output']); path.mkdir(parents=True)
    atomic_json(path / 'result.json', {'status': 'RUNNING', 'cursor': 100})
    with pytest.raises(ValueError, match='no parent completion receipt'):
        scoped.carry_forward(tmp_path, job, queue, scope, reg, acceptance)
    assert parent.read(path / 'result.json')['status'] == 'RUNNING'


def test_monitor_uses_active_252_jobs_and_hides_excluded_method(tmp_path, monkeypatch):
    queue, _, _, _ = fixture(tmp_path, monkeypatch)
    atomic_json(tmp_path / 'active-queue.json', queue)
    extra = {'prepared_calibration_queue': 'active-queue.json', 'active_scope_amendment': 'scope.json',
        'm3_controller_directory': 'controller', 'rows': [['E1 正式校准', '未完成', '审核与选点待完成']]}
    atomic_json(tmp_path / 'campaign-stages.json', extra)
    for method in ('gptcache', 'filtered_gptcache'):
        job = next(j for j in queue['jobs'] if j['method'] == method)
        Path(job['output']).mkdir(parents=True)
        atomic_json(Path(job['output']) / 'result.json', {'status': 'COMPLETE', 'accounting_complete': True,
            'cursor': 8542, 'expected_requests': 8542})
    methods = calibration_progress(tmp_path, extra)
    assert set(methods) == set(scoped.ACTIVE_METHODS)
    assert sum(x['planned'] for x in methods.values()) == 252
    text = table(tmp_path)
    assert '2/252' in text and '| GenCache |' not in text


def test_active_audit_frame_rejects_excluded_method_exposures(tmp_path):
    pool = Pool(tmp_path / 'frame.sqlite', {'schema_version': 2, 'active_methods': list(scoped.ACTIVE_METHODS)})
    task = JudgeTask('q', '[]', '', '', 'a')
    with pool.db:
        pool.task(task, 'source')
        for role in ('served', 'paired_reference'):
            pool.db.execute('INSERT INTO exposures VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',
                ('event', role, task.task_id, 'source', 'gencache', 'c', 142, 0, 1, 'hit', 7, '{}'))
    with pytest.raises(ValueError, match='excluded or unknown'):
        profile(pool.db)
    pool.db.close()
