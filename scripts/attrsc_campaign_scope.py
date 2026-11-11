"""User-authorized method exclusion, with immutable parent experiment identities.

The per-trajectory registration and M2 evidence stay unchanged. A separate scope
amendment selects seven methods and explicitly carries forward closed raw runs.
This module never issues acceptance, changes a policy, or evaluates test data.
"""
from pathlib import Path

from benchmarks.lmarena_paper.contracts import content_id
from benchmarks.lmarena_paper.freeze import sha256, record
from scripts.run_attrsc_calibration_campaign import (
    read, require, validate_plan, validate_acceptance, completed_job, now,
)

ACTIVE_METHODS = ('gptcache', 'filtered_gptcache', 'cortex', 'krites',
                  'vcache', 'mvr_cache_online', 'attrsc')


def validate_scope(root, queue):
    root = Path(root).resolve()
    require(content_id({k: v for k, v in queue.items() if k != 'queue_id'}) == queue.get('queue_id'),
            'active queue identity changed')
    scope = read(queue['scope_amendment'])
    require(content_id({k: v for k, v in scope.items() if k != 'scope_id'}) == scope.get('scope_id')
            == queue.get('scope_id'), 'scope amendment identity changed')
    require(scope.get('active_methods') == list(ACTIVE_METHODS)
            and scope.get('excluded_methods') == ['gencache']
            and scope.get('authorization', {}).get('source') == 'human_user_message'
            and scope.get('authorization', {}).get('instruction')
            == '跳过GenCache，暂时不把它列为Baseline，然后继续进行实验。依旧每30分钟更新一次实验进度。',
            'scope requires the explicit seven-method user authorization')
    for key in ('parent_queue', 'parent_registration', 'parent_acceptance', 'pause_receipt'):
        item = scope[key]
        require(sha256(Path(item['path'])) == item['sha256'], key + ' changed')
    parent = read(scope['parent_queue']['path'])
    reg = validate_plan(root, parent)
    acceptance = validate_acceptance(root, reg)
    require(scope['parent_queue_id'] == parent['queue_id'] == queue['parent_queue_id']
            and scope['registration_id'] == reg['registration_id'] == queue['registration_id']
            and scope['acceptance_id'] == acceptance['acceptance_id'], 'parent evidence binding changed')
    require(Path(scope['parent_registration']['path']).resolve() == Path(parent['registration_candidate']).resolve()
            and Path(scope['parent_acceptance']['path']).resolve() == root / 'm2-acceptance.json',
            'scope must retain the original registration and acceptance')
    selected = [j for j in parent['jobs'] if j['method'] in ACTIVE_METHODS]
    require(queue['jobs'] == selected and len(selected) == queue['planned_trajectories'] == 252,
            'active jobs differ from the unchanged parent trajectories')
    for key in ('registration_candidate', 'implementation_sha256', 'dataset_manifest_sha256',
                'frozen_source', 'frozen_source_manifest_sha256', 'execution'):
        require(queue[key] == parent[key], 'active queue changed ' + key)
    require(scope['policy_parameters_changed'] is False and scope['test_parameters_changed'] is False
            and scope['new_acceptance_issued'] is False, 'scope is not a new method/acceptance')
    require(Path(scope['parent_controller_directory']).resolve()
            == root / 'm3/controller_v1', 'parent controller identity changed')
    return scope, reg, acceptance


def load_active(root, queue_path=None):
    root = Path(root).resolve()
    if queue_path is None:
        queue_path = root / read(root / 'campaign-stages.json')['prepared_calibration_queue']
    queue = read(queue_path)
    scope, reg, acceptance = validate_scope(root, queue)
    return queue, scope, reg, acceptance


def parent_completion(root, job, scope, reg, acceptance):
    """Verify a genuinely closed parent run; never adopt a partial old prefix."""
    jid = content_id(job)
    path = Path(scope['parent_controller_directory']) / 'job-receipts' / f'{jid}.json'
    require(path.exists(), 'no parent completion receipt; existing prefix cannot be adopted')
    receipt = read(path)
    require(content_id({k: v for k, v in receipt.items() if k != 'receipt_id'}) == receipt.get('receipt_id')
            and receipt['status'] == 'COMPLETE_RAW_TRAJECTORY'
            and receipt['job_id'] == jid and receipt['queue_id'] == scope['parent_queue_id'],
            'parent completion receipt changed')
    result = completed_job(job, reg, acceptance)
    require(receipt['result'] == result, 'parent raw result changed')
    archive = Path(root) / 'archives/calibration' / job['method'] / job['config_id'] / f'seed-{job["seed"]}.tar.zst'
    require(sha256(archive) == receipt['checkpoint_archive']['archive_sha256'], 'parent archive changed')
    measurement = Path(scope['parent_controller_directory']) / 'diagnostics' / f'{jid}-receipt.json'
    require(read(measurement)['exit_code'] == 0, 'parent measurement was not successful')
    return receipt, record(path), record(measurement)


def carry_forward(root, job, queue, scope, reg, acceptance):
    require(job in queue['jobs'] and job['method'] in ACTIVE_METHODS, 'excluded/unregistered job')
    original, origin, measurement = parent_completion(root, job, scope, reg, acceptance)
    receipt = {'status': 'COMPLETE_RAW_TRAJECTORY', 'job_id': content_id(job),
        'queue_id': queue['queue_id'], 'scope_id': scope['scope_id'],
        'acceptance_id': acceptance['acceptance_id'],
        'execution_origin': 'CARRIED_FORWARD_UNCHANGED_FORMAL_TRAJECTORY',
        'carried_forward_from': {**origin, 'receipt_id': original['receipt_id']},
        'measurement_receipt': measurement, 'result': original['result'],
        'checkpoint_archive': original['checkpoint_archive'], 'at_hkt': now()}
    receipt['receipt_id'] = content_id(receipt)
    return receipt


def verify_completion(root, job, queue, scope, reg, acceptance, path):
    receipt = read(path)
    require(job in queue['jobs'] and job['method'] in ACTIVE_METHODS, 'excluded/unregistered job')
    require(content_id({k: v for k, v in receipt.items() if k != 'receipt_id'}) == receipt.get('receipt_id')
            and receipt['status'] == 'COMPLETE_RAW_TRAJECTORY'
            and receipt['job_id'] == content_id(job) and receipt['queue_id'] == queue['queue_id']
            and receipt['scope_id'] == scope['scope_id']
            and receipt['acceptance_id'] == acceptance['acceptance_id'], 'scoped completion receipt changed')
    require(completed_job(job, reg, acceptance) == receipt['result'], 'scoped raw result changed')
    measurement = receipt['measurement_receipt']
    require(sha256(Path(measurement['path'])) == measurement['sha256']
            and read(measurement['path'])['exit_code'] == 0, 'scoped measurement changed')
    archive = Path(root) / 'archives/calibration' / job['method'] / job['config_id'] / f'seed-{job["seed"]}.tar.zst'
    require(sha256(archive) == receipt['checkpoint_archive']['archive_sha256'], 'scoped archive changed')
    if receipt['execution_origin'] == 'CARRIED_FORWARD_UNCHANGED_FORMAL_TRAJECTORY':
        original, origin, measured = parent_completion(root, job, scope, reg, acceptance)
        require(receipt['carried_forward_from'] == {**origin, 'receipt_id': original['receipt_id']}
                and measured == measurement, 'carry-forward lineage changed')
    else:
        require(receipt['execution_origin'] == 'NEW_FORMAL_TRAJECTORY_UNDER_SCOPE_AMENDMENT'
                and receipt.get('empty_output_verified') is True, 'fresh run origin missing')
    return receipt
