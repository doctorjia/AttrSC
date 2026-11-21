#!/usr/bin/env python3
"""Execute the new eight-method calibration queue after matching real M2 acceptance.

No queue, registration, acceptance, or campaign-root status is created by this
controller. The controller owns only its --output journal and the queue's fresh
run_root. Unknown interruptions fail closed; known billed failures resume the
same run directory and physical optimizer ledger.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.lmarena_paper.calibration_budget import default_budget, resolve_training
from benchmarks.lmarena_paper.contracts import content_id
from benchmarks.lmarena_paper.freeze import record, sha256
from benchmarks.lmarena_paper.runtime import usage_summary
from benchmarks.lmarena_paper.selection import validate_registration
from benchmarks.lmarena_stream.checkpoint import atomic_json
from scripts.prepare_attrsc_calibration_budget import load_plan, METHODS
from scripts.run_attrsc_calibration_campaign import completed_job as base_completed_job, now, read, require
from scripts.run_attrsc_m2_live_probes import embedding_costs
from scripts.pilot_attrsc_lmarena_paper import measured_child
from scripts.rotate_attrsc_checkpoints import rotate
from scripts import verify_attrsc_calibration_resources as resource_checks


def verify_record(value):
    require(record(Path(value['path'])) == {k: value[k] for k in ('path', 'bytes', 'sha256')},
            'immutable evidence changed: ' + value['path'])


def verify_id(value, key):
    require(content_id({k: v for k, v in value.items() if k != key}) == value.get(key), key + ' changed')


def validate_queue(root, queue):
    """Bind a new source/registration to exactly the parent plan's ordered jobs."""
    root = Path(root).resolve()
    verify_id(queue, 'queue_id')
    verify_record(queue['parent_plan'])
    parent, _, old_reg, _ = load_plan(queue['parent_plan']['path'])
    require(parent['plan_id'] == queue['parent_plan']['plan_id'], 'parent plan identity changed')
    reg = read(queue['registration_candidate'])
    validate_registration(reg)
    require(reg['registration_id'] != old_reg['registration_id'], 'a new budget registration is required')
    require(all(reg[k] == queue[k] for k in ('registration_id', 'implementation_sha256', 'dataset_manifest_sha256')),
            'queue registration/source mismatch')
    require(reg['protocol_id'] == 'attrsc_lmarena_paper_ai_audit_v2'
            and reg['dataset_manifest_sha256'] == old_reg['dataset_manifest_sha256']
            and reg['orders'] == old_reg['orders'] and reg['configurations'] == old_reg['configurations'],
            'dataset, orders, or registered grid changed')
    expected_config = deepcopy(old_reg['config'])
    expected_config['calibration_budget'] = default_budget()
    require(reg['config'] == expected_config, 'only the shared calibration budget may amend the parent config')
    require(queue['budget_policy_id'] == content_id(default_budget()), 'shared calibration budget changed')
    require(set(reg['configurations']) == set(METHODS) and len(queue['jobs']) == 288,
            'all eight methods and 288 jobs are required')
    source = Path(queue['frozen_source']).resolve()
    manifest_path = source.parent / 'source-manifest.json'
    require(sha256(manifest_path) == queue['frozen_source_manifest_sha256'], 'frozen source manifest changed')
    source_manifest = read(manifest_path)
    require({'scripts/run_attrsc_lmarena_paper.py', 'scripts/verify_attrsc_calibration_resources.py'}
            <= set(source_manifest['files']),
            'worker entrypoint and resource collector must be included in the frozen source manifest')
    for name, expected in source_manifest['files'].items():
        path = source / name
        require(path.resolve().is_relative_to(source) and sha256(path) == expected, 'frozen source changed: ' + name)
    implementation = {str(p.relative_to(source)): sha256(p) for directory in ('benchmarks', 'baseline', 'attrsc')
                      for p in sorted((source / directory).rglob('*.py')) if 'MVR-Cache' not in p.parts}
    require(content_id(implementation) == reg['implementation_sha256'], 'frozen implementation differs from registration')
    run_root = Path(queue['run_root']).resolve()
    require(run_root.is_relative_to(root) and run_root != root, 'fresh run_root must be below the campaign root')
    old_outputs = {Path(j['output']).resolve() for j in parent['jobs']}
    for old, job in zip(parent['jobs'], queue['jobs']):
        require({k: v for k, v in old.items() if k != 'output'} ==
                {k: v for k, v in job.items() if k != 'output'}, 'parent job order, parameters, or interpreter changed')
        path = run_root / job['method'] / job['config_id'] / f'seed-{job["seed"]}'
        require(Path(job['output']).resolve() == path and path not in old_outputs,
                'job output must be fresh and under run_root')
        require(job['parameters']['capacity'] == 1000, 'capacity must remain 1000')
    return reg, source_manifest


def validate_acceptance(path, queue, reg):
    acceptance = read(path)
    verify_id(acceptance, 'acceptance_id')
    require(acceptance.get('status') == 'ACCEPTED' and acceptance.get('acceptance_issued') is True
            and acceptance.get('registration_id') == reg['registration_id']
            and acceptance.get('implementation_sha256') == reg['implementation_sha256'],
            'new matching M2 acceptance is required')
    require(set(acceptance.get('methods', {})) == set(METHODS), 'M2 must accept all eight methods')
    required_global = {'source_and_registration', 'semantic_regressions_and_native_gpu',
        'terra_raw_evidence_usage_and_resume', 'eight_live_runs_and_gencache_construction',
        'actual_cortex_krites_verification', 'complete_fullflow_unicode_exports_resources',
        'storage_and_lossless_recovery'}
    require(required_global <= set(acceptance.get('checks', {})) and all(
        acceptance['checks'][name].get('status') == 'VERIFIED' for name in required_global),
        'real global M2 evidence is incomplete')
    common = list(acceptance.get('common_evidence', []))
    require(bool(common), 'M2 common evidence is missing')
    for method, value in acceptance['methods'].items():
        checks = {'semantics', 'billing', 'recovery', 'calibration_step_budget', 'shared_calibration_resources'}
        if method == 'mvr_cache_online':
            checks |= {'cuda', 'training', 'reindex'}
        require(value.get('status') == 'ACCEPTED' and value.get('runtime_environment_id')
                and value.get('evidence') and all(value.get('checks', {}).get(k) is True for k in checks),
                'method lacks budget/resource M2 acceptance: ' + method)
        common += value['evidence']
    for evidence in common:
        verify_record(evidence)
    fullflow = acceptance['checks']['complete_fullflow_unicode_exports_resources']['detail']
    require(fullflow.get('events') == 8542 and set(fullflow.get('artifacts', {})) ==
            {'trace.jsonl', 'answers.parquet', 'resources.jsonl'}, 'full calibration flow was not accepted')
    budget = acceptance.get('calibration_budget', {})
    require(budget.get('policy_id') == queue['budget_policy_id']
            and budget.get('checks') == {'step_budget': True, 'shared_resources': True}
            and budget.get('resource_evidence'), 'budget/resource acceptance is missing')
    for evidence in budget['resource_evidence']:
        verify_record(evidence)
        receipt = read(evidence['path'])
        require(receipt.get('evidence'), 'resource acceptance requires raw evidence records')
        for raw in receipt['evidence']:
            verify_record(raw)
        require(receipt.get('status') == 'VERIFIED'
                and receipt.get('registration_id') == reg['registration_id']
                and receipt.get('implementation_sha256') == reg['implementation_sha256']
                and receipt.get('policy_id') == queue['budget_policy_id']
                and receipt.get('resources') == default_budget()['resources']
                and receipt.get('local_model_services_in_scope') is True
                and receipt.get('enforcement_kind') == 'single_host_physical_capacity_and_serial_trajectory_lock'
                and receipt.get('numerical_threads') == 1
                and receipt.get('other_experiment_gpu_workers') == [],
                'shared resource limits lack matching real enforcement evidence')
        physical = receipt.get('physical', {})
        require(physical.get('gpu_uuid') and physical.get('gpu_count') == 1
                and physical.get('gpu_memory_mib') == 32768 and 'V100' in physical.get('gpu_model', '')
                and physical.get('cpu_affinity') == list(range(8))
                and 37 * 1024**3 <= physical.get('ram_total_bytes', 0) <= 40 * 1024**3
                and physical.get('swap_total_bytes') == 0, 'physical shared host differs from accepted resource profile')
    return acceptance


def ledger_summary(directory, binding):
    """Read only: never recover or refund an unfinished reservation here."""
    envelope = read(Path(directory) / 'optimizer-step-budget.json')
    require(set(envelope) == {'payload', 'sha256'}, 'invalid optimizer ledger envelope')
    payload = envelope['payload']
    # StepBudget uses the default ASCII JSON encoding for its checksum.
    import hashlib
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    require(envelope['sha256'] == digest and payload['schema_version'] == 1
            and payload['binding'] == binding and payload['limit'] == 4096,
            'optimizer ledger identity or checksum changed')
    actual = 0
    for item in payload['reservations'].values():
        require(item.get('status') == 'settled' and type(item.get('actual_steps')) is int
                and type(item.get('reserved_steps')) is int
                and 0 <= item['actual_steps'] <= item['reserved_steps'] <= 128,
                'unknown/unsettled optimizer work cannot be resumed automatically')
        actual += item['actual_steps']
    require(actual <= 4096, 'optimizer trajectory budget exceeded')
    return {'limit': 4096, 'charged_steps': actual, 'remaining': 4096 - actual,
            'known_actual_steps': actual, 'unknown_reserved_steps': 0, 'unsettled_reservations': 0,
            'recovered_unknown_reservations': 0, 'accounting_complete': True}


def validate_run_identity(job, reg, acceptance):
    path = Path(job['output'])
    manifest, result = read(path / 'run_manifest.json'), read(path / 'result.json')
    verify_id(manifest, 'binding')
    require(result['binding'] == manifest['binding'], 'result binding changed')
    expected = {'purpose': 'formal', 'split': 'calibration', 'method': job['method'],
        'seed': job['seed'], 'parameters': job['parameters'], 'order_sha256': job['order_sha256'],
        'registration_id': reg['registration_id'], 'implementation_sha256': reg['implementation_sha256'],
        'dataset_manifest_sha256': reg['dataset_manifest_sha256'], 'protocol_id': reg['protocol_id'],
        'evaluation_reference': 'ai_terra', 'expected_requests': 8542,
        'calibration_budget': reg['config']['calibration_budget'],
        'training': resolve_training(reg['config'], job['method'], 'calibration')}
    require(all(manifest.get(k) == v for k, v in expected.items())
            and content_id(manifest['runtime_environment']) == acceptance['methods'][job['method']]['runtime_environment_id'],
            'budgeted formal run identity changed')
    summary = ledger_summary(path, manifest['binding'])
    require(all(result.get('calibration_step_budget', {}).get(k) == v for k, v in summary.items()),
            'result and physical step ledger differ')
    require(result['calibration_step_budget'].get('unit') == 'native_nn_optimizer_step'
            and result['calibration_step_budget'].get('max_optimizer_steps_per_update') == 128
            and result['calibration_step_budget'].get('training_applicable') is (job['method'] == 'mvr_cache_online'),
            'step accounting unit or per-update limit changed')
    require(job['method'] == 'mvr_cache_online' or summary['charged_steps'] == 0,
            'non-neural method consumed native NN steps')
    return manifest, result


def completed_job(job, reg, acceptance):
    manifest, result = validate_run_identity(job, reg, acceptance)
    checked = base_completed_job(job, reg, acceptance)
    path = Path(job['output'])
    count = 0
    with (path / 'trace.jsonl').open() as stream:
        for line in stream:
            require(line.endswith('\n'), 'incomplete trace line')
            event = json.loads(line)
            require(event['position'] == count and event['event_id'] == f'{manifest["binding"]}:{count}',
                    'trace positions or binding changed')
            require(all(c.get('optimizer_steps', 0) <= 128 for c in event['costs'] if c['category'] == 'training'),
                    'per-update optimizer cap exceeded')
            count += 1
    require(count == 8542, 'partial trace cannot count as complete')
    return {**checked, 'optimizer_step_ledger': record(path / 'optimizer-step-budget.json'),
            'calibration_step_budget': result['calibration_step_budget']}


def resume_allowed(job, reg, acceptance):
    path = Path(job['output'])
    _, result = validate_run_identity(job, reg, acceptance)
    require(result['status'] in {'INTERRUPTED', 'INCOMPLETE'} and not result.get('unmeasured_interruption')
            and (path / 'checkpoints/current.json').is_file(),
            'unknown partial run requires inspection; automatic restart refused')
    require(result['status'] != 'INCOMPLETE' or result.get('failed_work'),
            'failure has no measured failed-work record')
    usage = usage_summary(path / 'usage.jsonl')[0] if (path / 'usage.jsonl').exists() else {
        'calls': 0, 'input_tokens': 0, 'output_tokens': 0, 'unknown_calls': 0}
    require(not usage['unknown_calls'] and usage == result['physical_llm_usage'], 'unknown physical LLM usage')
    embedded = embedding_costs(path / 'embedding-usage.jsonl')
    require(not embedded['unknown_input_token_calls'] and not embedded['failed_calls'], 'unknown embedding usage')


def archive_job(job, archive):
    rotated = rotate(Path(job['output']), archive)
    receipt = read(str(archive) + '.json')
    name = 'optimizer-step-budget.json'
    require(name in receipt['files'] and receipt['files'][name]['sha256'] == sha256(Path(job['output']) / name),
            'lossless archive must preserve the physical step ledger')
    return rotated


def worker_environment(queue):
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
           'NUMEXPR_NUM_THREADS': '1', 'VECLIB_MAXIMUM_THREADS': '1', 'TOKENIZERS_PARALLELISM': 'false',
           'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'PYTHONPATH': queue['frozen_source']}
    bge = Path('/root/.cache/huggingface/hub/models--BAAI--bge-base-en-v1.5')
    env['BGE_MODEL_PATH'] = str(bge / 'snapshots' / (bge / 'refs/main').read_text().strip())
    return env


def next_attempt(diagnostics):
    """A failed preflight gets a fresh sample; an unknown worker never restarts."""
    indices = []
    for path in diagnostics.glob('attempt-*'):
        value = path.name.split('-')[1].split('.')[0]
        require(value.isdecimal(), 'invalid attempt evidence name')
        indices.append(int(value))
    for log in diagnostics.glob('attempt-*.log'):
        require(log.with_name(log.stem + '-receipt.json').is_file(),
                'unreceipted worker attempt; inspect before recovery')
    return max(indices, default=-1) + 1


def preflight_resources(queue, reg, acceptance, root, lock, output, evidence_dir):
    require(Path(resource_checks.__file__).resolve() ==
            Path(queue['frozen_source']).resolve() / 'scripts/verify_attrsc_calibration_resources.py',
            'resource preflight must run from the registered frozen source')
    receipt = resource_checks.collect(Path(queue['registration_candidate']), output, evidence_dir,
                                      root, held_lock=lock)
    verify_id(receipt, 'receipt_id')
    require(read(output) == receipt, 'resource preflight receipt was not persisted')
    require(receipt.get('status') == 'VERIFIED'
            and receipt.get('registration_id') == reg['registration_id']
            and receipt.get('implementation_sha256') == reg['implementation_sha256']
            and receipt.get('policy_id') == queue['budget_policy_id']
            and receipt.get('resources') == reg['config']['calibration_budget']['resources'],
            'current worker resource preflight failed: ' + receipt.get('error', 'identity mismatch'))
    accepted_gpus = {read(value['path'])['physical']['gpu_uuid']
                     for value in acceptance['calibration_budget']['resource_evidence']}
    require(len(accepted_gpus) == 1 and receipt.get('physical', {}).get('gpu_uuid') in accepted_gpus,
            'current GPU differs from the M2 accepted physical GPU')
    require(receipt.get('evidence'), 'current resource preflight has no raw evidence')
    for raw in receipt['evidence']:
        verify_record(raw)
    return record(output)


def run(args):
    root, out = args.root.resolve(), args.output.resolve()
    queue = read(args.queue)
    reg, source = validate_queue(root, queue)
    acceptance = validate_acceptance(args.acceptance, queue, reg)
    if args.validate_only:
        return {'status': 'VERIFIED_CONFIGURATION_AND_ACCEPTANCE', 'queue_id': queue['queue_id'], 'jobs': 288,
                'launch_performed': False}
    out.mkdir(parents=True, exist_ok=True)
    with (root / 'calibration-supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = {'queue_id': queue['queue_id'], 'registration_id': reg['registration_id'],
            'acceptance_id': acceptance['acceptance_id'], 'budget_policy_id': queue['budget_policy_id'],
            'source_manifest_sha256': queue['frozen_source_manifest_sha256'],
            'controller_harness': {name: sha256(ROOT / name) for name in (
                'scripts/run_attrsc_budgeted_calibration_campaign.py', 'scripts/run_attrsc_calibration_campaign.py',
                'scripts/prepare_attrsc_calibration_budget.py', 'scripts/run_attrsc_m2_live_probes.py',
                'scripts/pilot_attrsc_lmarena_paper.py', 'scripts/rotate_attrsc_checkpoints.py',
                'scripts/verify_attrsc_calibration_resources.py',
                'scripts/archive_attrsc_paper_run.py', 'benchmarks/lmarena_paper/calibration_budget.py',
                'benchmarks/lmarena_paper/contracts.py', 'benchmarks/lmarena_paper/freeze.py',
                'benchmarks/lmarena_paper/runtime.py', 'benchmarks/lmarena_paper/selection.py',
                'benchmarks/lmarena_stream/checkpoint.py')},
            'execution': 'serial; same physical ledger on retry'}
        launch = out / 'launch.json'
        if launch.exists():
            require(read(launch) == identity, 'controller launch identity changed')
        else:
            require(not any(Path(j['output']).exists() for j in queue['jobs']), 'new launch requires fresh output directories')
            atomic_json(launch, identity)
        receipts = out / 'job-receipts'
        receipts.mkdir(exist_ok=True)
        starts = out / 'job-starts'
        starts.mkdir(exist_ok=True)
        env, complete = worker_environment(queue), 0
        atomic_json(out / 'supervisor.json', {'pid': os.getpid(), 'queue_id': queue['queue_id'], 'at_hkt': now()})
        try:
            for index, job in enumerate(queue['jobs']):
                jid, path = content_id(job), Path(job['output'])
                done, started = receipts / f'{jid}.json', starts / f'{jid}.json'
                archive = out / 'archives' / job['method'] / job['config_id'] / f'seed-{job["seed"]}.tar.zst'
                if done.exists():
                    saved = read(done)
                    verify_id(saved, 'receipt_id')
                    require(saved['job_id'] == jid and saved['queue_id'] == queue['queue_id']
                            and saved['acceptance_id'] == acceptance['acceptance_id'], 'job receipt binding changed')
                    require(completed_job(job, reg, acceptance) == saved['result'], 'completed job changed')
                    require(sha256(archive) == saved['checkpoint_archive']['archive_sha256'], 'archive changed')
                    for evidence in saved['attempt_receipts']:
                        verify_record(evidence)
                    require(saved.get('resource_receipts'), 'completed run has no resource preflight receipts')
                    for evidence in saved['resource_receipts']:
                        verify_record(evidence)
                        for raw in read(evidence['path'])['evidence']:
                            verify_record(raw)
                    archive_receipt = read(str(archive) + '.json')
                    verify_id(archive_receipt, 'receipt_id')
                    require(archive_receipt['files']['optimizer-step-budget.json']['sha256'] ==
                            saved['result']['optimizer_step_ledger']['sha256'], 'archive lost the physical ledger')
                    complete += 1
                    continue
                if started.exists():
                    require(read(started) == {'job_id': jid, 'queue_id': queue['queue_id'], 'output': str(path)},
                            'job start identity changed')
                    diagnostics = out / 'diagnostics' / jid
                    require(path.exists() or not (any(diagnostics.glob('attempt-*.log'))
                            or any(diagnostics.glob('attempt-*-receipt.json'))),
                            'started run directory disappeared; cannot reset its budget')
                else:
                    require(not path.exists(), 'unowned existing prefix; cannot adopt prior work')
                    atomic_json(started, {'job_id': jid, 'queue_id': queue['queue_id'], 'output': str(path)})
                already_complete = path.exists() and (path / 'result.json').exists() and read(path / 'result.json').get('status') == 'COMPLETE'
                if not already_complete:
                    if path.exists():
                        resume_allowed(job, reg, acceptance)
                    require(shutil.disk_usage(root).free > 25 * 1024**3, 'disk reserve low')
                    atomic_json(out / 'current-job.json', {**job, 'job_id': jid, 'queue_index': index,
                                                           'queue_id': queue['queue_id'], 'at_hkt': now()})
                    atomic_json(out / 'status.json', {'status': 'RUNNING', 'job_id': jid, 'queue_index': index,
                        'completed_trajectories': complete, 'planned_trajectories': 288, 'at_hkt': now()})
                    diagnostics = out / 'diagnostics' / jid
                    # Every retry has a new measurement receipt; failed receipts are immutable.
                    attempt = next_attempt(diagnostics)
                    stage = f'attempt-{attempt:04d}'
                    command = [job['interpreter'], str(Path(queue['frozen_source']) / 'scripts/run_attrsc_lmarena_paper.py'),
                        '--bundle', source['data_directory'], 'run', '--registration', queue['registration_candidate'],
                        '--method', job['method'], '--config-id', job['config_id'], '--split', 'calibration',
                        '--seed', str(job['seed']), '--purpose', 'formal', '--acceptance', str(args.acceptance.resolve()),
                        '--output', str(path)]
                    preflight_resources(queue, reg, acceptance, root, lock,
                        diagnostics / f'{stage}-resources-acceptance.json', diagnostics / f'{stage}-resource-evidence')
                    observed = measured_child(command, env, diagnostics, stage)
                    require(observed['exit_code'] == 0, 'worker failed; retain charges and inspect before same-ledger recovery')
                checked = completed_job(job, reg, acceptance)
                rotated = archive_job(job, archive)
                saved = {'status': 'COMPLETE_RAW_TRAJECTORY', 'job_id': jid, 'queue_id': queue['queue_id'],
                    'acceptance_id': acceptance['acceptance_id'], 'result': checked, 'checkpoint_archive': rotated,
                    'attempt_receipts': [record(p) for p in sorted((out / 'diagnostics' / jid).glob('attempt-*-receipt.json'))],
                    'resource_receipts': [record(p) for p in sorted((out / 'diagnostics' / jid).glob('attempt-*-resources-acceptance.json'))],
                    'at_hkt': now()}
                saved['receipt_id'] = content_id(saved)
                atomic_json(done, saved)
                complete += 1
            status = {'status': 'RAW_CALIBRATION_COMPLETE', 'completed_trajectories': complete,
                'planned_trajectories': 288, 'audit_and_selection_complete': False, 'at_hkt': now()}
            atomic_json(out / 'status.json', status)
            return status
        except BaseException as exc:
            atomic_json(out / 'status.json', {'status': 'INCOMPLETE', 'error': str(exc),
                'completed_trajectories': complete, 'planned_trajectories': 288, 'at_hkt': now()})
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'queue', 'acceptance', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args(argv)
    print(json.dumps(run(args), ensure_ascii=False))


if __name__ == '__main__':
    main()
