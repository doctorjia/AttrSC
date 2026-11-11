#!/usr/bin/env python3
"""Run the user-amended seven-method grid using unchanged accepted trajectories."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.lmarena_paper.contracts import content_id
from benchmarks.lmarena_paper.freeze import record, sha256
from benchmarks.lmarena_stream.checkpoint import atomic_json
from scripts.run_attrsc_calibration_campaign import read, require, now, completed_job
from scripts.attrsc_campaign_scope import load_active, carry_forward, verify_completion
from scripts.pilot_attrsc_lmarena_paper import measured_child
from scripts.rotate_attrsc_checkpoints import rotate


def run(args):
    root, out = args.root.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = (root / 'calibration-supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    queue, scope, reg, acceptance = load_active(root, args.queue)
    dependencies = ['run_attrsc_active_calibration_campaign.py', 'attrsc_campaign_scope.py',
        'run_attrsc_calibration_campaign.py', 'rotate_attrsc_checkpoints.py',
        'archive_attrsc_paper_run.py', 'pilot_attrsc_lmarena_paper.py', 'run_attrsc_m2_live_probes.py']
    harness = {'scripts/' + name: sha256(ROOT / 'scripts' / name) for name in dependencies}
    capture = out / 'harness.json'
    if capture.exists():
        require(read(capture) == harness, 'active controller harness changed')
    else:
        for name in harness:
            target = out / 'harness' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
        atomic_json(capture, harness)
    atomic_json(out / 'supervisor.json', {'pid': os.getpid(), 'started_at_hkt': now(),
        'queue_id': queue['queue_id'], 'scope_id': scope['scope_id']})
    receipts = out / 'job-receipts'
    receipts.mkdir(exist_ok=True)
    total, completed = len(queue['jobs']), 0
    identity = {'queue_id': queue['queue_id'], 'scope_id': scope['scope_id'],
        'parent_queue_id': queue['parent_queue_id'], 'registration_id': reg['registration_id'],
        'acceptance_id': acceptance['acceptance_id'], 'per_trajectory_registration_unchanged': True,
        'active_methods': scope['active_methods'], 'execution': queue['execution']}
    launch = out / 'launch.json'
    if launch.exists(): require(read(launch) == identity, 'active launch identity changed')
    else: atomic_json(launch, identity)
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
        'TOKENIZERS_PARALLELISM': 'false', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
        'PYTHONPATH': queue['frozen_source']}
    bge = Path('/root/.cache/huggingface/hub/models--BAAI--bge-base-en-v1.5')
    env['BGE_MODEL_PATH'] = str(bge / 'snapshots' / (bge / 'refs/main').read_text().strip())
    try:
        for index, job in enumerate(queue['jobs']):
            jid = content_id(job)
            done = receipts / f'{jid}.json'
            parent_done = Path(scope['parent_controller_directory']) / 'job-receipts' / f'{jid}.json'
            if done.exists():
                verify_completion(root, job, queue, scope, reg, acceptance, done)
                completed += 1
                continue
            if parent_done.exists():
                atomic_json(done, carry_forward(root, job, queue, scope, reg, acceptance))
                verify_completion(root, job, queue, scope, reg, acceptance, done)
                completed += 1
                continue
            require(not Path(job['output']).exists(), 'unreceipted existing prefix; inspect, never adopt as a fresh run')
            require(shutil.disk_usage(root).free > 25 * 1024**3, 'disk reserve low')
            atomic_json(out / 'current-job.json', {**job, 'job_id': jid, 'queue_index': index,
                'scope_id': scope['scope_id'], 'at_hkt': now()})
            atomic_json(out / 'status.json', {'status': 'RUNNING', 'method': job['method'],
                'config_id': job['config_id'], 'seed': job['seed'], 'scope_id': scope['scope_id'],
                'completed_trajectories': completed, 'planned_trajectories': total, 'at_hkt': now()})
            stages = read(root / 'campaign-stages.json')
            stages.update({'stage': 'M3_FORMAL_CALIBRATION', 'calibration_queue_status': 'RUNNING',
                'formal_calibration_completed_raw_trajectories': completed, 'updated_at_hkt': now()})
            atomic_json(root / 'campaign-stages.json', stages)
            command = [job['interpreter'], str(Path(queue['frozen_source']) / 'scripts/run_attrsc_lmarena_paper.py'),
                '--bundle', read(Path(queue['frozen_source']).parent / 'source-manifest.json')['data_directory'],
                'run', '--registration', queue['registration_candidate'], '--method', job['method'],
                '--config-id', job['config_id'], '--split', 'calibration', '--seed', str(job['seed']),
                '--purpose', 'formal', '--acceptance', str(root / 'm2-acceptance.json'), '--output', job['output']]
            observed = measured_child(command, env, out / 'diagnostics', jid)
            require(observed['exit_code'] == 0, 'active formal worker failed; retain log and all charges')
            result = completed_job(job, reg, acceptance)
            archive = root / 'archives/calibration' / job['method'] / job['config_id'] / f'seed-{job["seed"]}.tar.zst'
            archive.parent.mkdir(parents=True, exist_ok=True)
            rotated = rotate(Path(job['output']), archive)
            receipt = {'status': 'COMPLETE_RAW_TRAJECTORY', 'job_id': jid, 'queue_id': queue['queue_id'],
                'scope_id': scope['scope_id'], 'acceptance_id': acceptance['acceptance_id'],
                'execution_origin': 'NEW_FORMAL_TRAJECTORY_UNDER_SCOPE_AMENDMENT',
                'empty_output_verified': True, 'measurement_receipt': record(out / 'diagnostics' / f'{jid}-receipt.json'),
                'result': result, 'checkpoint_archive': rotated, 'at_hkt': now()}
            receipt['receipt_id'] = content_id(receipt)
            atomic_json(done, receipt)
            verify_completion(root, job, queue, scope, reg, acceptance, done)
            completed += 1
        atomic_json(out / 'status.json', {'status': 'RAW_CALIBRATION_COMPLETE',
            'completed_trajectories': completed, 'planned_trajectories': total,
            'scope_id': scope['scope_id'], 'audit_and_selection_complete': False, 'at_hkt': now()})
        stages = read(root / 'campaign-stages.json')
        stages.update({'stage': 'M3_CALIBRATION_AUDIT_AND_SELECTION_PENDING',
            'calibration_queue_status': 'RAW_CALIBRATION_COMPLETE',
            'formal_calibration_completed_raw_trajectories': completed,
            'pending': ['full active-scope calibration Qwen scoring',
                'registered eight-source Terra/Llama audit quotas and 2000 joint replicates',
                'freeze 21 method-target points or explicit infeasibility after complete audited calibration'],
            'updated_at_hkt': now()})
        atomic_json(root / 'campaign-stages.json', stages)
    except BaseException as exc:
        atomic_json(out / 'status.json', {'status': 'INCOMPLETE', 'error': str(exc),
            'completed_trajectories': completed, 'planned_trajectories': total, 'at_hkt': now()})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--queue', type=Path, required=True)
    run(parser.parse_args())
