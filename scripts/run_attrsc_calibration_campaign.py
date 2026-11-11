#!/usr/bin/env python3
"""Run the frozen 288-trajectory calibration queue after verified M2 acceptance."""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.lmarena_paper.contracts import content_id
from benchmarks.lmarena_paper.freeze import record, sha256
from benchmarks.lmarena_paper.runtime import usage_summary
from benchmarks.lmarena_paper.selection import validate_registration
from benchmarks.lmarena_stream.checkpoint import atomic_json
from scripts.pilot_attrsc_lmarena_paper import measured_child
from scripts.rotate_attrsc_checkpoints import rotate
from scripts.run_attrsc_m2_live_probes import embedding_costs


def read(path):
    return json.loads(Path(path).read_text())


def now():
    return datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat()


def require(value, message):
    if not value:
        raise ValueError(message)


def validate_plan(root, queue):
    require(content_id({k: v for k, v in queue.items() if k != 'queue_id'}) == queue['queue_id'], 'queue changed')
    reg = read(queue['registration_candidate'])
    validate_registration(reg)
    require(reg['registration_id'] == queue['registration_id'] and reg['implementation_sha256'] == queue['implementation_sha256']
        and reg['dataset_manifest_sha256'] == queue['dataset_manifest_sha256']
        and reg['protocol_id'] == 'attrsc_lmarena_paper_ai_audit_v2', 'queue registration/source mismatch')
    source = Path(queue['frozen_source'])
    source_manifest_path = source.parent / 'source-manifest.json'
    require(sha256(source_manifest_path) == queue['frozen_source_manifest_sha256'], 'frozen source manifest changed')
    for name, expected in read(source_manifest_path)['files'].items():
        require(sha256(source / name) == expected, 'frozen source changed: ' + name)
    expected = {(method, cid, seed) for method, grid in reg['configurations'].items()
                for cid in grid for seed in (142, 143, 144)}
    actual = {(j['method'], j['config_id'], j['seed']) for j in queue['jobs']}
    require(len(queue['jobs']) == len(expected) == 288 and actual == expected
            and {len(v) for v in reg['configurations'].values()} == {12}, 'incomplete/duplicate registered grid')
    for job in queue['jobs']:
        method, cid, seed = job['method'], job['config_id'], job['seed']
        expected_path = root / 'calibration' / method / cid / f'seed-{seed}'
        require(Path(job['output']).resolve() == expected_path and job['purpose'] == 'formal' and job['split'] == 'calibration'
            and job['parameters'] == reg['configurations'][method][cid]
            and job['order_sha256'] == reg['orders'][f'calibration:{seed}'], 'job differs from registered calibration queue')
    return reg


def validate_acceptance(root, reg):
    acceptance = read(root / 'm2-acceptance.json')
    require(acceptance.get('status') == 'ACCEPTED' and acceptance.get('acceptance_issued') is True
        and content_id({k: v for k, v in acceptance.items() if k != 'acceptance_id'}) == acceptance.get('acceptance_id')
        and acceptance.get('registration_id') == reg['registration_id']
        and acceptance.get('implementation_sha256') == reg['implementation_sha256'], 'M2 acceptance identity mismatch')
    required_global = {'source_and_registration', 'semantic_regressions_and_native_gpu', 'terra_raw_evidence_usage_and_resume',
        'eight_live_runs_and_gencache_construction', 'actual_cortex_krites_verification',
        'complete_fullflow_unicode_exports_resources', 'storage_and_lossless_recovery'}
    require(set(acceptance.get('checks', {})) == required_global
        and all(v['status'] == 'VERIFIED' for v in acceptance['checks'].values()), 'M2 global evidence incomplete')
    require(len(acceptance.get('common_evidence', [])) >= 10, 'M2 lacks immutable common/fullflow evidence')
    require(set(acceptance.get('methods', {})) == set(reg['configurations']), 'missing accepted method')
    for method, value in acceptance['methods'].items():
        checks = {'semantics', 'billing', 'recovery'} | ({'cuda', 'training', 'reindex'} if method == 'mvr_cache_online' else set())
        require(value['status'] == 'ACCEPTED' and all(value.get('checks', {}).get(k) is True for k in checks)
                and value.get('runtime_environment_id') and value.get('evidence'), 'method not accepted: ' + method)
    for evidence in acceptance.get('common_evidence', []) + [e for v in acceptance['methods'].values() for e in v['evidence']]:
        require(sha256(Path(evidence['path'])) == evidence['sha256'], 'M2 evidence changed: ' + evidence['path'])
    fullflow = acceptance['checks']['complete_fullflow_unicode_exports_resources']['detail']
    require(fullflow.get('events') == 8542 and set(fullflow.get('artifacts', {})) == {'trace.jsonl', 'answers.parquet', 'resources.jsonl'},
            'fullflow not accepted')
    return acceptance


def completed_job(job, reg, acceptance):
    path = Path(job['output'])
    manifest, result = read(path / 'run_manifest.json'), read(path / 'result.json')
    require(content_id({k: v for k, v in manifest.items() if k != 'binding'}) == manifest['binding'] == result['binding'], 'formal binding changed')
    require(manifest['purpose'] == 'formal' and manifest['split'] == 'calibration' and manifest['method'] == job['method']
        and manifest['seed'] == job['seed'] and manifest['parameters'] == job['parameters']
        and manifest['registration_id'] == reg['registration_id'] and manifest['implementation_sha256'] == reg['implementation_sha256']
        and manifest['dataset_manifest_sha256'] == reg['dataset_manifest_sha256']
        and manifest['protocol_id'] == reg['protocol_id'] and manifest['evaluation_reference'] == 'ai_terra'
        and manifest['order_sha256'] == job['order_sha256']
        and content_id(manifest['runtime_environment']) == acceptance['methods'][job['method']]['runtime_environment_id'], 'formal source/environment mismatch')
    require(result['status'] == 'COMPLETE' and result['cursor'] == result['expected_requests'] == 8542
            and result['accounting_complete'], 'formal trajectory incomplete; preserve all partial work')
    require(set(result['artifacts']) == {'trace.jsonl', 'answers.parquet', 'resources.jsonl'}, 'formal exports missing')
    for name, expected in result['artifacts'].items():
        require(sha256(path / name) == expected, 'formal artifact changed')
    usage = usage_summary(path / 'usage.jsonl')[0] if (path / 'usage.jsonl').exists() else {
        'calls': 0, 'input_tokens': 0, 'output_tokens': 0, 'unknown_calls': 0}
    require(usage == result['physical_llm_usage'] and not usage['unknown_calls'], 'formal LLM billing incomplete')
    embedded = embedding_costs(path / 'embedding-usage.jsonl')
    require(not embedded['unknown_input_token_calls'] and not embedded['failed_calls'], 'formal embedding billing incomplete')
    return {'events': result['cursor'], 'binding': manifest['binding'], 'llm_usage': usage, 'embedding_usage': embedded,
        'manifest': record(path / 'run_manifest.json'), 'result': record(path / 'result.json')}


def run(args):
    root, out = args.root.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = (root / 'calibration-supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    queue = read(root / 'm3/calibration-queue.json')
    reg = validate_plan(root, queue)
    harness = {str(p.relative_to(ROOT)): sha256(p) for p in [Path(__file__), ROOT / 'scripts/rotate_attrsc_checkpoints.py',
        ROOT / 'scripts/archive_attrsc_paper_run.py', ROOT / 'scripts/pilot_attrsc_lmarena_paper.py']}
    capture = out / 'harness.json'
    if capture.exists(): require(read(capture) == harness, 'controller harness changed; inspect before resuming')
    else:
        for name in harness:
            target = out / 'harness' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
        atomic_json(capture, harness)
    atomic_json(out / 'supervisor.json', {'pid': os.getpid(), 'started_at_hkt': now(), 'queue_id': queue['queue_id']})
    status_path = out / 'status.json'
    complete_count = 0
    try:
        start = time.monotonic()
        while not (root / 'm2-acceptance.json').exists():
            require(args.wait_m2 and time.monotonic() - start < 24 * 3600, 'M2 acceptance unavailable; formal runs not launched')
            atomic_json(status_path, {'status': 'WAITING_M2_ACCEPTANCE', 'completed_trajectories': 0, 'planned_trajectories': 288, 'at_hkt': now()})
            time.sleep(10)
        acceptance = validate_acceptance(root, reg)
        launch_path = root / 'm3/calibration-launch.json'
        identity = {'queue_id': queue['queue_id'], 'registration_id': reg['registration_id'],
            'acceptance_id': acceptance['acceptance_id'], 'source_manifest_sha256': queue['frozen_source_manifest_sha256'],
            'execution': 'serial trajectories; no concurrent online GPU trajectory',
            'checkpoint_storage': 'complete archive with full restore verification, then archive-backed checkpoint rotation; readable traces/usage/exports retained'}
        if launch_path.exists():
            require(read(launch_path) == identity, 'formal launch changed; cannot reuse campaign prefixes')
        else:
            require(not any(Path(j['output']).exists() for j in queue['jobs']), 'pre-existing output prefix without authorized formal launch')
            atomic_json(launch_path, identity)
        env = {**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
            'TOKENIZERS_PARALLELISM': 'false', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
            'PYTHONPATH': queue['frozen_source']}
        bge = Path('/root/.cache/huggingface/hub/models--BAAI--bge-base-en-v1.5')
        env['BGE_MODEL_PATH'] = str(bge / 'snapshots' / (bge / 'refs/main').read_text().strip())
        receipts = out / 'job-receipts'
        receipts.mkdir(exist_ok=True)
        for index, job in enumerate(queue['jobs']):
            jid = content_id(job)
            done_path = receipts / f'{jid}.json'
            if done_path.exists():
                saved = read(done_path)
                require(saved['job_id'] == jid and saved['queue_id'] == queue['queue_id']
                    and content_id({k: v for k, v in saved.items() if k != 'receipt_id'}) == saved.get('receipt_id'), 'completed job receipt changed')
                completed_job(job, reg, acceptance)
                archive = root / 'archives/calibration' / job['method'] / job['config_id'] / f'seed-{job["seed"]}.tar.zst'
                require(sha256(archive) == saved['checkpoint_archive']['archive_sha256'], 'completed checkpoint archive changed')
                complete_count += 1
                continue
            require(shutil.disk_usage(root).free > 25 * 1024**3, 'workspace and disk reserve low; stop before new trajectory')
            atomic_json(out / 'current-job.json', {**job, 'job_id': jid, 'queue_index': index, 'at_hkt': now()})
            atomic_json(status_path, {'status': 'RUNNING', 'method': job['method'], 'config_id': job['config_id'],
                'seed': job['seed'], 'completed_trajectories': complete_count, 'planned_trajectories': 288, 'at_hkt': now()})
            stages = read(root / 'campaign-stages.json')
            stages.update({'stage': 'M3_FORMAL_CALIBRATION', 'formal_calibration_started': True, 'm2_acceptance_issued': True,
                'calibration_queue_status': 'RUNNING', 'updated_at_hkt': now()})
            atomic_json(root / 'campaign-stages.json', stages)
            command = [job['interpreter'], str(Path(queue['frozen_source']) / 'scripts/run_attrsc_lmarena_paper.py'),
                '--bundle', read(Path(queue['frozen_source']).parent / 'source-manifest.json')['data_directory'],
                'run', '--registration', queue['registration_candidate'], '--method', job['method'], '--config-id', job['config_id'],
                '--split', 'calibration', '--seed', str(job['seed']), '--purpose', 'formal', '--acceptance', str(root / 'm2-acceptance.json'),
                '--output', job['output']]
            observed = measured_child(command, env, out / 'diagnostics', jid)
            require(observed['exit_code'] == 0, 'formal worker failed; inspect preserved log/receipt/usage before recovery')
            result = completed_job(job, reg, acceptance)
            archive = root / 'archives/calibration' / job['method'] / job['config_id'] / f'seed-{job["seed"]}.tar.zst'
            archive.parent.mkdir(parents=True, exist_ok=True)
            rotated = rotate(Path(job['output']), archive)
            saved = {'status': 'COMPLETE_RAW_TRAJECTORY', 'job_id': jid, 'queue_id': queue['queue_id'],
                'acceptance_id': acceptance['acceptance_id'], 'result': result, 'checkpoint_archive': rotated, 'at_hkt': now()}
            saved['receipt_id'] = content_id(saved)
            atomic_json(done_path, saved)
            complete_count += 1
        atomic_json(status_path, {'status': 'RAW_CALIBRATION_COMPLETE', 'completed_trajectories': complete_count,
            'planned_trajectories': 288, 'audit_and_selection_complete': False, 'at_hkt': now()})
        stages = read(root / 'campaign-stages.json')
        stages.update({'stage': 'M3_CALIBRATION_AUDIT_AND_SELECTION_PENDING', 'calibration_queue_status': 'RAW_CALIBRATION_COMPLETE',
            'pending': ['full calibration Qwen scoring', 'registered probability Terra/Llama audit quotas and 2000 joint replicates',
                        'complete audited calibration grid and freeze 24 points or explicit infeasibility'], 'updated_at_hkt': now()})
        atomic_json(root / 'campaign-stages.json', stages)
    except BaseException as exc:
        atomic_json(status_path, {'status': 'INCOMPLETE', 'error': str(exc), 'completed_trajectories': complete_count,
                                 'planned_trajectories': 288, 'at_hkt': now()})
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--wait-m2', action='store_true')
    args = p.parse_args()
    run(args)


if __name__ == '__main__':
    main()
