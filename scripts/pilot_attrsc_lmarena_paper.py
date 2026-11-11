#!/usr/bin/env python3
"""Serial, calibration-only engineering pilot; never starts formal experiments.

Keeps the registered runner unchanged. Stage receipts and sampled OS/service/GPU
observations are separate from policy traces and their physical billing journals.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.lmarena_paper.contracts import content_id
from benchmarks.lmarena_paper.freeze import sha256
from benchmarks.lmarena_stream.checkpoint import atomic_json

METHODS = ('gptcache', 'filtered_gptcache', 'attrsc', 'gencache', 'cortex', 'krites',
           'vcache', 'mvr_cache_online')


def read(path):
    return json.loads(Path(path).read_text())


def lines(path):
    if not path.exists():
        return []
    # Monitoring may race an append. Only complete records count.
    # str.splitlines also splits literal Unicode separators inside JSON strings.
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.endswith('\n')]


def now():
    return datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat()


def disk_bytes(path):
    return sum(p.stat().st_size for p in path.rglob('*') if p.is_file())


def sample(pid, directory):
    import psutil
    processes = list(psutil.process_iter(['pid', 'ppid', 'name', 'cmdline', 'memory_info']))
    family = {pid}
    for _ in range(5):
        family |= {p.pid for p in processes if p.info['ppid'] in family}
    def rss(p):
        return p.info['memory_info'].rss if p.info['memory_info'] else 0
    services = [p for p in processes if 'ollama' in (p.info['name'] or '')]
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu',
                                 '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5)
        used, util = map(int, result.stdout.strip().split(',')) if result.returncode == 0 else (None, None)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        used, util = None, None
    return {'at_hkt': now(), 'runner_rss_bytes': sum(rss(p) for p in processes if p.pid in family),
            'service_rss_bytes': sum(rss(p) for p in services),
            'service_pids': [p.pid for p in services], 'gpu_used_mib': used, 'gpu_util_percent': util,
            'available_ram_bytes': psutil.virtual_memory().available,
            'free_disk_bytes': shutil.disk_usage(directory).free,
            'gpu_scope': 'whole device; sampled, not an exact peak; services share this GPU'}


def measured_child(command, env, output, stage):
    output.mkdir(parents=True, exist_ok=True)
    receipt_path = output / f'{stage}-receipt.json'
    if receipt_path.exists():
        receipt = read(receipt_path)
        if receipt['command'] != command or receipt['exit_code'] != 0:
            raise ValueError(f'prior stage requires inspection: {receipt_path}')
        return receipt
    start, before = time.perf_counter(), disk_bytes(output)
    peaks = Counter()
    with (output / f'{stage}.log').open('a') as log, (output / f'{stage}-resources.jsonl').open('a') as resources:
        child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        atomic_json(output / 'active-worker.json', {'pid': child.pid, 'stage': stage, 'command': command,
                                                   'started_at_hkt': now()})
        while True:
            observation = sample(child.pid, output)
            resources.write(json.dumps(observation) + '\n')
            resources.flush()
            for key in ('runner_rss_bytes', 'service_rss_bytes', 'gpu_used_mib'):
                if observation[key] is not None:
                    peaks[key] = max(peaks[key], observation[key])
            code = child.poll()
            if code is not None:
                break
            time.sleep(2)
    receipt = {'command': command, 'exit_code': code, 'wall_seconds': time.perf_counter() - start,
               'disk_before_bytes': before, 'disk_after_bytes': disk_bytes(output),
               'sampled_peaks': dict(peaks), 'finished_at_hkt': now()}
    atomic_json(receipt_path, receipt)
    return receipt


def manifest(output, registration):
    defaults = registration['config']['methods']
    candidates = registration['configurations']
    selected = {m: next(k for k, p in candidates[m].items() if p == defaults[m]['parameters']) for m in METHODS}
    return {'schema_version': 1, 'purpose': 'engineering_only_not_for_selection',
            'split': 'calibration', 'seed': 142, 'stops': [100, 600, 1000],
            'methods': list(METHODS), 'config_ids': selected,
            'registration_id': registration['registration_id'],
            'implementation_sha256': registration['implementation_sha256'],
            'generation_url': 'http://127.0.0.1:6388', 'embedding_url': 'http://127.0.0.1:6389',
            'concurrent_trajectories': 1, 'sample_interval_seconds': 2,
            'human_status': 'PENDING_TWO_BLIND_REVIEWERS_AND_ADJUDICATION',
            'formal_calibration_started': False, 'formal_test_started': False}


def run_pilot(args):
    from benchmarks.lmarena_paper.runtime import implementation_identity
    from benchmarks.lmarena_paper.selection import validate_registration
    import httpx
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        registration = read(args.registration)
        validate_registration(registration)
        if implementation_identity() != registration['implementation_sha256']:
            raise ValueError('runner changed since registration')
        plan = manifest(output, registration)
        if (output / 'pilot-plan.json').exists() and read(output / 'pilot-plan.json') != plan:
            raise ValueError('pilot plan changed; use a new output directory')
        atomic_json(output / 'pilot-plan.json', plan)
        env = {**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
               'TOKENIZERS_PARALLELISM': 'false', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}
        bge_root = Path('/root/.cache/huggingface/hub/models--BAAI--bge-base-en-v1.5')
        env['BGE_MODEL_PATH'] = str(bge_root / 'snapshots' / (bge_root / 'refs/main').read_text().strip())
        services = {}
        with httpx.Client(timeout=15, trust_env=False) as client:
            for port, name, spec in [(6388, 'generation', registration['config']['online_model']),
                                      (6389, 'embedding', {'model': 'qwen3-embedding:8b',
                                       'digest': '64b933495768fbd3b87c20583d379728a07471e0c66733a9df87cd1901b3c44b'})]:
                url = f'http://127.0.0.1:{port}'
                tags = client.get(url + '/api/tags').json()
                match = [m for m in tags['models'] if m['name'] == spec['model'] and m['digest'] == spec['digest']]
                if len(match) != 1:
                    raise ValueError(f'wrong live {name} model')
                services[name] = {'url': url, 'version': client.get(url + '/api/version').json(),
                                  'model': match[0], 'loaded': client.get(url + '/api/ps').json()}
        atomic_json(output / 'service-preflight.json', services)
        failures = []
        for stop in plan['stops']:
            for method in METHODS:
                if method in failures:
                    continue
                directory = output / 'runs' / method
                python = '/root/miniforge3/envs/mvr-cache/bin/python' if method == 'mvr_cache_online' else sys.executable
                command = [python, str(ROOT / 'scripts/run_attrsc_lmarena_paper.py'), '--bundle', str(args.bundle.resolve()),
                           'run', '--registration', str(args.registration.resolve()), '--method', method,
                           '--config-id', plan['config_ids'][method], '--split', 'calibration', '--seed', '142',
                           '--purpose', 'pilot', '--stop-after', str(stop), '--output', str(directory),
                           '--generation-url', plan['generation_url'], '--embedding-url', plan['embedding_url']]
                atomic_json(output / 'status.json', {'status': 'RUNNING', 'method': method, 'stop': stop,
                                                     'failed_methods': failures, 'at_hkt': now()})
                print(json.dumps({'method': method, 'stop': stop, 'at_hkt': now()}), flush=True)
                receipt = measured_child(command, env, directory, f'stop-{stop}')
                result = read(directory / 'result.json') if (directory / 'result.json').exists() else {}
                if receipt['exit_code'] != 0 or result.get('cursor', 0) < stop or not result.get('accounting_complete'):
                    failures.append(method)
                    print(json.dumps({'FAILED': method, 'result': result}), flush=True)
                report(args)
        atomic_json(output / 'status.json', {'status': 'ENGINEERING_FINISHED' if not failures else 'PARTIAL',
                                             'failed_methods': failures, 'at_hkt': now()})
        report(args)


def summarize_run(directory):
    events = lines(directory / 'trace.jsonl')
    result = read(directory / 'result.json') if (directory / 'result.json').exists() else {}
    if not events:
        return {'events': 0, 'status': result.get('status', 'NOT_RUN'), 'error': result.get('error'),
                'stage_receipts': [read(p) for p in sorted(directory.glob('stop-*-receipt.json'))]}
    embedding = lines(directory / 'embedding-usage.jsonl')
    segments = []
    for lo, hi in ((0, 100), (100, 600), (600, 1000)):
        part = events[lo:hi]
        if part:
            segments.append({'positions': [lo, lo + len(part)], 'hits': sum(e['kind'] == 'hit' for e in part),
                             **{k: sum(e.get(k, 0) for e in part) / len(part) for k in
                                ('lookup_seconds', 'update_seconds', 'online_seconds', 'audit_hash_seconds')}})
    costs = Counter()
    for e in events:
        for c in e['costs']:
            for key in ('calls', 'seconds', 'gpu_seconds', 'optimizer_steps'):
                costs[c['category'] + '_' + key] += c.get(key, 0)
    receipts = [read(p) for p in sorted(directory.glob('stop-*-receipt.json'))]
    return {'events': len(events), 'hits': sum(e['kind'] == 'hit' for e in events),
            'status': result.get('status'), 'accounting_complete': bool(result.get('accounting_complete')) and
                all(e.get('input_tokens') is not None for e in embedding),
            'error': result.get('error'), 'segments': segments, 'physical_llm_usage': result.get('physical_llm_usage'),
            'physical_embedding_usage': {'calls': len(embedding), 'failed_calls': sum(not e['success'] for e in embedding),
                'observed_input_tokens': sum(e.get('input_tokens') or 0 for e in embedding),
                'unknown_input_token_calls': sum(e.get('input_tokens') is None for e in embedding),
                'seconds': sum(e['seconds'] for e in embedding)},
            'cost_categories': dict(costs), 'stage_receipts': receipts,
            'directory_bytes': disk_bytes(directory), 'diagnostics': result.get('diagnostics')}


def report(args):
    output = args.output.resolve()
    methods = {m: summarize_run(output / 'runs' / m) for m in METHODS}
    report = {'at_hkt': now(), 'scope': 'engineering calibration pilot; no accuracy/ranking claims',
              'methods': methods, 'formal_calibration_started': False, 'formal_test_started': False,
              'human_audit': 'PENDING; residual variance and annotation speed cannot be measured by models'}
    atomic_json(output / 'pilot-summary.json', report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['run', 'report'])
    p.add_argument('--bundle', type=Path, default=ROOT / 'results/attrsc_lmarena_paper_v1/data')
    p.add_argument('--registration', type=Path, default=ROOT / 'results/attrsc_lmarena_paper_v1/runtime_p0/registration.json')
    p.add_argument('--output', type=Path, default=ROOT / 'results/attrsc_lmarena_paper_v1/p1_pilot_20261105_v2')
    args = p.parse_args()
    if args.action == 'run':
        run_pilot(args)
    else:
        report(args)


if __name__ == '__main__':
    main()
