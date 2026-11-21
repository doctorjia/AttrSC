#!/usr/bin/env python3
"""Eight frozen-runtime live probes, clean 50/100 boundaries and construction receipts."""
from __future__ import annotations
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.lmarena_paper.contracts import content_id
from benchmarks.lmarena_paper.freeze import sha256
from benchmarks.lmarena_stream.checkpoint import atomic_json
from scripts.pilot_attrsc_lmarena_paper import measured_child

METHODS = ('mvr_cache_online', 'gptcache', 'filtered_gptcache', 'attrsc', 'cortex', 'krites', 'vcache', 'gencache')


def read(path):
    return json.loads(Path(path).read_text())


def now():
    return datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat()


def embedding_costs(path):
    from collections import Counter
    totals = Counter(calls=0, input_tokens=0, unknown_input_token_calls=0, failed_calls=0)
    if path.exists():
        for line in path.open():
            row = json.loads(line)
            tokens = row.get('input_tokens')
            known = type(tokens) is int and tokens >= 0
            totals.update(calls=1, input_tokens=tokens if known else 0,
                          unknown_input_token_calls=int(not known), failed_calls=int(not row['success']))
    return dict(totals)


def run(args):
    out, engineering = args.output.resolve(), args.engineering.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / 'supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    source, registration = engineering / 'frozen_src', engineering / 'registration.json'
    reg = read(registration)
    for path, expected in read(engineering / 'source-manifest.json')['files'].items():
        if sha256(source / path) != expected:
            raise ValueError('frozen source changed: ' + path)
    # Capture this orchestrator and branch harness; the policies remain the
    # already-registered frozen package, not the developing checkout.
    for path in (Path(__file__), ROOT / 'scripts/probe_attrsc_gencache_branch.py'):
        target = out / path.name
        if target.exists() and sha256(target) != sha256(path):
            raise ValueError('probe harness changed; use a new evidence directory')
        shutil.copyfile(path, target)
    plan = {'registration_id': reg['registration_id'], 'implementation_sha256': reg['implementation_sha256'],
        'methods': list(METHODS), 'stops': [50, 100], 'seed': 142, 'split': 'calibration',
        'purpose': 'engineering_only_never_for_formal_selection', 'gpu_trajectories_concurrent': 1,
        'concurrent_cpu_fullflow': False, 'calibration_budget': reg['config'].get('calibration_budget'),
        'latency_limitation': 'engineering probe; not an exclusive deployment latency measurement'}
    if (out / 'plan.json').exists() and read(out / 'plan.json') != plan:
        raise ValueError('live-probe plan changed')
    atomic_json(out / 'plan.json', plan)
    atomic_json(out / 'supervisor.json', {'pid': os.getpid(), 'started_at_hkt': now()})
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
        'TOKENIZERS_PARALLELISM': 'false', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'PYTHONPATH': str(source)}
    bge = Path('/root/.cache/huggingface/hub/models--BAAI--bge-base-en-v1.5')
    env['BGE_MODEL_PATH'] = str(bge / 'snapshots' / (bge / 'refs/main').read_text().strip())
    bundle = Path(read(engineering / 'source-manifest.json')['data_directory'])
    results = {}
    try:
        import httpx
        with httpx.Client(timeout=20, trust_env=False) as client:
            tags = client.get('http://127.0.0.1:6389/api/tags').json()['models']
            if not any(m['name'] == 'qwen3-embedding:8b' and m['digest'] ==
                       '64b933495768fbd3b87c20583d379728a07471e0c66733a9df87cd1901b3c44b' for m in tags):
                raise ValueError('live answer-encoder digest differs from frozen protocol')
        for method in METHODS:
            directory = out / 'runs' / method
            parameters = reg['config']['methods'][method]['parameters']
            cid = next(k for k, p in reg['configurations'][method].items() if p == parameters)
            interpreter = '/root/miniforge3/envs/mvr-cache/bin/python' if method == 'mvr_cache_online' else sys.executable
            prefix_path = out / f'{method}-prefix50.json'
            for stop in (50, 100):
                atomic_json(out / 'status.json', {'status': 'RUNNING', 'method': method, 'stop': stop,
                    'completed_methods': len(results), 'at_hkt': now()})
                command = [interpreter, str(source / 'scripts/run_attrsc_lmarena_paper.py'), '--bundle', str(bundle),
                    'run', '--registration', str(registration), '--method', method, '--config-id', cid,
                    '--split', 'calibration', '--seed', '142', '--purpose', 'pilot', '--stop-after', str(stop),
                    '--output', str(directory)]
                receipt = measured_child(command, env, out / 'diagnostics', f'{method}-{stop}')
                if receipt['exit_code']:
                    raise RuntimeError(f'{method} stop={stop} failed; inspect preserved log/usage')
                result = read(directory / 'result.json')
                if result['status'] != 'INTERRUPTED' or result['cursor'] != stop or not result['accounting_complete']:
                    raise ValueError(f'{method} did not reach a clean measured stop={stop}')
                if stop == 50:
                    value = {'trace_bytes': (directory / 'trace.jsonl').stat().st_size,
                        'trace_sha256': sha256(directory / 'trace.jsonl'), 'result': result}
                    if prefix_path.exists() and read(prefix_path) != value:
                        raise ValueError('committed live prefix changed')
                    atomic_json(prefix_path, value)
                else:
                    prefix = read(prefix_path)
                    with (directory / 'trace.jsonl').open('rb') as handle:
                        actual = hashlib.sha256(handle.read(prefix['trace_bytes'])).hexdigest()
                    if actual != prefix['trace_sha256']:
                        raise ValueError('recovery rewrote a committed trace prefix')
            embedding = embedding_costs(directory / 'embedding-usage.jsonl')
            if embedding['unknown_input_token_calls']:
                raise ValueError(f'{method}: unknown physical embedding usage; never declare complete billing')
            results[method] = {'cursor': 100, 'status': 'LIVE_REFERENCE_PROBE_VERIFIED',
                'physical_llm_usage': result['physical_llm_usage'], 'embedding_usage': embedding,
                'prefix_preserved': True, 'binding': result['binding'], 'diagnostics': result['diagnostics'],
                'manifest_sha256': sha256(directory / 'run_manifest.json'), 'result_sha256': sha256(directory / 'result.json'),
                'trace_sha256': sha256(directory / 'trace.jsonl')}
            atomic_json(out / 'methods.json', results)
        atomic_json(out / 'status.json', {'status': 'RUNNING', 'stage': 'gencache-construction',
                                         'completed_methods': len(results), 'at_hkt': now()})
        branch = out / 'gencache-construction'
        command = [sys.executable, str(out / 'probe_attrsc_gencache_branch.py'), '--source-root', str(source),
            '--bundle', str(bundle), '--registration', str(registration), '--output', str(branch)]
        receipt = measured_child(command, env, out / 'diagnostics', 'gencache-construction')
        if receipt['exit_code']:
            raise RuntimeError('GenCache construction branch failed; inspect saved usage and error')
        result = read(branch / 'result.json')
        if not result['accounting_complete'] or not (result['diagnostics'] or {}).get('codegen_calls'):
            raise ValueError('GenCache branch lacks measured actual construction')
        if embedding_costs(branch / 'embedding-usage.jsonl')['unknown_input_token_calls']:
            raise ValueError('GenCache construction contains unknown embedding usage')
        atomic_json(out / 'receipt.json', {'status': 'VERIFIED', **plan, 'methods': results,
            'construction_result_sha256': sha256(branch / 'result.json'),
            'construction_physical_llm_usage': result['physical_llm_usage'],
            'formal_calibration_started': False, 'formal_test_started': False})
        atomic_json(out / 'status.json', {'status': 'LIVE_PROBES_COMPLETE', 'completed_methods': len(results), 'at_hkt': now()})
    except BaseException as error:
        atomic_json(out / 'status.json', {'status': 'INCOMPLETE', 'error': str(error),
                                         'completed_methods': len(results), 'at_hkt': now()})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engineering', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
