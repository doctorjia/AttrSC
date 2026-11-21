#!/usr/bin/env python3
"""Frozen-code M2 evidence: base regressions, native MVR, then a complete calibration pilot."""
from __future__ import annotations
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.lmarena_paper.contracts import content_id
from benchmarks.lmarena_paper.freeze import sha256
from benchmarks.lmarena_stream.checkpoint import atomic_json
from scripts.pilot_attrsc_lmarena_paper import measured_child


def read(path):
    return json.loads(Path(path).read_text())


def now():
    return datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat()


def runtime_config(audit, config_path=None):
    """Preserve an explicitly supplied registration candidate without rewriting identities."""
    if config_path is not None:
        from benchmarks.lmarena_paper.selection import configurations
        config = read(config_path)
        configurations(config)
        evaluation = config.get('evaluation', {})
        receipt = audit / 'audit/receipt.json'
        if config['protocol_id'] != 'attrsc_lmarena_paper_ai_audit_v2' or \
                evaluation.get('pilot_receipt_sha256') != sha256(receipt) or \
                sha256(Path(evaluation['pilot_receipt_path'])) != sha256(receipt):
            raise ValueError('explicit AI config must retain the verified Terra pilot identity')
        return config
    config = read(ROOT / 'configs/attrsc_lmarena_paper_runtime_v1.json')
    config['protocol_id'] = 'attrsc_lmarena_paper_ai_audit_v2'
    config['evaluation'] = {'evaluation_reference': 'ai_terra', 'audit_reference_kind': 'ai_terra',
        'model': 'gpt-6.1-terra', 'reasoning_effort': 'high',
        'pilot_receipt_path': str(audit / 'audit/receipt.json'),
        'pilot_receipt_sha256': sha256(audit / 'audit/receipt.json')}
    return config


def prepare(destination, audit, config_path=None):
    config = runtime_config(audit, config_path)
    source = destination / 'frozen_src'
    if source.exists():
        raise FileExistsError('frozen source already exists; resume with run')
    source.mkdir()
    records = {}
    for name in ('attrsc', 'baseline', 'benchmarks', 'tests', 'configs', 'scripts'):
        for path in (ROOT / name).rglob('*'):
            if not path.is_file() or '__pycache__' in path.parts or 'MVR-Cache' in path.parts \
                    or path.suffix not in {'.py', '.json', '.toml', '.yaml', '.yml'}:
                continue
            rel = path.relative_to(ROOT)
            target = source / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            records[str(rel)] = sha256(path)
    # Native bootstrap verifies the real upstream Git revision; preserve its small
    # source repository, including .git. No learned weights or dataset copies.
    shutil.copytree(ROOT / 'baseline/MVR-Cache', source / 'baseline/MVR-Cache',
                    ignore=shutil.ignore_patterns('__pycache__'))
    for rel in ('pyproject.toml', 'scripts/run_attrsc_lmarena_paper.py'):
        target = source / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, target)
        records[rel] = sha256(ROOT / rel)
    atomic_json(destination / 'runtime-config.json', config)
    atomic_json(destination / 'source-manifest.json', {'files': records, 'source_id': content_id(records),
        'created_at_hkt': now(), 'purpose': 'M2 engineering only; not formal selection',
        'data_directory': str(ROOT / 'results/attrsc_lmarena_paper_v1/data')})


def run(args):
    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    lock = (destination / 'supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not (destination / 'frozen_src').exists():
        prepare(destination, args.audit.resolve(), args.config.resolve() if args.config else None)
    elif args.config is not None and read(destination / 'runtime-config.json') != runtime_config(args.audit.resolve(), args.config):
        raise ValueError('explicit M2 config changed since preparation')
    source = destination / 'frozen_src'
    manifest = read(destination / 'source-manifest.json')
    for path, expected in manifest['files'].items():
        if sha256(source / path) != expected:
            raise ValueError('frozen engineering source changed: ' + path)
    atomic_json(destination / 'supervisor.json', {'pid': os.getpid(), 'started_at_hkt': now()})
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
           'TOKENIZERS_PARALLELISM': 'false', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
           'PYTHONPATH': str(source)}
    bge = Path('/root/.cache/huggingface/hub/models--BAAI--bge-base-en-v1.5')
    env['BGE_MODEL_PATH'] = str(bge / 'snapshots' / (bge / 'refs/main').read_text().strip())
    bundle = Path(manifest['data_directory'])
    registration = destination / 'registration.json'
    def stage(name, command, custom_env=env):
        atomic_json(destination / 'status.json', {'status': 'RUNNING', 'stage': name, 'at_hkt': now()})
        result = measured_child(command, custom_env, destination / 'diagnostics', name)
        if result['exit_code']:
            raise RuntimeError(name + ' failed; inspect diagnostic log/receipt before resuming')
    try:
        tests = [str(p) for p in sorted((source / 'tests').glob('test_lmarena_paper_*.py'))]
        tests += [str(source / 'tests' / name) for name in (
            'test_attrsc_calibration_budget.py', 'test_lmarena_mvr_step_budget.py',
            'test_lmarena_step_budget.py', 'test_lmarena_stream_mvr.py', 'test_lmarena_day1_correctness.py',
            'test_attrsc_budgeted_calibration_campaign.py', 'test_attrsc_calibration_resources.py',
            'test_attrsc_budgeted_launcher.py')]
        # The outer sampler uses the project cwd. Force pytest and every import
        # to the frozen root, so later development cannot change this long run.
        pytest_entry = 'import os,runpy,sys; os.chdir(sys.argv.pop(1)); sys.path.insert(0,os.getcwd()); runpy.run_module("pytest",run_name="__main__")'
        stage('base-regression', [sys.executable, '-c', pytest_entry, str(source), '-q', *tests,
            str(source / 'tests/test_no_legacy_imports.py'), '--disable-warnings',
            '--junitxml=' + str(destination / 'base-regression.xml')])
        native_env = {**env, 'MVR_NATIVE_TESTS': '1'}
        stage('native-mvr', ['/root/miniforge3/envs/mvr-cache/bin/python', '-c', pytest_entry, str(source), '-q',
            str(source / 'tests/test_lmarena_paper_mvr_native.py'), '--disable-warnings',
            '--junitxml=' + str(destination / 'native-mvr.xml')], native_env)
        if not registration.exists():
            stage('registration', [sys.executable, str(source / 'scripts/run_attrsc_lmarena_paper.py'),
                '--bundle', str(bundle), 'register', '--config', str(destination / 'runtime-config.json'),
                '--output', str(registration)])
        reg = read(registration)
        parameters = reg['config']['methods']['gptcache']['parameters']
        cid = next(k for k, p in reg['configurations']['gptcache'].items() if p == parameters)
        for count in (100, 8542):
            stage(f'fullflow-gptcache-{count}', [sys.executable, str(source / 'scripts/run_attrsc_lmarena_paper.py'),
                '--bundle', str(bundle), 'run', '--registration', str(registration), '--method', 'gptcache',
                '--config-id', cid, '--split', 'calibration', '--seed', '142', '--purpose', 'pilot',
                '--stop-after', str(count), '--output', str(destination / 'fullflow-gptcache')])
        result = read(destination / 'fullflow-gptcache/result.json')
        if result['status'] != 'COMPLETE' or result['cursor'] != 8542 or not result['accounting_complete']:
            raise ValueError('full-flow evidence is incomplete')
        atomic_json(destination / 'status.json', {'status': 'ENGINEERING_COMPLETE', 'at_hkt': now(),
            'formal_calibration_started': False, 'formal_test_started': False,
            'fullflow_result_sha256': sha256(destination / 'fullflow-gptcache/result.json'),
            'next': 'review fullflow storage/resources and issue matching per-method M2 acceptance before formal calibration'})
    except BaseException as error:
        atomic_json(destination / 'status.json', {'status': 'INCOMPLETE', 'error': str(error), 'at_hkt': now()})
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--audit', type=Path, required=True)
    p.add_argument('--config', type=Path, help='exact AI runtime config, including calibration budget and existing model/pilot identities')
    args = p.parse_args()
    run(args)


if __name__ == '__main__':
    main()
