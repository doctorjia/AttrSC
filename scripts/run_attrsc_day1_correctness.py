#!/usr/bin/env python3
"""Prepare an immutable day-one correctness bundle; launch only after confirmation.

prepare/verify never import pytest, load a model, or execute a correctness test.
This baseline-only workflow never issues M2 acceptance or starts a campaign.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
BASE_PYTHON = '/root/miniforge3/bin/python'
MVR_PYTHON = '/root/miniforge3/envs/mvr-cache/bin/python'
PACKAGES = ['pytest', 'numpy', 'scipy', 'torch', 'pyarrow', 'pydantic', 'spacy',
            'transformers', 'sentence-transformers', 'hnswlib', 'vcache', 'tensordict', 'rl4co']
METHODS = ['gptcache', 'filtered_gptcache', 'gencache', 'cortex', 'krites', 'vcache', 'mvr_cache_online', 'attrsc']
BASE_TESTS = [f'tests/{name}.py' for name in (
    'test_lmarena_paper_runtime', 'test_lmarena_paper_capacity', 'test_lmarena_paper_evaluation',
    'test_lmarena_paper_jsonl', 'test_lmarena_stream_engine', 'test_lmarena_stream_adapters',
    'test_lmarena_stream_mvr', 'test_lmarena_stream_repair', 'test_gencache_program_cache',
    'test_krites_wrapper', 'test_eviction', 'test_no_legacy_imports')]
STAGES = [
    {'name': '01-offline-regression', 'python': BASE_PYTHON, 'tests': BASE_TESTS, 'timeout_seconds': 1800,
     'required_names': [f'test_all_eight_context_permissions_actual_answers_and_resume[{m}]' for m in METHODS]},
    {'name': '02-capacity-time-boundary', 'python': BASE_PYTHON,
     'tests': ['tests/test_lmarena_day1_correctness.py'], 'timeout_seconds': 3600,
     'required_names': [f'test_all_eight_cross_actual_capacity_1000[{m}]' for m in METHODS]
                      + [f'test_checkpoint_preserves_eviction_timestamps_and_fixed_clock_decision[{m}]'
                         for m in ('attrsc', 'filtered_gptcache')]},
    {'name': '03-native-mvr-cuda', 'python': MVR_PYTHON,
     'tests': ['tests/test_lmarena_paper_mvr_native.py', 'tests/test_lmarena_stream_mvr_native.py'],
     'timeout_seconds': 1800,
     'required_names': ['test_paper_native_training_reindex_context_and_resume[1000]',
                        'test_paper_native_training_reindex_context_and_resume[3]',
                        'test_real_reinforce_bce_update_preserves_frozen_encoder_and_old_model',
                        'test_native_online_checkpoint_restores_actor_optimizer_replay_and_future_index']},
]


def now():
    return datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def environment_metadata(executable):
    code = '''import importlib.metadata as m,json,sys
result={}
for name in json.loads(sys.argv[1]):
 try: result[name]=m.version(name)
 except m.PackageNotFoundError: result[name]=None
print(json.dumps({'python':sys.version,'executable':sys.executable,'packages':result}))'''
    return json.loads(subprocess.check_output([executable, '-c', code, json.dumps(PACKAGES)], text=True))


def inventory(directory):
    return {str(p.relative_to(directory)): digest(p) for p in sorted(directory.rglob('*')) if p.is_file()}


def prepare(bundle):
    if bundle.exists():
        raise FileExistsError('Use a new bundle directory; existing evidence is never overwritten.')
    bundle.mkdir(parents=True)
    frozen = bundle / 'frozen_src'
    frozen.mkdir()
    for directory in ('attrsc', 'baseline', 'benchmarks', 'tests', 'configs', 'scripts'):
        for path in sorted((ROOT / directory).rglob('*')):
            if not path.is_file() or '__pycache__' in path.parts or 'MVR-Cache' in path.parts:
                continue
            if path.suffix not in {'.py', '.json', '.toml', '.yaml', '.yml'}:
                continue
            target = frozen / path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    shutil.copyfile(ROOT / 'pyproject.toml', frozen / 'pyproject.toml')
    shutil.copytree(ROOT / 'baseline/MVR-Cache', frozen / 'baseline/MVR-Cache',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    # Preserve local upstream edits, not just a revision label.
    revision = subprocess.check_output(['git', '-C', str(frozen / 'baseline/MVR-Cache'),
                                        'rev-parse', 'HEAD'], text=True).strip()
    assert revision == read(frozen / 'baseline/mvr_cache/upstream.json')['revision']
    for path in frozen.rglob('*.py'):
        # The upstream checkout includes Git symlink stubs with .py suffixes;
        # hash the complete checkout, but syntax-check only project-owned code.
        if path.is_relative_to(frozen / 'baseline/MVR-Cache'):
            continue
        ast.parse(path.read_text(), filename=str(path))
    bge_root = Path('/root/.cache/huggingface/hub/models--BAAI--bge-base-en-v1.5')
    bge = bge_root / 'snapshots' / (bge_root / 'refs/main').read_text().strip()
    assert (bge / 'model.safetensors').is_file()
    formal = ROOT / 'results/attrsc_lmarena_paper_ai_audit_v2_capacity1000_v1'
    state = read(formal / 'status.json')
    plan = read(formal / state['restart_plan'])
    protected = [formal / 'status.json', formal / state['restart_plan'], formal / state['validation'],
                 Path(plan['registration']['path']), ROOT / 'configs/attrsc_lmarena_paper_runtime_v1.json']
    stages = json.loads(json.dumps(STAGES))
    for stage in stages:
        stage['test_function_count_static'] = sum(
            sum(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith('test_')
                for n in ast.walk(ast.parse((frozen / p).read_text()))) for p in stage['tests'])
    manifest = {
        'schema_version': 1, 'created_at_hkt': now(), 'repository': str(ROOT), 'bundle': str(bundle),
        'scope': 'capacity1000_current_baseline_correctness_only', 'active_methods': METHODS,
        'capacity': 1000, 'stages': stages, 'source_files': inventory(frozen),
        'bge_path': str(bge), 'bge_files': inventory(bge), 'upstream_revision': revision,
        'environments': {p: environment_metadata(p) for p in (BASE_PYTHON, MVR_PYTHON)},
        'protected_files': {str(p): digest(p) for p in protected},
        'formal_plan_id': plan['plan_id'], 'formal_registration_id': plan['registration_id'],
        'approval': {'required': True, 'instruction': '用户要求：在开始之前交由我确认'},
        'execution': {'wall_limit_seconds': 7200, 'cpu_threads_per_process': 1,
                      'concurrent_stages': 1, 'gpu_workers': 1, 'minimum_free_disk_gib': 5,
                      'max_gpu_memory_used_before_native_mib': 1024,
                      'max_gpu_utilization_before_native_percent': 10},
        'paid_api_calls': 0, 'formal_experiment_launch': False, 'issues_m2_acceptance': False,
        'pending_acceptance': ['accelerated-versus-baseline per-event equivalence',
                               'DeepSeek transport, concurrent receipts and model-identity tests',
                               'live eight-method service probes and new registration binding',
                               'long-flow timing, formal audit budget and one-week feasibility'],
    }
    manifest['plan_id'] = identity(manifest)
    write(bundle / 'plan.json', manifest)
    write(bundle / 'status.json', {'status': 'PREPARED_AWAITING_USER_CONFIRMATION', 'at_hkt': now(),
                                  'plan_id': manifest['plan_id'], 'tests_started': False,
                                  'formal_experiment_started': False, 'm2_acceptance_issued': False})
    runner = frozen / 'scripts/run_attrsc_day1_correctness.py'
    launch = '#!/usr/bin/env bash\nset -euo pipefail\nexec ' + shlex.join([
        BASE_PYTHON, str(runner), 'launch', '--bundle', str(bundle)]) + ' "$@"\n'
    (bundle / 'launch.sh').write_text(launch)
    (bundle / 'launch.sh').chmod(0o755)
    (bundle / 'logs').mkdir()
    (bundle / 'artifacts').mkdir()
    verification = verify(bundle)
    write(bundle / 'preparation-verification.json', {**verification, 'at_hkt': now(),
          'tests_executed': 0, 'model_calls': 0, 'checks': ['Python AST syntax', 'frozen file hashes',
          'interpreter/package metadata', 'local BGE file hashes', 'protected formal files unchanged']})
    return {'status': 'PREPARED_AWAITING_USER_CONFIRMATION', 'bundle': str(bundle),
            'plan_id': manifest['plan_id'], 'stages': [{k: s[k] for k in ('name', 'test_function_count_static')}
                                                      for s in stages], 'tests_executed': 0}


def verify(bundle):
    manifest = read(bundle / 'plan.json')
    assert manifest['plan_id'] == identity({k: v for k, v in manifest.items() if k != 'plan_id'}), 'plan changed'
    assert str(bundle) == manifest['bundle'], 'bundle moved'
    frozen = bundle / 'frozen_src'
    for relative, expected in manifest['source_files'].items():
        assert digest(frozen / relative) == expected, 'frozen source changed: ' + relative
    # Detect extra executable/config files as well as changed/missing ones.
    assert inventory(frozen) == manifest['source_files'], 'frozen inventory changed'
    for relative, expected in manifest['bge_files'].items():
        assert digest(Path(manifest['bge_path']) / relative) == expected, 'BGE changed: ' + relative
    for path, expected in manifest['protected_files'].items():
        assert digest(path) == expected, 'formal input changed; prepare a new bundle: ' + path
    for executable, expected in manifest['environments'].items():
        assert environment_metadata(executable) == expected, 'Python environment changed: ' + executable
    for stage in manifest['stages']:
        for name in stage['tests']:
            assert name in manifest['source_files'], 'unfrozen test: ' + name
    assert shutil.disk_usage(bundle).free >= manifest['execution']['minimum_free_disk_gib'] * 1024**3
    return {'status': 'PREPARATION_VERIFIED', 'plan_id': manifest['plan_id'],
            'frozen_files': len(manifest['source_files']), 'bge_files': len(manifest['bge_files'])}


def require_confirmation(bundle, confirmed):
    manifest = read(bundle / 'plan.json')
    if confirmed != manifest['plan_id']:
        raise ValueError('Explicit user confirmation is required. After confirmation pass --confirmed-plan ' + manifest['plan_id'])
    return manifest


def launch(bundle, confirmed):
    manifest = require_confirmation(bundle, confirmed)
    lock = (bundle / 'launch.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if read(bundle / 'status.json')['status'] != 'PREPARED_AWAITING_USER_CONFIRMATION' or (bundle / 'launch-receipt.json').exists():
        raise RuntimeError('This bundle is one-shot. Inspect existing evidence; prepare a new bundle to rerun.')
    verify(bundle)
    if (bundle / 'STOP').exists():
        raise RuntimeError('STOP request already exists')
    runner = bundle / 'frozen_src/scripts/run_attrsc_day1_correctness.py'
    command = ['nohup', BASE_PYTHON, '-u', str(runner), 'run', '--bundle', str(bundle),
               '--confirmed-plan', confirmed]
    with (bundle / 'logs/nohup.log').open('xb') as log:
        process = subprocess.Popen(command, cwd=bundle, stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    receipt = {'pid': process.pid, 'pgid': process.pid, 'at_hkt': now(), 'plan_id': confirmed,
               'command': command, 'launch_source': 'explicit --confirmed-plan after user confirmation'}
    write(bundle / 'launch-receipt.json', receipt)
    (bundle / 'supervisor.pid').write_text(str(process.pid) + '\n')
    return receipt


def junit(path, required):
    root = ET.parse(path).getroot()
    cases = list(root.iter('testcase'))
    failures = list(root.iter('failure')) + list(root.iter('error'))
    skipped = list(root.iter('skipped'))
    names = {c.attrib['name'] for c in cases}
    summary = {'tests': len(cases), 'failures_or_errors': len(failures), 'skipped': len(skipped),
               'missing_required': sorted(set(required) - names)}
    assert cases and not failures and not skipped and not summary['missing_required'], summary
    return summary


def terminate(process):
    if process is not None and process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)


def run(bundle, confirmed):
    manifest = require_confirmation(bundle, confirmed)
    lock = (bundle / 'supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if read(bundle / 'status.json')['status'] != 'PREPARED_AWAITING_USER_CONFIRMATION':
        raise RuntimeError('Bundle already attempted; do not overwrite evidence.')
    state = {'status': 'RUNNING', 'plan_id': confirmed, 'started_at_hkt': now(), 'pid': os.getpid(),
             'tests_started': False, 'formal_experiment_started': False, 'm2_acceptance_issued': False, 'stages': []}
    write(bundle / 'status.json', state)
    started, process, output, stage_started = time.monotonic(), None, None, None
    def interrupted(signum, frame):
        raise InterruptedError('Supervisor signal ' + str(signum))
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        verify(bundle)
        source = bundle / 'frozen_src'
        env = {k: os.environ[k] for k in ('PATH', 'HOME', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH') if k in os.environ}
        env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                   HF_DATASETS_OFFLINE='1', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1', PYTHONDONTWRITEBYTECODE='1',
                   PYTHONPATH=str(source), BGE_MODEL_PATH=manifest['bge_path'], PYTHONHASHSEED='0')
        # Synthetic services only: disallow IP connections made by the test process.
        entry = '''import os,runpy,socket,sys
source=sys.argv.pop(1)
os.chdir(source)
sys.path.insert(0,source)
def no_network(event,args):
 if event == 'socket.connect' and args[0].family in (socket.AF_INET,socket.AF_INET6):
  raise RuntimeError('Day-one correctness tests cannot make IP service calls')
sys.addaudithook(no_network)
runpy.run_module('pytest',run_name='__main__')'''
        for stage in manifest['stages']:
            if (bundle / 'STOP').exists():
                raise InterruptedError('STOP requested')
            name = stage['name']
            output = bundle / 'artifacts' / name
            output.mkdir()
            custom = dict(env, CUDA_VISIBLE_DEVICES='0' if name == '03-native-mvr-cuda' else '',
                          MVR_NATIVE_TESTS='1' if name == '03-native-mvr-cuda' else '0', MVR_TEST_DEVICE='cuda:0')
            if name == '03-native-mvr-cuda':
                gpu = subprocess.check_output(['nvidia-smi', '--id=0',
                    '--query-gpu=name,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
                (output / 'gpu-before.txt').write_text(gpu)
                fields = gpu.strip().split(',')
                assert int(fields[-2]) <= manifest['execution']['max_gpu_memory_used_before_native_mib'], 'GPU occupied'
                assert int(fields[-1]) <= manifest['execution']['max_gpu_utilization_before_native_percent'], 'GPU busy'
            command = [stage['python'], '-u', '-c', entry, str(source), '-q', '-rA', '--durations=15',
                       '-p', 'no:cacheprovider', *stage['tests'], '--basetemp=' + str(output / 'tmp'),
                       '--junitxml=' + str(output / 'junit.xml')]
            write(output / 'command.json', {'command': command, 'cwd': str(source),
                                          'environment_overrides': {k: custom[k] for k in custom if k not in {'PATH', 'HOME', 'LD_LIBRARY_PATH'}}})
            state.update(stage=name, tests_started=True)
            write(bundle / 'status.json', state)
            print(now(), 'START', name, flush=True)
            stage_started = time.monotonic()
            with (bundle / 'logs' / (name + '.log')).open('xb') as log:
                process = subprocess.Popen(command, cwd=source, env=custom, stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                write(output / 'process.json', {'pid': process.pid, 'pgid': process.pid, 'at_hkt': now()})
                while process.poll() is None:
                    if (bundle / 'STOP').exists():
                        raise InterruptedError('STOP requested')
                    if time.monotonic() - started > manifest['execution']['wall_limit_seconds']:
                        raise TimeoutError('overall two-hour limit exceeded')
                    if time.monotonic() - stage_started > stage['timeout_seconds']:
                        raise TimeoutError(name + ' stage timeout')
                    time.sleep(1)
            receipt = {'stage': name, 'exit_code': process.returncode,
                       'wall_seconds': time.monotonic() - stage_started, 'at_hkt': now()}
            write(output / 'receipt.json', receipt)
            if process.returncode != 0:
                raise RuntimeError(name + ' failed; no automatic retry or source changes')
            receipt['junit'] = junit(output / 'junit.xml', stage['required_names'])
            receipt['junit_sha256'] = digest(output / 'junit.xml')
            write(output / 'receipt.json', receipt)
            state['stages'].append(receipt)
            write(bundle / 'status.json', state)
            print(now(), 'PASS', name, receipt['junit'], flush=True)
        verify(bundle)
        state.update(status='BASELINE_CHECKS_PASSED', completed_at_hkt=now(),
                     acceptance_scope='current baseline only; acceleration/full M2 remains pending',
                     pending_acceptance=manifest['pending_acceptance'])
    except BaseException as exc:
        terminate(process)
        if output is not None and stage_started is not None:
            write(output / 'failure.json', {'status': 'INCOMPLETE', 'at_hkt': now(),
                  'exit_code': process.returncode if process else None,
                  'wall_seconds': time.monotonic() - stage_started,
                  'error': type(exc).__name__ + ': ' + str(exc)})
        state.update(status='INCOMPLETE', error=type(exc).__name__ + ': ' + str(exc), completed_at_hkt=now())
        write(bundle / 'status.json', state)
        raise
    write(bundle / 'status.json', state)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'verify', 'launch', 'run'])
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--confirmed-plan', default=None)
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    if args.action == 'prepare':
        result = prepare(bundle)
    elif args.action == 'verify':
        result = verify(bundle)
    elif args.action == 'launch':
        result = launch(bundle, args.confirmed_plan)
    else:
        result = run(bundle, args.confirmed_plan)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
