#!/usr/bin/env python3
"""One-shot nohup feasibility measurements; never issue accelerated/M2 acceptance.

The tested implementation is the immutable day-one baseline. Missing acceleration
work is an explicit failed readiness gate, not a baseline-versus-itself comparison.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
PYTHON = '/root/miniforge3/bin/python'
MVR_PYTHON = '/root/miniforge3/envs/mvr-cache/bin/python'
GAPS = [
    'No implemented accelerated candidate or independent baseline/candidate equivalence receipt.',
    'Incremental state hashing and persistent shared features are not implemented.',
    'DeepSeek probe is not a production backend/context-tokenizer/recovery acceptance.',
    'No measured eight-method resource-constrained execution DAG.',
    'E3 eligible population and E9 data/sample sizes are not frozen.',
    'New-protocol Terra sample budget/throughput and Llama GPU budget are unmeasured.',
]


def now():
    return datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024**2), b''):
            value.update(block)
    return value.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()


def inventory(path):
    return {str(p.relative_to(path)): digest(p) for p in sorted(path.rglob('*')) if p.is_file()}


def environment(source, bge, *, api=False):
    env = {k: os.environ[k] for k in ('PATH', 'HOME', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH') if k in os.environ}
    env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               PYTHONHASHSEED='0', PYTHONDONTWRITEBYTECODE='1', TOKENIZERS_PARALLELISM='false',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1',
               PYTHONPATH=str(source), BGE_MODEL_PATH=bge, CUDA_VISIBLE_DEVICES='0')
    if api:
        for key in ('DEEPSEEK_API_KEY', 'OPENAI_API_KEY', 'OPENAI_BASE_URL'):
            if key in os.environ:
                env[key] = os.environ[key]
    return env


def prepare(bundle):
    if bundle.exists():
        raise FileExistsError('Use a new evidence directory.')
    baseline = ROOT / 'results/attrsc_day1_correctness_20261111_v3'
    proof, baseline_plan = read(baseline / 'status.json'), read(baseline / 'plan.json')
    if proof['status'] != 'BASELINE_CHECKS_PASSED':
        raise ValueError('Baseline correctness has not passed.')
    if inventory(baseline / 'frozen_src') != baseline_plan['source_files']:
        raise ValueError('Passed baseline source has changed.')
    bundle.mkdir(parents=True)
    source = bundle / 'frozen_src'
    shutil.copytree(baseline / 'frozen_src', source)
    for directory in ('harness', 'logs', 'runs', 'receipts'):
        (bundle / directory).mkdir()
    for origin, name in [(Path(__file__), 'runner.py'),
                         (ROOT / 'benchmarks/lmarena_paper/feasibility.py', 'feasibility.py'),
                         (ROOT / 'scripts/probe_attrsc_deepseek_feasibility.py', 'api_probe.py')]:
        shutil.copyfile(origin, bundle / 'harness' / name)
    formal = ROOT / 'results/attrsc_lmarena_paper_ai_audit_v2_capacity1000_v1'
    previous = read(formal / 'm2-engineering/fullflow_v1/registration.json')
    write(bundle / 'runtime-config.json', previous['config'])
    data = ROOT / 'results/attrsc_lmarena_paper_v1/data'
    env = environment(source, baseline_plan['bge_path'])
    command = [PYTHON, str(source / 'scripts/run_attrsc_lmarena_paper.py'), '--bundle', str(data),
               'register', '--config', str(bundle / 'runtime-config.json'),
               '--output', str(bundle / 'registration.json')]
    with (bundle / 'logs/registration.log').open('x') as log:
        result = subprocess.run(command, cwd=source, env=env, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, timeout=600)
    if result.returncode:
        raise RuntimeError('Engineering registration failed; inspect registration.log')
    registration = read(bundle / 'registration.json')
    jobs = [{'name': 'deepseek-concurrency', 'kind': 'api', 'timeout_seconds': 1800}]

    def add(method, label, count, seconds, parameters=None):
        parameters = parameters or registration['config']['methods'][method]['parameters']
        cid = next(k for k, p in registration['configurations'][method].items() if p == parameters)
        jobs.append({'name': method + '-' + label, 'kind': 'baseline', 'method': method,
                     'config_id': cid, 'parameters': parameters, 'stop_after': count,
                     'timeout_seconds': seconds, 'expected_requests': 8542})

    add('mvr_cache_online', 'full', 8542, 12 * 3600)
    add('gencache', 'full', 8542, 6 * 3600)
    add('mvr_cache_online', 'stress', 1500, 2700,
        registration['configurations']['mvr_cache_online']['e51994a09c19'])
    add('gencache', 'stress', 1500, 2700,
        registration['configurations']['gencache']['70043bc512b8'])
    for method in ('gptcache', 'filtered_gptcache', 'attrsc', 'cortex', 'krites', 'vcache'):
        add(method, 'window', 1500, 1800)
    shutil.copyfile(ROOT / 'analysis/experiment_efficiency_plan_20261111/budget.json', bundle / 'budget.json')
    plan = {'created_at_hkt': now(), 'bundle': str(bundle), 'repository': str(ROOT),
            'scope': 'baseline long-flow profiling plus isolated API engineering measurements',
            'accelerated_candidate': None, 'acceleration_acceptance': 'NOT_READY', 'gaps': GAPS,
            'baseline_proof': {'path': str(baseline / 'status.json'), 'sha256': digest(baseline / 'status.json')},
            'source_files': inventory(source), 'harness_files': inventory(bundle / 'harness'),
            'input_files': {name: digest(bundle / name) for name in
                            ('runtime-config.json', 'registration.json', 'budget.json')},
            'protected_files': baseline_plan['protected_files'],
            'environments': baseline_plan['environments'],
            'bge_path': baseline_plan['bge_path'], 'bge_files': baseline_plan['bge_files'],
            'data': str(data), 'registration_id': registration['registration_id'],
            'dataset_manifest_sha256': registration['dataset_manifest_sha256'],
            'implementation_sha256': registration['implementation_sha256'],
            'jobs': jobs, 'wall_limit_seconds': 86400, 'minimum_free_disk_gib': 5,
            'max_process_tree_rss_gib': 30, 'minimum_available_ram_gib': 2,
            'cpu_threads_per_process': 1, 'gpu_workers': 1, 'concurrent_jobs': 1,
            'split': 'calibration', 'seed': 142, 'purpose': 'pilot',
            'api': {'model': 'deepseek-flash', 'tasks_per_kind': 64, 'concurrencies': [16, 32, 64],
                    'kinds': ['offline_judge', 'yesno', 'codegen'], 'max_generation_attempts': 576,
                    'automatic_retries': 0, 'credentials_logged': False},
            'formal_experiment_started': False, 'm2_acceptance_issued': False,
            'one_week_feasibility': 'NOT_ESTABLISHED',
            'deadline_note': 'This measurement cap does not restart the original one-week engineering budget.',
            'wallclock_note': 'Sequential shared-service deployment; not isolated latency or accelerated makespan.'}
    plan['plan_id'] = identity(plan)
    write(bundle / 'plan.json', plan)
    write(bundle / 'status.json', {'status': 'PREPARED', 'plan_id': plan['plan_id'],
                                 'acceleration_acceptance': 'NOT_READY',
                                 'one_week_feasibility': 'NOT_ESTABLISHED', 'jobs': []})
    command = [PYTHON, str(bundle / 'harness/runner.py'), 'launch', '--bundle', str(bundle)]
    (bundle / 'launch.sh').write_text('#!/usr/bin/env bash\nset -euo pipefail\nexec ' + shlex.join(command) + '\n')
    verify(bundle)
    return {'status': 'PREPARED', 'plan_id': plan['plan_id'], 'jobs': len(jobs)}


def verify(bundle):
    plan = read(bundle / 'plan.json')
    if plan['plan_id'] != identity({k: v for k, v in plan.items() if k != 'plan_id'}):
        raise ValueError('Plan changed.')
    for folder, key in [('frozen_src', 'source_files'), ('harness', 'harness_files')]:
        if inventory(bundle / folder) != plan[key]:
            raise ValueError(folder + ' changed.')
    for relative, expected in plan['input_files'].items():
        if digest(bundle / relative) != expected:
            raise ValueError('Frozen input changed: ' + relative)
    for path, expected in plan['protected_files'].items():
        if digest(path) != expected:
            raise ValueError('Formal input changed: ' + path)
    for relative, expected in plan['bge_files'].items():
        if digest(Path(plan['bge_path']) / relative) != expected:
            raise ValueError('BGE changed: ' + relative)
    spec = importlib.util.spec_from_file_location('day1_verifier', bundle / 'frozen_src/scripts/run_attrsc_day1_correctness.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for interpreter, expected in plan['environments'].items():
        if module.environment_metadata(interpreter) != expected:
            raise ValueError('Python environment changed: ' + interpreter)
    if digest(plan['baseline_proof']['path']) != plan['baseline_proof']['sha256']:
        raise ValueError('Baseline correctness receipt changed.')
    if shutil.disk_usage(bundle).free < plan['minimum_free_disk_gib'] * 1024**3:
        raise OSError('Insufficient free disk.')
    return plan


def launch(bundle):
    lock = (bundle / 'launch.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = verify(bundle)
    if read(bundle / 'status.json')['status'] != 'PREPARED' or (bundle / 'launch-receipt.json').exists():
        raise RuntimeError('One-shot bundle already attempted.')
    if (bundle / 'STOP').exists():
        raise RuntimeError('STOP requested.')
    command = ['nohup', PYTHON, '-B', '-u', str(bundle / 'harness/runner.py'), 'run', '--bundle', str(bundle)]
    with (bundle / 'logs/nohup.log').open('xb') as log:
        child = subprocess.Popen(command, cwd=bundle, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    receipt = {'pid': child.pid, 'pgid': child.pid, 'at_hkt': now(), 'plan_id': plan['plan_id'],
               'command': command, 'authorization': 'User requested nohup acceptance and feasibility measurements.'}
    write(bundle / 'launch-receipt.json', receipt)
    (bundle / 'supervisor.pid').write_text(str(child.pid) + '\n')
    return receipt


def terminate(child):
    if child is None:
        return
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        child.poll()
        return
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        child.poll()
        try:
            os.killpg(child.pid, 0)
        except ProcessLookupError:
            return
        time.sleep(.1)
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    child.wait(timeout=10)


def resource_sample(child):
    import psutil
    sample = {'at_hkt': now(), 'pid': child.pid,
              'available_ram_bytes': psutil.virtual_memory().available}
    try:
        process = psutil.Process(child.pid)
        family = [process, *process.children(recursive=True)]
        rss, cpu = 0, 0.
        for proc in family:
            try:
                rss += proc.memory_info().rss
                times = proc.cpu_times()
                cpu += times.user + times.system
            except psutil.Error:
                pass
        sample.update(rss_bytes=rss, cpu_seconds=cpu)
    except psutil.Error:
        sample['process_unavailable'] = True
    try:
        sample['gpu'] = subprocess.check_output(['nvidia-smi', '--id=0',
            '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True, timeout=10).strip()
    except (OSError, subprocess.SubprocessError) as error:
        sample['gpu_sampling_error'] = type(error).__name__
    return sample


def job_command(bundle, plan, job):
    if job['kind'] == 'api':
        return [PYTHON, '-u', str(bundle / 'harness/api_probe.py'), '--data', plan['data'],
                '--output', str(bundle / 'runs' / job['name']), '--tasks-per-kind', '64',
                '--concurrencies', '16,32,64', '--model', plan['api']['model']]
    interpreter = MVR_PYTHON if job['method'] == 'mvr_cache_online' else PYTHON
    return [interpreter, '-u', str(bundle / 'frozen_src/scripts/run_attrsc_lmarena_paper.py'),
            '--bundle', plan['data'], 'run', '--registration', str(bundle / 'registration.json'),
            '--method', job['method'], '--config-id', job['config_id'], '--split', 'calibration',
            '--seed', '142', '--purpose', 'pilot', '--stop-after', str(job['stop_after']),
            '--output', str(bundle / 'runs' / job['name']), '--device', 'cuda:0',
            '--generation-url', 'http://127.0.0.1:6388', '--embedding-url', 'http://127.0.0.1:6389']


def run(bundle):
    lock = (bundle / 'supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if read(bundle / 'status.json')['status'] != 'PREPARED':
        raise RuntimeError('One-shot bundle already attempted.')
    try:
        plan = verify(bundle)
        global_lock = (Path(plan['repository']) / 'results/attrsc-feasibility-supervisor.lock').open('a')
        fcntl.flock(global_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException as error:
        write(bundle / 'status.json', {'status': 'INCOMPLETE', 'startup_error': str(error), 'at_hkt': now()})
        raise
    child = None
    started = time.monotonic()
    state = {'status': 'RUNNING', 'plan_id': plan['plan_id'], 'pid': os.getpid(), 'started_at_hkt': now(),
             'acceleration_acceptance': 'NOT_READY', 'one_week_feasibility': 'NOT_ESTABLISHED',
             'formal_experiment_started': False, 'm2_acceptance_issued': False, 'jobs': []}
    write(bundle / 'status.json', state)
    write(bundle / 'acceleration-readiness.json', {'status': 'NOT_READY', 'checked_at_hkt': now(),
          'baseline_only': True, 'candidate_implementation': None, 'gaps': plan['gaps'],
          'evidence': {'baseline_proof': plan['baseline_proof'], 'implementation_sha256': plan['implementation_sha256']}})
    measurements = []
    job, job_started, saved_job = None, None, False
    summary = None

    def save_job(outcome, error=None):
        receipt = {'name': job['name'], 'kind': job['kind'],
                   'exit_code': child.returncode if child else None, 'outcome': outcome,
                   'wall_seconds': time.monotonic() - job_started, 'completed_at_hkt': now()}
        if error is not None:
            receipt['error'] = str(error)
        path = bundle / 'receipts' / (job['name'] + '.json')
        write(path, receipt)  # Exit/time evidence survives any summary failure.
        if job['kind'] == 'baseline':
            try:
                measurement = summary.summarize_run(bundle / 'runs' / job['name'],
                    observed_wall_seconds=receipt['wall_seconds'], expected_requests=job['expected_requests'])
                if receipt['exit_code'] != 0 or outcome != 'EXITED':
                    measurement['complete'] = False
                    measurement.setdefault('incomplete_reasons', []).append('Process did not finish successfully.')
                measurement.update(name=job['name'], method=job['method'], config_id=job['config_id'],
                                   job_outcome=outcome, process_exit_code=receipt['exit_code'],
                                   intended_stop_after=job['stop_after'])
                measurements.append(measurement)
                write(bundle / 'receipts' / (job['name'] + '-summary.json'), measurement)
                receipt['measurement_complete'] = measurement['complete']
                receipt['intended_stop_reached'] = bool(
                    receipt['exit_code'] == 0 and outcome == 'EXITED'
                    and measurement.get('accounting_complete')
                    and measurement.get('committed_events') == job['stop_after'])
            except Exception as exc:
                receipt.update(measurement_complete=False, summary_error=type(exc).__name__ + ': ' + str(exc))
        write(path, receipt)
        state['jobs'].append(receipt)
        write(bundle / 'measurements.json', measurements)
        try:
            projection = summary.project_feasibility(measurements, read(bundle / 'budget.json'))
            projection['api_evidence_directory'] = str(bundle / 'runs/deepseek-concurrency')
            write(bundle / 'one-week-feasibility.json', projection)
        except Exception as exc:
            write(bundle / 'one-week-feasibility.json', {'status': 'NOT_ESTABLISHED',
                  'summary_error': type(exc).__name__ + ': ' + str(exc)})
        write(bundle / 'status.json', state)
        print(now(), 'FINISH', job['name'], receipt, flush=True)

    def interrupted(signum, frame):
        raise InterruptedError('Supervisor received signal ' + str(signum))
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        spec = importlib.util.spec_from_file_location('feasibility_summary', bundle / 'harness/feasibility.py')
        summary = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(summary)
        # Local models remain local. Capture tags without loading/unloading any model.
        import httpx
        services = {}
        for port, model, expected in [(6388, 'qwen3.5:9b', read(bundle / 'runtime-config.json')['online_model']['digest']),
                                      (6389, 'qwen3-embedding:8b', '64b933495768fbd3b87c20583d379728a07471e0c66733a9df87cd1901b3c44b')]:
            response = httpx.get(f'http://127.0.0.1:{port}/api/tags', timeout=15, trust_env=False)
            response.raise_for_status()
            matches = [v for v in response.json()['models'] if v['name'] == model and v['digest'] == expected]
            if len(matches) != 1:
                raise ValueError('Local model identity mismatch: ' + model)
            services[str(port)] = {'model': model, 'digest': expected}
        write(bundle / 'service-preflight.json', {'at_hkt': now(), 'models': services})
        initial_gpu = subprocess.check_output(['nvidia-smi', '--id=0', '--query-gpu=memory.used,utilization.gpu',
                                              '--format=csv,noheader,nounits'], text=True, timeout=10).strip()
        mem, utilization = map(int, initial_gpu.split(','))
        if mem > 1024 or utilization > 10:
            raise RuntimeError('GPU occupied before profiling; no competing processes will be stopped.')
        for job in plan['jobs']:
            child, job_started, saved_job = None, None, False
            if (bundle / 'STOP').exists():
                raise InterruptedError('STOP requested.')
            if time.monotonic() - started >= plan['wall_limit_seconds']:
                raise TimeoutError('Overall 24-hour measurement limit reached.')
            verify(bundle)
            name = job['name']
            state.update(stage=name, updated_at_hkt=now())
            write(bundle / 'status.json', state)
            command = job_command(bundle, plan, job)
            write(bundle / 'receipts' / (name + '-command.json'), {'command': command, 'job': job,
                  'credentials': 'environment only; omitted from receipts'})
            env = environment(bundle / 'frozen_src', plan['bge_path'], api=job['kind'] == 'api')
            job_started = time.monotonic()
            print(now(), 'START', name, flush=True)
            outcome = 'EXITED'
            with (bundle / 'logs' / (name + '.log')).open('xb') as log, \
                    (bundle / 'receipts' / (name + '-resources.jsonl')).open('x') as resources:
                child = subprocess.Popen(command, cwd=bundle / 'frozen_src', env=env, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                write(bundle / 'receipts' / (name + '-process.json'), {'pid': child.pid, 'pgid': child.pid, 'at_hkt': now()})
                sampled = 0.
                while child.poll() is None:
                    current = time.monotonic()
                    if (bundle / 'STOP').exists():
                        raise InterruptedError('STOP requested.')
                    if current - started >= plan['wall_limit_seconds']:
                        raise TimeoutError('Overall 24-hour measurement limit reached.')
                    if current - job_started >= job['timeout_seconds']:
                        outcome = 'TIMEOUT'
                        terminate(child)
                        break
                    if current - sampled >= 30:
                        sample = resource_sample(child)
                        resources.write(json.dumps(sample) + '\n')
                        resources.flush()
                        if shutil.disk_usage(bundle).free < plan['minimum_free_disk_gib'] * 1024**3:
                            raise OSError('Free disk fell below reserve.')
                        if (sample.get('rss_bytes', 0) > plan.get('max_process_tree_rss_gib', float('inf')) * 1024**3
                                or sample.get('available_ram_bytes', float('inf')) < plan.get('minimum_available_ram_gib', 0) * 1024**3):
                            outcome = 'MEMORY_LIMIT'
                            terminate(child)
                            break
                        state.update(stage_elapsed_seconds=current - job_started, updated_at_hkt=now())
                        write(bundle / 'status.json', state)
                        sampled = current
                    time.sleep(1)
            terminate(child)  # Clean up any descendants left after a leader exits.
            if child.returncode != 0 and outcome == 'EXITED':
                outcome = 'FAILED'
            save_job(outcome)
            saved_job = True
        verify(bundle)
        state.update(status='MEASUREMENTS_FINISHED_ACCEPTANCE_NOT_ESTABLISHED', completed_at_hkt=now())
    except BaseException as error:
        terminate(child)
        if job_started is not None and not saved_job:
            save_job('ABORTED', error)
        state.update(status='INCOMPLETE', error=type(error).__name__ + ': ' + str(error), completed_at_hkt=now())
        write(bundle / 'status.json', state)
        raise
    finally:
        write(bundle / 'status.json', state)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'verify', 'launch', 'run'))
    parser.add_argument('--bundle', type=Path, required=True)
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    value = globals()[args.action](bundle)
    print(json.dumps(value if args.action != 'verify' else {'status': 'VERIFIED', 'plan_id': value['plan_id']},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
