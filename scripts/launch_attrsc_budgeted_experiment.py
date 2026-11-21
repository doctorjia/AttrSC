#!/usr/bin/env python3
"""Run fresh hardware acceptance, then the authorized serial calibration queue.

This supervisor owns startup/status only. Every experiment runs from a new
immutable source copy. Test and calibration scoring are separate later stages.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.lmarena_paper.contracts import content_id
from benchmarks.lmarena_paper.freeze import record, sha256
from benchmarks.lmarena_stream.checkpoint import atomic_json
from scripts.prepare_attrsc_calibration_budget import load_plan, METHODS


def read(path):
    return json.loads(Path(path).read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def execution_environment(source):
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
           'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1',
           'VECLIB_MAXIMUM_THREADS': '1', 'CUDA_VISIBLE_DEVICES': '0',
           'TOKENIZERS_PARALLELISM': 'false', 'HF_HUB_OFFLINE': '1',
           'TRANSFORMERS_OFFLINE': '1', 'PYTHONPATH': str(source)}
    env.pop('MVR_NATIVE_TESTS', None)
    bge = Path('/root/.cache/huggingface/hub/models--BAAI--bge-base-en-v1.5')
    env['BGE_MODEL_PATH'] = str(bge / 'snapshots' / (bge / 'refs/main').read_text().strip())
    return env


def make_queue(root, parent_path, engineering, run_root):
    parent, parent_record, _, _ = load_plan(parent_path)
    reg = read(engineering / 'registration.json')
    jobs = deepcopy(parent['jobs'])
    for job in jobs:
        job['output'] = str(run_root / job['method'] / job['config_id'] / f'seed-{job["seed"]}')
    queue = {'schema_version': 1, 'parent_plan': {**parent_record, 'plan_id': parent['plan_id']},
             'registration_candidate': str(engineering / 'registration.json'),
             **{key: reg[key] for key in ('registration_id', 'implementation_sha256', 'dataset_manifest_sha256')},
             'frozen_source': str(engineering / 'frozen_src'),
             'frozen_source_manifest_sha256': sha256(engineering / 'source-manifest.json'),
             'budget_policy_id': content_id(reg['config']['calibration_budget']),
             'run_root': str(run_root), 'jobs': jobs}
    queue['queue_id'] = content_id(queue)
    from scripts.run_attrsc_budgeted_calibration_campaign import validate_queue
    validate_queue(root, queue)
    return queue


def monitoring_plan(parent, queue, engineering, authorization):
    plan = deepcopy(parent)
    plan.pop('plan_id')
    plan.update(status='AWAITING_FRESH_ACCEPTANCE', created_at_utc=now(),
                authorization=authorization, parent_plan=queue['parent_plan'],
                registration=record(engineering / 'registration.json'),
                source_manifest=record(engineering / 'source-manifest.json'),
                jobs=queue['jobs'], frozen_source=queue['frozen_source'],
                budget_policy_id=queue['budget_policy_id'], queue_id=queue['queue_id'],
                formal_runs_started=False, old_checkpoints_reused=False, old_acceptance_reused=False,
                restart_policy='authorized fresh calibration after matching real M2 acceptance')
    for key in ('registration_id', 'implementation_sha256', 'dataset_manifest_sha256'):
        plan[key] = queue[key]
    plan['required_before_formal_launch'] = ['new registration-bound seven-part M2 acceptance',
        'matching real hardware/step-budget evidence', 'fresh output paths and the serial campaign lock']
    plan['plan_id'] = content_id(plan)
    return plan


class Supervisor:
    def __init__(self, args):
        self.args = args
        self.root, self.out = args.root.resolve(), args.output.resolve()
        self.engineering = self.root / 'm2-engineering' / args.revision
        self.live = self.root / 'm2-live-probes' / args.revision
        self.branches = self.root / 'm2-verifier-branches' / args.revision
        self.controller = self.root / 'm3' / args.revision
        self.source = self.engineering / 'frozen_src'
        self.registration = self.engineering / 'registration.json'
        self.resource_acceptance = self.engineering / 'resource-acceptance.json'
        self.queue_path = self.root / 'm3' / f'calibration-queue-{args.revision}.json'
        self.plan_path = self.root / f'restart-plan-active8-{args.revision}.json'
        self.env = execution_environment(self.source)
        self.stage = 'STARTUP'
        self.formal_started = False
        self.controller_pid = None

    def publish(self, **updates):
        common = {'stage': self.stage, 'updated_at_utc': now(),
                  'updated_at_hkt': datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat(),
                  'startup_supervisor_pid': os.getpid(), 'startup_directory': str(self.out),
                  'startup_log': str(self.out / 'startup.jsonl'),
                  'formal_controller_pid': self.controller_pid,
                  'formal_runs_started': self.formal_started,
                  'formal_calibration_started': self.formal_started,
                  'formal_test_started': False,
                  'm2_engineering_directory': str(self.engineering),
                  'm2_live_probes_directory': str(self.live),
                  'm2_verifier_branches_directory': str(self.branches),
                  'm2_resource_acceptance': str(self.resource_acceptance),
                  'm2_storage_forecast': str(ROOT / 'results/attrsc_lmarena_paper_v1/p1_pilot_20261105_v2/budget.json'),
                  'controller_directory': str(self.controller),
                  'controller_path': str(self.source / 'scripts/run_attrsc_budgeted_calibration_campaign.py')}
        if self.registration.exists():
            reg = read(self.registration)
            common.update(registration_candidate=str(self.registration), registration_id=reg['registration_id'],
                          implementation_sha256=reg['implementation_sha256'])
        if self.plan_path.exists():
            common.update(restart_plan=self.plan_path.name, plan_id=read(self.plan_path)['plan_id'],
                          calibration_queue=str(self.queue_path))
        common.update(updates)
        for name in ('status.json', 'campaign-stages.json'):
            path = self.root / name
            old = read(path) if path.exists() else {}
            atomic_json(path, {**old, **common})
        atomic_json(self.out / 'status.json', common)

    def event(self, action, **fields):
        with (self.out / 'startup.jsonl').open('a') as handle:
            handle.write(json.dumps({'at_utc': now(), 'action': action, **fields}, ensure_ascii=False) + '\n')
            handle.flush()
            os.fsync(handle.fileno())

    def child(self, stage, script, arguments, status_path=None, formal=False):
        self.stage = stage
        log_path = self.out / f'{stage.lower()}.log'
        receipt_path = self.out / f'{stage.lower()}-receipt.json'
        require(not receipt_path.exists() and not log_path.exists(), 'startup stage already exists; inspect before recovery')
        command = [sys.executable, str(self.source / 'scripts' / script), *map(str, arguments)]
        started = now()
        self.event('stage_start', stage=stage, command=command, log=str(log_path))
        with ExitStack() as stack:
            log = stack.enter_context(log_path.open('x'))
            inherited_fds = ()
            if stage in {'M2_REGRESSION_NATIVE_GPU_FULLFLOW', 'M2_EIGHT_LIVE_PROBES', 'M2_VERIFIER_BRANCHES'}:
                allocation = stack.enter_context((self.root / 'calibration-supervisor.lock').open('a'))
                fcntl.flock(allocation, fcntl.LOCK_EX | fcntl.LOCK_NB)
                # The stage harness retains the allocation if this parent exits.
                inherited_fds = (allocation.fileno(),)
            child = subprocess.Popen(command, cwd=self.source, env=self.env, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, pass_fds=inherited_fds)
            if formal:
                self.controller_pid = child.pid
            while True:
                progress = read(status_path) if status_path and status_path.exists() else None
                worker = None
                if status_path:
                    path = status_path.parent / 'diagnostics/active-worker.json'
                    if formal and progress and progress.get('job_id'):
                        path = self.controller / 'diagnostics' / progress['job_id'] / 'active-worker.json'
                    if path.exists():
                        worker = read(path)
                worker_command = worker.get('command', []) if worker else []
                if formal and any(worker_command[i:i+2] == ['--purpose', 'formal']
                                  for i in range(len(worker_command))):
                    # The controller wrote this only after Popen succeeded.
                    self.formal_started = True
                self.publish(status='FORMAL_CALIBRATION_RUNNING' if self.formal_started else 'STARTUP_RUNNING',
                             active_stage_pid=child.pid, active_stage_log=str(log_path),
                             active_stage_progress=progress, active_worker=worker)
                code = child.poll()
                if code is not None:
                    break
                time.sleep(10)
        receipt = {'stage': stage, 'command': command, 'pid': child.pid, 'started_at_utc': started,
                   'finished_at_utc': now(), 'exit_code': code, 'log': record(log_path)}
        atomic_json(receipt_path, receipt)
        self.event('stage_exit', **receipt)
        require(code == 0, f'{stage} failed: inspect {log_path}; evidence and charges retained')

    def run(self):
        self.out.mkdir(parents=True, exist_ok=True)
        require(not (self.out / 'supervisor.json').exists(), 'startup has already run; inspect its durable state')
        require(not self.engineering.exists(), 'new source freeze requires a fresh engineering directory')
        require(not (self.root / 'm2-acceptance.json').exists(), 'existing acceptance must not be overwritten')
        outputs = [self.live, self.branches, self.controller, self.queue_path, self.plan_path,
                   self.root / f'calibration-{self.args.revision}',
                   self.root / 'm2-engineering/terra-completed-resume.json']
        outputs += [self.root / 'm2-engineering/storage-probe' / (method + suffix)
                    for method in METHODS for suffix in ('.tar.zst', '.tar.zst.json')]
        require(not any(path.exists() for path in outputs),
                'immutable startup outputs already exist; preserve them and inspect before a new launch')
        parent, _, _, _ = load_plan(self.args.parent_plan)
        authorization = read(self.root / 'status.json').get('launch_authorization')
        require(bool(authorization), 'missing recorded startup authorization')
        self.stage = 'FREEZING_NEW_BUDGETED_SOURCE'
        atomic_json(self.out / 'supervisor.json', {'pid': os.getpid(), 'started_at_utc': now(),
            'script': record(Path(__file__)), 'config': record(self.args.config),
            'parent_plan': record(self.args.parent_plan), 'authorization': authorization})
        self.publish(status='STARTUP_RUNNING', m2_acceptance_issued=False)
        from scripts.run_attrsc_m2_engineering import prepare
        self.engineering.mkdir(parents=True)
        prepare(self.engineering, self.args.audit.resolve(), self.args.config.resolve())
        self.child('M2_NEW_REGISTRATION', 'run_attrsc_lmarena_paper.py',
                   ['--bundle', read(self.engineering / 'source-manifest.json')['data_directory'],
                    'register', '--config', self.engineering / 'runtime-config.json', '--output', self.registration])
        queue = make_queue(self.root, self.args.parent_plan, self.engineering,
                           self.root / f'calibration-{self.args.revision}')
        require(not self.queue_path.exists() and not self.plan_path.exists(), 'new queue/plan paths already exist')
        self.queue_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(self.queue_path, queue)
        atomic_json(self.plan_path, monitoring_plan(parent, queue, self.engineering, authorization))
        self.child('M2_SHARED_RESOURCE_ACCEPTANCE', 'verify_attrsc_calibration_resources.py',
                   ['--registration', self.registration, '--root', self.root,
                    '--output', self.engineering / 'resource-acceptance.json',
                    '--evidence-dir', self.engineering / 'resource-evidence'])
        self.child('M2_REGRESSION_NATIVE_GPU_FULLFLOW', 'run_attrsc_m2_engineering.py',
                   ['--output', self.engineering, '--audit', self.args.audit.resolve(), '--config', self.args.config.resolve()],
                   self.engineering / 'status.json')
        self.child('M2_EIGHT_LIVE_PROBES', 'run_attrsc_m2_live_probes.py',
                   ['--engineering', self.engineering, '--output', self.live], self.live / 'status.json')
        self.child('M2_VERIFIER_BRANCHES', 'run_attrsc_verifier_branches.py',
                   ['--engineering', self.engineering, '--output', self.branches, '--wait-for', self.live,
                    '--bundle', read(self.engineering / 'source-manifest.json')['data_directory']],
                   self.branches / 'status.json')
        self.resource_acceptance = self.engineering / 'loaded-resource-acceptance.json'
        self.child('M2_LOADED_MODEL_RESOURCES', 'verify_attrsc_calibration_resources.py',
                   ['--registration', self.registration, '--root', self.root, '--load-models',
                    '--output', self.resource_acceptance,
                    '--evidence-dir', self.engineering / 'loaded-resource-evidence'])
        for method in METHODS:
            self.child('M2_ARCHIVE_' + method.upper(), 'archive_attrsc_paper_run.py',
                       ['archive', '--run', self.live / 'runs' / method, '--closed-engineering',
                        '--output', self.root / 'm2-engineering/storage-probe' / f'{method}.tar.zst'])
        active = read(self.root / 'active-pilot.json')
        self.child('M2_TERRA_COMPLETED_RESUME', 'verify_attrsc_terra_completed_resume.py',
                   ['--pilot', self.root / active['terra_directory'],
                    '--judges', self.root / active['local_judges_directory'], '--registration', self.registration,
                    '--output', self.root / 'm2-engineering/terra-completed-resume.json'])
        self.child('M2_ISSUE_ACCEPTANCE', 'verify_attrsc_m2_acceptance.py', ['--root', self.root, '--issue'])
        acceptance_path = self.root / 'm2-acceptance.json'
        acceptance = read(acceptance_path)
        require(acceptance['status'] == 'ACCEPTED' and acceptance['registration_id'] == queue['registration_id'],
                'acceptance does not permit this new calibration')
        self.publish(m2_acceptance_issued=True, m2_acceptance=str(acceptance_path),
                     acceptance_id=acceptance['acceptance_id'], calibration_budget_status='ACCEPTED')
        self.child('FORMAL_CALIBRATION', 'run_attrsc_budgeted_calibration_campaign.py',
                   ['--root', self.root, '--queue', self.queue_path, '--acceptance', acceptance_path,
                    '--output', self.controller], self.controller / 'status.json', formal=True)
        self.stage = 'RAW_CALIBRATION_COMPLETE_PENDING_AUDIT_AND_SELECTION'
        self.publish(status='RAW_CALIBRATION_COMPLETE', active_stage_pid=None, active_worker=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'output', 'config', 'parent-plan', 'audit'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--revision', default='budget_steps_v1')
    args = parser.parse_args()
    require(args.revision.replace('_', '').replace('-', '').isalnum(), 'invalid revision directory name')
    supervisor = Supervisor(args)
    with (args.root / 'experiment-startup.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            supervisor.run()
        except BaseException as exc:
            supervisor.publish(status='STARTUP_INCOMPLETE', error=f'{type(exc).__name__}: {exc}')
            supervisor.event('failed', error=f'{type(exc).__name__}: {exc}')
            raise


if __name__ == '__main__':
    main()
