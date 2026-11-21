#!/usr/bin/env python3
"""Prepare/check a shared optimizer-step budget; never launch an experiment.

Prepare: --plan restart-plan.json --output NEW_DIRECTORY
Check:   --check --output DIRECTORY [--require-ready]
The derived runtime config applies 128 native NN steps per update and 4096 per
calibration trajectory through the common calibration-only budget schema. This
does not change test training or certify runtime/resource-control acceptance.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.lmarena_paper.calibration_budget import default_budget, validate_budget


METHODS = ('gptcache', 'filtered_gptcache', 'gencache', 'cortex', 'krites',
           'vcache', 'mvr_cache_online', 'attrsc')
SEEDS = (142, 143, 144)
FILENAME = 'calibration-budget.json'
CONFIG_FILENAME = 'runtime-config.json'


def content_id(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_record(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    return json.loads(raw), {'path': str(path), 'bytes': len(raw),
                            'sha256': hashlib.sha256(raw).hexdigest()}


def check_identity(value, key):
    require(content_id({k: v for k, v in value.items() if k != key}) == value.get(key),
            f'{key} does not match content')


def load_plan(path):
    """Validate all 288 jobs against the exact, content-bound registration."""
    plan, plan_record = read_record(path)
    check_identity(plan, 'plan_id')
    require(len(plan['active_methods']) == 8 and set(plan['active_methods']) == set(METHODS)
            and plan.get('excluded_methods', []) == [], 'an eight-method plan is required')
    require(plan['planned_trajectories'] == len(plan['jobs']) == 288,
            'the complete 288-job calibration grid is required')
    registration, registration_record = read_record(plan['registration']['path'])
    require(registration_record == plan['registration'], 'registration file binding changed')
    check_identity(registration, 'registration_id')
    for key in ('registration_id', 'implementation_sha256', 'dataset_manifest_sha256'):
        require(plan[key] == registration[key], f'plan/registration {key} mismatch')
    config = registration['config']
    require(set(config['methods']) == set(registration['configurations']) == set(METHODS),
            'registration must contain all eight methods')
    require(config['selection']['calibration_seeds'] == list(SEEDS),
            'registered calibration seeds changed')
    expected = {}
    for method in METHODS:
        spec = config['methods'][method]
        keys = sorted(spec['search_grid'])
        parameters = [{**spec['parameters'], **dict(zip(keys, values))}
                      for values in product(*(spec['search_grid'][k] for k in keys))]
        grid = {content_id(p)[:12]: p for p in parameters}
        require(len(parameters) == len(grid) == 12 and grid == registration['configurations'][method],
                f'{method}: twelve distinct registered configurations are required')
        expected.update({(method, cid, seed): p for cid, p in grid.items() for seed in SEEDS})
    seen, outputs = set(), set()
    for job in plan['jobs']:
        key = (job['method'], job['config_id'], job['seed'])
        require(key in expected and key not in seen, 'duplicate or unregistered calibration job')
        require(job['split'] == 'calibration' and job['purpose'] == 'formal'
                and job['parameters'] == expected[key]
                and job['order_sha256'] == registration['orders'][f'calibration:{job["seed"]}'],
                'job split, parameters, purpose, or order differs from registration')
        output = str(Path(job['output']).resolve())
        require(output not in outputs, 'calibration jobs share an output directory')
        seen.add(key)
        outputs.add(output)
    require(seen == set(expected), 'the complete registered grid is required')
    return plan, plan_record, registration, registration_record


def serialized(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()


def build_artifacts(plan_path):
    plan, plan_record, registration, registration_record = load_plan(plan_path)
    policy = default_budget()
    validate_budget(policy)
    policy_id = content_id(policy)
    derived = deepcopy(registration['config'])
    # The resolver applies these only to calibration. In particular, do not
    # overwrite methods.mvr_cache_online.training and thereby alter test runs.
    derived['calibration_budget'] = policy
    config_bytes = serialized(derived)
    draft = {
        'schema_version': 1,
        'status': 'CONFIGURED_NOT_STARTED',
        'purpose': 'configuration_only_no_experiment_launch',
        'source_plan': {**plan_record, 'plan_id': plan['plan_id']},
        'registration': {**registration_record, 'registration_id': registration['registration_id']},
        'dataset_manifest_sha256': registration['dataset_manifest_sha256'],
        'implementation_sha256': registration['implementation_sha256'],
        'preserved': {
            'planned_trajectories': 288, 'jobs_sha256': content_id(plan['jobs']),
            'orders_sha256': content_id(registration['orders']),
            'method_settings_sha256': content_id(registration['config']['methods']),
            'mvr_training_sha256': content_id(registration['config']['methods']['mvr_cache_online']['training']),
            'rule': 'parent method names, data, splits, seeds, jobs, method settings, and selection are unchanged; only the calibration-only step-budget overlay is added',
        },
        'shared_policy': policy,
        'policy_id': policy_id,
        'method_policy_bindings': dict.fromkeys(METHODS, policy_id),
        'derived_runtime_config': {
            'path': CONFIG_FILENAME, 'bytes': len(config_bytes),
            'sha256': hashlib.sha256(config_bytes).hexdigest(),
            'config_id': content_id(derived),
        },
        'accounting_rules': {
            'scope': 'calibration only; each method receives the same native NN step limits',
            'trajectories_per_method': 36,
            'maximum_steps_per_method_stage': 36 * policy['max_optimizer_steps_per_trajectory'],
            'stage_upper_bound_is_not_a_transferable_pool': True,
            'methods_without_native_nn_training': 'zero applicable optimizer steps; no dummy training',
            'excluded_units': ['requests', 'embedding calls', 'Bayesian gate fitting iterations',
                               'LLM/API calls', 'tokens', 'index maintenance'],
            'resume_rule': 'failed attempts, retries, and rollback work consume the same physical step ledger; checkpoint restoration never replenishes it',
            'exhaustion_rule': 'freeze native NN actor/calibrator updates; continue cache/gate updates and the full request stream',
            'completion_rule': 'all 288 registered jobs and full calibration orders remain required; no partial trajectory is complete',
            'wall_time_rule': 'no wall-clock deadline; record actual elapsed time separately',
            'comparison_rule': 'equal step ceilings are not equal total FLOPs, elapsed time, or API spend',
            'api_usage': 'retain registered models; report calls, tokens, charges, failures, and retries separately',
        },
        'launch_acceptance': {
            'status': 'REQUIRES_ACCEPTANCE',
            'new_frozen_source_and_registration_required': True,
            'eight_method_controller_and_recovery_accepted': False,
            'cpu_gpu_ram_caps_verified': False,
            'resource_rule': 'equal available single-host pool including local services; inventory is not a verified deployment limit; OOM or sampled RSS does not prove enforcement',
            'note': 'this preparation tool neither launches work nor certifies implementation/resource enforcement',
        },
        'formal_runs_started': False,
        'ready_for_launch': False,
    }
    draft['revision_id'] = content_id(draft)
    return draft, derived


def readiness(draft, require_ready=False):
    blockers = ['new_frozen_registration_required', 'execution_and_resource_enforcement_requires_acceptance']
    if require_ready:
        raise ValueError('not ready: ' + '; '.join(blockers))
    return {'status': draft['status'], 'revision_id': draft['revision_id'],
            'policy_id': draft['policy_id'], 'verified_configuration': True,
            'ready_for_launch': False, 'blockers': blockers}


def prepare(plan_path, output, *, require_ready=False):
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'output already exists; use a new revision directory: {output}')
    draft, derived = build_artifacts(plan_path)
    result = readiness(draft, require_ready)
    output.mkdir(parents=True, exist_ok=False)
    for name, value in ((FILENAME, draft), (CONFIG_FILENAME, derived)):
        with (output / name).open('xb') as handle:
            handle.write(serialized(value))
    return result


def check(output, *, plan_path=None, require_ready=False):
    draft, _ = read_record(Path(output) / FILENAME)
    check_identity(draft, 'revision_id')
    source = draft['source_plan']['path']
    if plan_path is not None:
        require(Path(plan_path).resolve() == Path(source), 'check uses a different source plan')
    expected, expected_config = build_artifacts(source)
    require(draft == expected, 'draft or source bindings changed; create a new revision')
    config, record = read_record(Path(output) / CONFIG_FILENAME)
    require(config == expected_config and all(record[key] == expected['derived_runtime_config'][key]
                                             for key in ('bytes', 'sha256')),
            'derived runtime config changed')
    return readiness(draft, require_ready)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, help='content-bound eight-method restart plan')
    parser.add_argument('--output', type=Path, required=True, help='new revision directory, or existing draft with --check')
    parser.add_argument('--check', action='store_true', help='read-only verification of an existing draft')
    parser.add_argument('--require-ready', action='store_true', help='fail unless the new registration and execution control are accepted')
    args = parser.parse_args(argv)
    if not args.check and args.plan is None:
        parser.error('--plan is required when preparing a draft')
    try:
        result = (check(args.output, plan_path=args.plan, require_ready=args.require_ready) if args.check
                  else prepare(args.plan, args.output, require_ready=args.require_ready))
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        parser.exit(2, f'error: {exc}\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
