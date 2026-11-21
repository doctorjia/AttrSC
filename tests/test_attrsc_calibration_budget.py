import copy
import json
from pathlib import Path

import pytest

from scripts import prepare_attrsc_calibration_budget as budget


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def rehash(value, key):
    value[key] = budget.content_id({k: v for k, v in value.items() if k != key})


@pytest.fixture
def plan_path(tmp_path):
    config = json.loads((Path(__file__).resolve().parents[1]
                         / 'configs/attrsc_lmarena_paper_runtime_v1.json').read_text())
    # Model the historical registration used by the real restart plan.
    config.pop('calibration_budget', None)
    grids = {}
    for method, spec in config['methods'].items():
        keys = sorted(spec['search_grid'])
        grid = [{**spec['parameters'], **dict(zip(keys, values))}
                for values in budget.product(*(spec['search_grid'][k] for k in keys))]
        grids[method] = {budget.content_id(p)[:12]: p for p in grid}
    registration = {'config': config, 'configurations': grids,
                    'dataset_manifest_sha256': 'synthetic-data', 'implementation_sha256': 'synthetic-code',
                    'orders': {f'{split}:{seed}': budget.content_id([split, seed])
                               for split, seeds in [('calibration', budget.SEEDS), ('test', (42, 43, 44))]
                               for seed in seeds}}
    rehash(registration, 'registration_id')
    reg_path = tmp_path / 'registration.json'
    write(reg_path, registration)
    plan = {'active_methods': list(budget.METHODS), 'excluded_methods': [],
            'planned_trajectories': 288, 'registration': budget.read_record(reg_path)[1],
            **{k: registration[k] for k in ('registration_id', 'implementation_sha256', 'dataset_manifest_sha256')},
            'jobs': [{'method': m, 'config_id': cid, 'parameters': p, 'seed': seed,
                      'split': 'calibration', 'purpose': 'formal',
                      'order_sha256': registration['orders'][f'calibration:{seed}'],
                      'output': str(tmp_path / 'calibration' / m / cid / f'seed-{seed}')}
                     for m, grid in grids.items() for cid, p in grid.items() for seed in budget.SEEDS]}
    rehash(plan, 'plan_id')
    path = tmp_path / 'restart-plan.json'
    write(path, plan)
    return path


def test_one_step_policy_preserves_inputs_and_derives_calibration_only_config(plan_path, tmp_path):
    plan_before = plan_path.read_bytes()
    plan, _, registration, record = budget.load_plan(plan_path)
    registration_before = Path(record['path']).read_bytes()
    out = tmp_path / 'draft'
    result = budget.prepare(plan_path, out)
    draft = json.loads((out / budget.FILENAME).read_text())
    assert result['status'] == 'CONFIGURED_NOT_STARTED'
    assert result['blockers'] == ['new_frozen_registration_required', 'execution_and_resource_enforcement_requires_acceptance']
    assert draft['shared_policy']['wall_time_limit_seconds'] is None
    assert draft['shared_policy']['max_optimizer_steps_per_update'] == 128
    assert draft['shared_policy']['max_optimizer_steps_per_trajectory'] == 4096
    assert draft['accounting_rules']['maximum_steps_per_method_stage'] == 147456
    assert set(draft['method_policy_bindings']) == set(budget.METHODS)
    assert set(draft['method_policy_bindings'].values()) == {draft['policy_id']}
    assert draft['preserved']['jobs_sha256'] == budget.content_id(plan['jobs'])
    assert draft['preserved']['mvr_training_sha256'] == budget.content_id(
        registration['config']['methods']['mvr_cache_online']['training'])
    assert budget.check(out) == result
    derived = json.loads((out / budget.CONFIG_FILENAME).read_text())
    assert derived.pop('calibration_budget') == draft['shared_policy']
    assert derived == registration['config']
    assert plan_path.read_bytes() == plan_before
    assert Path(record['path']).read_bytes() == registration_before
    assert not (tmp_path / 'calibration').exists()


def test_config_does_not_claim_resource_enforcement_or_launch_readiness(plan_path, tmp_path):
    out = tmp_path / 'configured'
    result = budget.prepare(plan_path, out)
    draft = json.loads((out / budget.FILENAME).read_text())
    policy = draft['shared_policy']
    assert result['ready_for_launch'] is False
    assert draft['accounting_rules']['trajectories_per_method'] == 36
    assert draft['launch_acceptance']['status'] == 'REQUIRES_ACCEPTANCE'
    assert draft['launch_acceptance']['cpu_gpu_ram_caps_verified'] is False
    assert policy['resources']['local_model_services_in_scope'] is True
    assert draft['accounting_rules']['methods_without_native_nn_training'].startswith('zero')
    assert set(draft['accounting_rules']['excluded_units']) >= {
        'requests', 'embedding calls', 'Bayesian gate fitting iterations', 'LLM/API calls'}
    assert 'continue cache/gate' in draft['accounting_rules']['exhaustion_rule']
    assert 'never replenishes' in draft['accounting_rules']['resume_rule']
    with pytest.raises(ValueError, match='execution_and_resource'):
        budget.check(out, require_ready=True)
    with pytest.raises(ValueError, match='not ready'):
        budget.prepare(plan_path, tmp_path / 'cannot-launch', require_ready=True)
    assert not (tmp_path / 'cannot-launch').exists()


@pytest.mark.parametrize('change', ['missing', 'duplicate', 'split', 'seed', 'parameters', 'order', 'output', 'method'])
def test_invalid_grid_rejected_even_with_new_plan_hash(plan_path, tmp_path, change):
    plan = json.loads(plan_path.read_text())
    if change == 'missing':
        plan['jobs'].pop()
    elif change == 'duplicate':
        plan['jobs'][1] = copy.deepcopy(plan['jobs'][0])
    elif change == 'split':
        plan['jobs'][0]['split'] = 'test'
    elif change == 'seed':
        plan['jobs'][0]['seed'] = 42
    elif change == 'parameters':
        plan['jobs'][0]['parameters']['capacity'] = 999
    elif change == 'order':
        plan['jobs'][0]['order_sha256'] = 'wrong'
    elif change == 'output':
        plan['jobs'][1]['output'] = plan['jobs'][0]['output']
    else:
        plan['active_methods'].remove('gencache')
    rehash(plan, 'plan_id')
    write(plan_path, plan)
    with pytest.raises(ValueError):
        budget.prepare(plan_path, tmp_path / 'draft')
    assert not (tmp_path / 'draft').exists()


def test_no_overwrite_and_checks_are_read_only(plan_path, tmp_path):
    out = tmp_path / 'draft'
    budget.prepare(plan_path, out)
    before = (out / budget.FILENAME).read_bytes()
    with pytest.raises(FileExistsError):
        budget.prepare(plan_path, out)
    with pytest.raises(ValueError, match='new_frozen_registration_required'):
        budget.check(out, require_ready=True)
    assert (out / budget.FILENAME).read_bytes() == before
    empty = tmp_path / 'existing-empty'
    empty.mkdir()
    with pytest.raises(FileExistsError):
        budget.prepare(plan_path, empty)


@pytest.mark.parametrize('target', ['plan', 'registration', 'binding', 'acceptance', 'derived_config'])
def test_changes_cannot_silently_bypass_bound_draft(plan_path, tmp_path, target):
    out = tmp_path / 'draft'
    budget.prepare(plan_path, out)
    draft_path = out / budget.FILENAME
    draft = json.loads(draft_path.read_text())
    if target == 'plan':
        plan = json.loads(plan_path.read_text())
        plan['jobs'].reverse()
        rehash(plan, 'plan_id')
        write(plan_path, plan)
    elif target == 'registration':
        path = Path(draft['registration']['path'])
        reg = json.loads(path.read_text())
        reg['config']['methods']['mvr_cache_online']['training']['max_optimizer_steps_per_update'] = 128
        rehash(reg, 'registration_id')
        write(path, reg)
    elif target == 'derived_config':
        path = out / budget.CONFIG_FILENAME
        config = json.loads(path.read_text())
        config['calibration_budget']['max_optimizer_steps_per_trajectory'] = 8192
        write(path, config)
    else:
        if target == 'binding':
            draft['method_policy_bindings']['mvr_cache_online'] = 'different-policy'
        else:
            draft['launch_acceptance']['status'] = 'ACCEPTED'
            draft['ready_for_launch'] = True
        rehash(draft, 'revision_id')
        write(draft_path, draft)
    with pytest.raises(ValueError):
        budget.check(out)


def test_cli_prepare_check_and_ready_rejection(plan_path, tmp_path, capsys):
    out = tmp_path / 'cli-draft'
    assert budget.main(['--plan', str(plan_path), '--output', str(out)]) == 0
    assert json.loads(capsys.readouterr().out)['status'] == 'CONFIGURED_NOT_STARTED'
    assert budget.main(['--check', '--output', str(out)]) == 0
    assert json.loads(capsys.readouterr().out)['verified_configuration'] is True
    with pytest.raises(SystemExit) as exc:
        budget.main(['--check', '--output', str(out), '--require-ready'])
    assert exc.value.code == 2
    assert 'new_frozen_registration_required' in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        budget.main(['--check', '--output', str(out), '--hours', '4'])
    assert exc.value.code == 2
