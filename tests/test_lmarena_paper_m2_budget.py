"""M2 must verify closed budget evidence instead of accepting readiness flags."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from benchmarks.lmarena_paper.calibration_budget import default_budget, resolve_training
from benchmarks.lmarena_paper.contracts import content_id
from benchmarks.lmarena_paper.freeze import record, sha256
from benchmarks.lmarena_paper.step_budget import StepBudget
from benchmarks.lmarena_stream.checkpoint import atomic_json
from scripts.run_attrsc_m2_engineering import runtime_config
from scripts.verify_attrsc_m2_acceptance import METHODS, bound_run, calibration_budget_acceptance, verify_resources
from scripts.run_attrsc_budgeted_calibration_campaign import validate_acceptance


def fixture(tmp_path, method='mvr_cache_online'):
    config = json.loads((Path(__file__).resolve().parents[1] / 'configs/attrsc_lmarena_paper_runtime_v1.json').read_text())
    config['calibration_budget'] = default_budget()
    parameters = config['methods'][method]['parameters']
    reg = {'registration_id': 'fixture-registration', 'implementation_sha256': 'fixture-source',
           'dataset_manifest_sha256': 'fixture-data', 'protocol_id': 'attrsc_lmarena_paper_ai_audit_v2',
           'config': config, 'configurations': {method: {'fixture': parameters}}}
    manifest = {k: reg[k] for k in ('registration_id', 'implementation_sha256', 'dataset_manifest_sha256', 'protocol_id')}
    manifest.update(method=method, parameters=parameters, seed=142, split='calibration', purpose='pilot',
                    evaluation_reference='ai_terra', calibration_budget=config['calibration_budget'],
                    training=resolve_training(config, method, 'calibration'))
    manifest['binding'] = content_id(manifest)
    atomic_json(tmp_path / 'run_manifest.json', manifest)
    ledger = StepBudget(tmp_path / 'optimizer-step-budget.json', manifest['binding'], 4096)
    if method == 'mvr_cache_online':
        ledger.settle(ledger.reserve(128), 2)
    result = {'binding': manifest['binding'], 'accounting_complete': True,
              'physical_llm_usage': {'calls': 0, 'input_tokens': 0, 'output_tokens': 0, 'unknown_calls': 0},
              'calibration_step_budget': {**ledger.summary(), 'unit': 'native_nn_optimizer_step',
                  'training_applicable': method == 'mvr_cache_online', 'max_optimizer_steps_per_update': 128},
              'diagnostics': {
                  'training_updates': [{'optimizer_steps': 2, 'optimizer_step_limit': 128}],
                  'optimizer_steps_total': 2, 'max_optimizer_steps_per_update': 128,
                  'max_optimizer_steps_per_trajectory': 4096}}
    atomic_json(tmp_path / 'result.json', result)
    return reg, manifest, result


def rewrite_ledger(path, change):
    data = json.loads(path.read_text())
    change(data['payload'])
    data['sha256'] = hashlib.sha256(json.dumps(data['payload'], sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    atomic_json(path, data)


def test_matching_new_budget_evidence_is_read_only_and_accepted(tmp_path):
    reg, manifest, result = fixture(tmp_path)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert bound_run(tmp_path, reg, 'mvr_cache_online') == (manifest, result)
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}


@pytest.mark.parametrize('change', ['missing_budget', 'uncapped_training', 'unknown_work', 'too_large_update',
                                  'summary', 'unit', 'applicable', 'summary_cap',
                                  'missing_ledger', 'source', 'parameters', 'test_split'])
def test_old_or_incomplete_evidence_cannot_authorize_budget_calibration(tmp_path, change):
    reg, manifest, result = fixture(tmp_path)
    if change == 'missing_budget':
        manifest.pop('calibration_budget')
    elif change == 'uncapped_training':
        manifest['training']['max_optimizer_steps_per_update'] = 2000
    elif change in {'unknown_work', 'too_large_update'}:
        def mutate(payload):
            item = next(iter(payload['reservations'].values()))
            if change == 'unknown_work':
                item.update(status='recovered_unknown', actual_steps=None)
            else:
                item['reserved_steps'] = 129
        rewrite_ledger(tmp_path / 'optimizer-step-budget.json', mutate)
    elif change == 'summary':
        result['calibration_step_budget']['known_actual_steps'] = 0
    elif change == 'unit':
        result['calibration_step_budget']['unit'] = 'bayesian_iterations'
    elif change == 'applicable':
        result['calibration_step_budget']['training_applicable'] = False
    elif change == 'summary_cap':
        result['calibration_step_budget']['max_optimizer_steps_per_update'] = 2000
    elif change == 'missing_ledger':
        (tmp_path / 'optimizer-step-budget.json').unlink()
    elif change == 'source':
        manifest['implementation_sha256'] = 'old-source'
    elif change == 'parameters':
        manifest['parameters'] = {**manifest['parameters'], 'capacity': 2000}
    elif change == 'test_split':
        manifest['split'] = 'test'
    manifest['binding'] = content_id({k: v for k, v in manifest.items() if k != 'binding'})
    result['binding'] = manifest['binding']
    atomic_json(tmp_path / 'run_manifest.json', manifest)
    atomic_json(tmp_path / 'result.json', result)
    with pytest.raises((ValueError, FileNotFoundError)):
        bound_run(tmp_path, reg, 'mvr_cache_online')


def test_non_neural_method_cannot_bill_bayesian_iterations_as_nn_steps(tmp_path):
    reg, _, result = fixture(tmp_path, method='vcache')
    bound_run(tmp_path, reg, 'vcache')
    ledger = StepBudget(tmp_path / 'optimizer-step-budget.json', result['binding'], 4096)
    ledger.settle(ledger.reserve(10), 10)
    result['calibration_step_budget'].update(ledger.summary())
    atomic_json(tmp_path / 'result.json', result)
    with pytest.raises(ValueError, match='non-neural'):
        bound_run(tmp_path, reg, 'vcache')


def resource_fixture(tmp_path):
    reg, _, _ = fixture(tmp_path)
    raw = tmp_path / 'host-observation.json'
    atomic_json(raw, {'fixture': 'not real resource evidence'})
    receipt = {'status': 'VERIFIED', 'policy_id': content_id(reg['config']['calibration_budget']),
               'registration_id': reg['registration_id'], 'implementation_sha256': reg['implementation_sha256'],
               'resources': reg['config']['calibration_budget']['resources'],
               'local_model_services_in_scope': True,
               'enforcement_kind': 'single_host_physical_capacity_and_serial_trajectory_lock',
               'numerical_threads': 1, 'other_experiment_gpu_workers': [],
               'physical': {'gpu_uuid': 'fixture-gpu', 'gpu_count': 1, 'gpu_memory_mib': 32510,
                            'gpu_model': 'Tesla V100-SXM2-32GB', 'cpu_affinity': list(range(8)),
                            'ram_total_bytes': 38 * 1024**3, 'swap_total_bytes': 0},
               'serial_trajectory_lock': {'path': str(tmp_path / 'calibration-supervisor.lock'),
                                          'exclusive_nonblocking_acquired': True, 'held_during_sampling': True},
               'evidence': [record(raw)]}
    target = tmp_path / 'resource-acceptance.json'
    atomic_json(target, receipt)
    stages = {'m2_resource_acceptance': str(target)}
    return reg, stages, receipt, target


def test_resource_receipt_matches_policy_host_and_held_serial_lock(tmp_path):
    reg, stages, receipt, target = resource_fixture(tmp_path)
    assert verify_resources(tmp_path, stages, reg) == [record(target), *receipt['evidence']]


def test_runtime_shaped_budget_evidence_passes_verifier_and_controller(tmp_path):
    reg, stages, receipt, target = resource_fixture(tmp_path)
    # Exercise the actual runtime-shaped result (ledger summary plus metadata).
    bound_run(tmp_path, reg, 'mvr_cache_online')
    receipt['physical']['gpu_memory_mib'] = 32768
    atomic_json(target, receipt)
    evidence = verify_resources(tmp_path, stages, reg)
    methods = {m: {'status': 'ACCEPTED', 'runtime_environment_id': 'fixture-runtime',
                  'checks': dict.fromkeys(('semantics', 'billing', 'recovery', 'calibration_step_budget',
                                          'shared_calibration_resources', 'cuda', 'training', 'reindex'), True),
                  'evidence': evidence} for m in METHODS}
    checks = dict.fromkeys(('source_and_registration', 'semantic_regressions_and_native_gpu',
        'terra_raw_evidence_usage_and_resume', 'eight_live_runs_and_gencache_construction',
        'actual_cortex_krites_verification', 'storage_and_lossless_recovery'), {'status': 'VERIFIED'})
    checks['complete_fullflow_unicode_exports_resources'] = {'status': 'VERIFIED', 'detail': {
        'events': 8542, 'artifacts': dict.fromkeys(('trace.jsonl', 'answers.parquet', 'resources.jsonl'), {})}}
    accepted = {'status': 'ACCEPTED', 'acceptance_issued': True,
                'registration_id': reg['registration_id'], 'implementation_sha256': reg['implementation_sha256'],
                'checks': checks, 'methods': methods, 'common_evidence': evidence,
                'calibration_budget': calibration_budget_acceptance(reg, methods, evidence)}
    assert accepted['calibration_budget']['resource_evidence'] == [record(target)]
    accepted['acceptance_id'] = content_id(accepted)
    path = tmp_path / 'm2-acceptance.json'
    atomic_json(path, accepted)
    assert validate_acceptance(path, {'budget_policy_id': content_id(reg['config']['calibration_budget'])}, reg) == accepted


@pytest.mark.parametrize('change', ['bare_flag', 'source', 'resources', 'lock', 'occupied', 'gpu', 'hash'])
def test_resource_flags_or_mismatched_host_evidence_are_insufficient(tmp_path, change):
    reg, stages, receipt, target = resource_fixture(tmp_path)
    if change == 'bare_flag': receipt['evidence'] = []
    elif change == 'source': receipt['implementation_sha256'] = 'old-source'
    elif change == 'resources': receipt['resources'] = {**receipt['resources'], 'gpu_count': 2}
    elif change == 'lock': receipt['serial_trajectory_lock']['held_during_sampling'] = False
    elif change == 'occupied': receipt['other_experiment_gpu_workers'] = [123]
    elif change == 'gpu': receipt['physical']['gpu_memory_mib'] = 16000
    else: receipt['evidence'][0]['sha256'] = 'changed'
    atomic_json(target, receipt)
    with pytest.raises(ValueError):
        verify_resources(tmp_path, stages, reg)


def test_explicit_engineering_config_preserves_models_and_all_evaluation_fields(tmp_path):
    reg, _, _ = fixture(tmp_path)
    audit = tmp_path / 'pilot'
    (audit / 'audit').mkdir(parents=True)
    atomic_json(audit / 'audit/receipt.json', {'synthetic': True})
    config = deepcopy(reg['config'])
    config['protocol_id'] = reg['protocol_id']
    config['evaluation'] = {'evaluation_reference': 'ai_terra', 'audit_reference_kind': 'ai_terra',
                            'model': 'gpt-6.1-terra', 'reasoning_effort': 'high',
                            'pilot_receipt_path': str(audit / 'audit/receipt.json'),
                            'pilot_receipt_sha256': sha256(audit / 'audit/receipt.json'),
                            'retained_registered_setting': 'must not be removed'}
    target = tmp_path / 'explicit-config.json'
    atomic_json(target, config)
    assert runtime_config(audit, target) == config
    config['evaluation']['pilot_receipt_sha256'] = 'wrong'
    atomic_json(target, config)
    with pytest.raises(ValueError, match='verified Terra pilot'):
        runtime_config(audit, target)
