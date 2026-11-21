import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.lmarena_paper.contracts import content_id
from benchmarks.lmarena_paper.freeze import record, sha256
from benchmarks.lmarena_paper.selection import configurations
from benchmarks.lmarena_paper.step_budget import StepBudget
from scripts import run_attrsc_budgeted_calibration_campaign as campaign


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + '\n')


def rehash(value, key):
    value[key] = content_id({k: v for k, v in value.items() if k != key})


@pytest.fixture
def prepared(tmp_path):
    config = json.loads((campaign.ROOT / 'configs/attrsc_lmarena_paper_runtime_v1.json').read_text())
    config.pop('calibration_budget', None)
    config['protocol_id'] = 'attrsc_lmarena_paper_ai_audit_v2'
    config['evaluation'] = {'model': 'gpt-6.1-terra', 'reasoning_effort': 'high',
                            'evaluation_reference': 'ai_terra', 'audit_reference_kind': 'ai_terra'}
    for value in config['methods'].values():
        value['parameters']['capacity'] = 1000
    old = {'schema_version': 1, 'protocol_id': config['protocol_id'], 'config': config,
           'configurations': configurations(config), 'implementation_sha256': 'old-source',
           'dataset_manifest_sha256': 'same-data', 'orders': {f'{split}:{seed}': content_id([split, seed])
               for split, seeds in [('calibration', (142, 143, 144)), ('test', (42, 43, 44))] for seed in seeds}}
    rehash(old, 'registration_id')
    old_path = tmp_path / 'old-registration.json'
    write(old_path, old)
    parent = {'active_methods': list(campaign.METHODS), 'excluded_methods': [],
        'planned_trajectories': 288, 'registration': record(old_path),
        **{k: old[k] for k in ('registration_id', 'implementation_sha256', 'dataset_manifest_sha256')},
        'jobs': [{'method': m, 'config_id': cid, 'parameters': p, 'seed': seed,
                  'split': 'calibration', 'purpose': 'formal', 'interpreter': '/synthetic/python',
                  'order_sha256': old['orders'][f'calibration:{seed}'],
                  'output': str(tmp_path / 'old-runs' / m / cid / f'seed-{seed}')}
                 for m, grid in old['configurations'].items() for cid, p in grid.items() for seed in (142, 143, 144)]}
    rehash(parent, 'plan_id')
    parent_path = tmp_path / 'parent-plan.json'
    write(parent_path, parent)
    source = tmp_path / 'engineering/frozen_src'
    code = source / 'benchmarks/runtime.py'
    code.parent.mkdir(parents=True)
    code.write_text('# synthetic frozen source\n')
    entrypoint = source / 'scripts/run_attrsc_lmarena_paper.py'
    entrypoint.parent.mkdir(parents=True)
    entrypoint.write_text('# synthetic worker entrypoint\n')
    collector = source / 'scripts/verify_attrsc_calibration_resources.py'
    collector.write_text('# synthetic collector path; hardware calls always mocked\n')
    source_manifest = source.parent / 'source-manifest.json'
    write(source_manifest, {'files': {'benchmarks/runtime.py': sha256(code),
                                    'scripts/run_attrsc_lmarena_paper.py': sha256(entrypoint)},
                            'data_directory': 'synthetic-bundle'})
    manifest = campaign.read(source_manifest)
    manifest['files']['scripts/verify_attrsc_calibration_resources.py'] = sha256(collector)
    write(source_manifest, manifest)
    reg = copy.deepcopy(old)
    reg['config']['calibration_budget'] = campaign.default_budget()
    reg['implementation_sha256'] = content_id({'benchmarks/runtime.py': sha256(code)})
    rehash(reg, 'registration_id')
    reg_path = source.parent / 'registration.json'
    write(reg_path, reg)
    jobs = copy.deepcopy(parent['jobs'])
    run_root = tmp_path / 'new-runs'
    for job in jobs:
        job['output'] = str(run_root / job['method'] / job['config_id'] / f'seed-{job["seed"]}')
    queue = {'registration_candidate': str(reg_path),
        **{k: reg[k] for k in ('registration_id', 'implementation_sha256', 'dataset_manifest_sha256')},
        'parent_plan': {**record(parent_path), 'plan_id': parent['plan_id']},
        'frozen_source': str(source), 'frozen_source_manifest_sha256': sha256(source_manifest),
        'budget_policy_id': content_id(campaign.default_budget()), 'run_root': str(run_root), 'jobs': jobs}
    rehash(queue, 'queue_id')
    queue_path = tmp_path / 'queue.json'
    write(queue_path, queue)
    raw = tmp_path / 'raw-evidence.json'
    write(raw, {'synthetic': True})
    resource = {'status': 'VERIFIED', 'registration_id': reg['registration_id'],
        'implementation_sha256': reg['implementation_sha256'], 'policy_id': queue['budget_policy_id'],
        'resources': campaign.default_budget()['resources'], 'local_model_services_in_scope': True,
        'enforcement_kind': 'single_host_physical_capacity_and_serial_trajectory_lock',
        'physical': {'gpu_uuid': 'synthetic-GPU', 'gpu_count': 1, 'gpu_memory_mib': 32768,
                     'gpu_model': 'Tesla V100', 'cpu_affinity': list(range(8)),
                     'ram_total_bytes': 38 * 1024**3, 'swap_total_bytes': 0},
        'numerical_threads': 1, 'other_experiment_gpu_workers': [], 'evidence': [record(raw)]}
    resource_path = tmp_path / 'resource-acceptance.json'
    write(resource_path, resource)
    global_checks = ['source_and_registration', 'semantic_regressions_and_native_gpu',
        'terra_raw_evidence_usage_and_resume', 'eight_live_runs_and_gencache_construction',
        'actual_cortex_krites_verification', 'complete_fullflow_unicode_exports_resources',
        'storage_and_lossless_recovery']
    acceptance = {'status': 'ACCEPTED', 'acceptance_issued': True, 'registration_id': reg['registration_id'],
        'implementation_sha256': reg['implementation_sha256'], 'checks': {
            name: {'status': 'VERIFIED'} for name in global_checks}, 'common_evidence': [record(raw)],
        'methods': {m: {'status': 'ACCEPTED', 'runtime_environment_id': content_id({'synthetic': True}),
            'checks': dict.fromkeys(['semantics', 'billing', 'recovery', 'calibration_step_budget',
                                    'shared_calibration_resources', 'cuda', 'training', 'reindex'], True),
            'evidence': [record(raw)]} for m in campaign.METHODS},
        'calibration_budget': {'policy_id': queue['budget_policy_id'],
            'checks': {'step_budget': True, 'shared_resources': True}, 'resource_evidence': [record(resource_path)]}}
    acceptance['checks']['complete_fullflow_unicode_exports_resources']['detail'] = {
        'events': 8542, 'artifacts': dict.fromkeys(['trace.jsonl', 'answers.parquet', 'resources.jsonl'], 'synthetic')}
    rehash(acceptance, 'acceptance_id')
    accept_path = tmp_path / 'acceptance.json'
    write(accept_path, acceptance)
    args = SimpleNamespace(root=tmp_path, queue=queue_path, acceptance=accept_path,
                           output=tmp_path / 'controller', validate_only=True)
    return args, queue, reg, acceptance


def test_valid_new_queue_and_readonly_validation(prepared):
    args, queue, reg, acceptance = prepared
    before = args.acceptance.read_bytes()
    assert campaign.validate_queue(args.root, queue)[0] == reg
    assert campaign.validate_acceptance(args.acceptance, queue, reg) == acceptance
    assert campaign.run(args)['jobs'] == 288
    assert not args.output.exists()
    assert not Path(queue['run_root']).exists()
    assert args.acceptance.read_bytes() == before


@pytest.mark.parametrize('change', ['missing', 'reorder', 'duplicate', 'old_output', 'outside', 'test_split',
                                  'parameters', 'interpreter', 'policy', 'registration', 'source'])
def test_queue_rejects_changed_scope_and_identity(prepared, change):
    args, queue, reg, _ = prepared
    if change == 'missing': queue['jobs'].pop()
    elif change == 'reorder': queue['jobs'].reverse()
    elif change == 'duplicate': queue['jobs'][1] = copy.deepcopy(queue['jobs'][0])
    elif change == 'old_output': queue['jobs'][0]['output'] = campaign.read(queue['parent_plan']['path'])['jobs'][0]['output']
    elif change == 'outside': queue['run_root'] = '/tmp/outside-campaign'
    elif change == 'test_split': queue['jobs'][0]['split'] = 'test'
    elif change == 'parameters': queue['jobs'][0]['parameters']['capacity'] = 1
    elif change == 'interpreter': queue['jobs'][0]['interpreter'] = '/other/python'
    elif change == 'policy': queue['budget_policy_id'] = 'different'
    elif change == 'registration': queue['registration_id'] = 'old'
    elif change == 'source': (Path(queue['frozen_source']) / 'benchmarks/runtime.py').write_text('changed')
    rehash(queue, 'queue_id')
    with pytest.raises(ValueError): campaign.validate_queue(args.root, queue)


@pytest.mark.parametrize('change', ['old_reg', 'missing_budget', 'missing_method', 'method_check',
                                  'global_check', 'fullflow_partial', 'raw_evidence'])
def test_acceptance_cannot_reuse_old_or_incomplete_evidence(prepared, change):
    args, queue, reg, acceptance = prepared
    if change == 'old_reg': acceptance['registration_id'] = 'old'
    elif change == 'missing_budget': del acceptance['calibration_budget']
    elif change == 'missing_method': del acceptance['methods']['mvr_cache_online']
    elif change == 'method_check': acceptance['methods']['cortex']['checks']['shared_calibration_resources'] = False
    elif change == 'global_check': acceptance['checks']['actual_cortex_krites_verification']['status'] = 'PENDING'
    elif change == 'fullflow_partial': acceptance['checks']['complete_fullflow_unicode_exports_resources']['detail']['events'] = 100
    else: Path(acceptance['common_evidence'][0]['path']).write_text('changed')
    rehash(acceptance, 'acceptance_id')
    write(args.acceptance, acceptance)
    with pytest.raises(ValueError): campaign.validate_acceptance(args.acceptance, queue, reg)


@pytest.mark.parametrize('change', ['gpu', 'cpu', 'ram', 'swap', 'workers', 'threads', 'services', 'raw', 'kind'])
def test_real_shared_resource_receipt_is_required(prepared, change):
    args, queue, reg, acceptance = prepared
    path = Path(acceptance['calibration_budget']['resource_evidence'][0]['path'])
    value = campaign.read(path)
    if change == 'gpu': value['physical']['gpu_memory_mib'] = 16384
    elif change == 'cpu': value['physical']['cpu_affinity'] = [0, 1]
    elif change == 'ram': value['physical']['ram_total_bytes'] = 8 * 1024**3
    elif change == 'swap': value['physical']['swap_total_bytes'] = 1024
    elif change == 'workers': value['other_experiment_gpu_workers'] = [123]
    elif change == 'threads': value['numerical_threads'] = 8
    elif change == 'services': value['local_model_services_in_scope'] = False
    elif change == 'raw': value['evidence'] = []
    else: value['enforcement_kind'] = 'sampled_RSS'
    write(path, value)
    acceptance['calibration_budget']['resource_evidence'] = [record(path)]
    rehash(acceptance, 'acceptance_id')
    write(args.acceptance, acceptance)
    with pytest.raises(ValueError): campaign.validate_acceptance(args.acceptance, queue, reg)


def make_run(prepared, *, method='mvr_cache_online', status='INTERRUPTED', steps=128):
    _, queue, reg, acceptance = prepared
    job = next(j for j in queue['jobs'] if j['method'] == method)
    path = Path(job['output'])
    path.mkdir(parents=True)
    manifest = {'purpose': 'formal', 'split': 'calibration', 'method': method, 'seed': job['seed'],
        'parameters': job['parameters'], 'order_sha256': job['order_sha256'],
        **{k: reg[k] for k in ('registration_id', 'implementation_sha256', 'dataset_manifest_sha256', 'protocol_id')},
        'evaluation_reference': 'ai_terra', 'expected_requests': 8542, 'runtime_environment': {'synthetic': True},
        'calibration_budget': reg['config']['calibration_budget'],
        'training': campaign.resolve_training(reg['config'], method, 'calibration')}
    rehash(manifest, 'binding')
    write(path / 'run_manifest.json', manifest)
    ledger = StepBudget(path / 'optimizer-step-budget.json', manifest['binding'], 4096)
    if steps:
        token = ledger.reserve(128)
        ledger.settle(token, steps)
    summary = {**ledger.summary(), 'unit': 'native_nn_optimizer_step',
               'training_applicable': method == 'mvr_cache_online', 'max_optimizer_steps_per_update': 128}
    result = {'binding': manifest['binding'], 'status': status, 'unmeasured_interruption': False,
        'failed_work': [{'reason': 'known measured failure'}] if status == 'INCOMPLETE' else [],
        'calibration_step_budget': summary,
        'physical_llm_usage': {'calls': 0, 'input_tokens': 0, 'output_tokens': 0, 'unknown_calls': 0}}
    write(path / 'result.json', result)
    write(path / 'checkpoints/current.json', {'synthetic': True})
    return job, ledger, manifest, result


def test_known_failed_resume_keeps_same_physical_spend(prepared):
    _, _, reg, acceptance = prepared
    job, ledger, _, _ = make_run(prepared, status='INCOMPLETE')
    path = Path(job['output']) / 'optimizer-step-budget.json'
    before = path.read_bytes()
    campaign.resume_allowed(job, reg, acceptance)
    assert path.read_bytes() == before
    assert ledger.remaining == 3968


@pytest.mark.parametrize('change', ['lost_ledger', 'unknown_reserved', 'running', 'unmeasured', 'missing_checkpoint',
                                  'missing_failed_costs', 'ledger_changed', 'test_training'])
def test_uncertain_resume_cannot_reset_or_refund_budget(prepared, change):
    _, _, reg, acceptance = prepared
    job, ledger, manifest, result = make_run(prepared, status='INCOMPLETE')
    path = Path(job['output'])
    if change == 'lost_ledger': (path / 'optimizer-step-budget.json').unlink()
    elif change == 'unknown_reserved': ledger.reserve(128)
    elif change == 'running': result['status'] = 'RUNNING'
    elif change == 'unmeasured': result['unmeasured_interruption'] = True
    elif change == 'missing_checkpoint': (path / 'checkpoints/current.json').unlink()
    elif change == 'missing_failed_costs': result['failed_work'] = []
    elif change == 'ledger_changed': result['calibration_step_budget']['charged_steps'] = 0
    else:
        manifest['training']['max_optimizer_steps_per_update'] = 2000
        rehash(manifest, 'binding')
        write(path / 'run_manifest.json', manifest)
        result['binding'] = manifest['binding']
    write(path / 'result.json', result)
    with pytest.raises((ValueError, FileNotFoundError)):
        campaign.resume_allowed(job, reg, acceptance)


def test_non_neural_cannot_claim_nn_steps(prepared):
    _, _, reg, acceptance = prepared
    job, _, _, _ = make_run(prepared, method='gptcache', steps=128)
    with pytest.raises(ValueError, match='non-neural'):
        campaign.validate_run_identity(job, reg, acceptance)


@pytest.mark.parametrize('count', [100, 8541, 8542])
def test_complete_result_requires_full_actual_trace(prepared, monkeypatch, count):
    _, _, reg, acceptance = prepared
    job, _, manifest, _ = make_run(prepared, status='COMPLETE')
    monkeypatch.setattr(campaign, 'base_completed_job', lambda *a: {'events': 8542})
    path = Path(job['output']) / 'trace.jsonl'
    with path.open('w') as stream:
        for i in range(count):
            stream.write(json.dumps({'position': i, 'event_id': f'{manifest["binding"]}:{i}', 'costs': []}) + '\n')
    if count == 8542:
        assert campaign.completed_job(job, reg, acceptance)['events'] == 8542
    else:
        with pytest.raises(ValueError, match='partial trace'):
            campaign.completed_job(job, reg, acceptance)


def test_lossless_archive_and_restore_keep_physical_ledger(prepared, tmp_path, monkeypatch):
    from scripts.archive_attrsc_paper_run import restore
    job, ledger, _, result = make_run(prepared, status='COMPLETE')
    path = Path(job['output'])
    result['accounting_complete'] = True
    write(path / 'result.json', result)
    (path / 'worker.lock').touch()
    monkeypatch.setattr(campaign.shutil, 'disk_usage', lambda p: SimpleNamespace(free=10**15))
    archive = tmp_path / 'archive/run.tar.zst'
    campaign.archive_job(job, archive)
    assert not (path / 'checkpoints').exists()
    assert (path / 'optimizer-step-budget.json').exists()
    receipt = campaign.read(str(archive) + '.json')
    destination = tmp_path / 'restored'
    restore(archive, receipt, destination)
    restored = StepBudget(destination / 'optimizer-step-budget.json', result['binding'], 4096)
    assert restored.summary() == ledger.summary()


def test_initial_launch_refuses_old_prefix_before_spawning(prepared, monkeypatch):
    args, queue, _, _ = prepared
    args.validate_only = False
    Path(queue['jobs'][0]['output']).mkdir(parents=True)
    monkeypatch.setattr(campaign, 'measured_child', lambda *a: pytest.fail('must not launch'))
    with pytest.raises(ValueError, match='fresh output'):
        campaign.run(args)


def test_unbound_worker_entrypoint_is_rejected(prepared):
    args, queue, _, _ = prepared
    manifest_path = Path(queue['frozen_source']).parent / 'source-manifest.json'
    manifest = campaign.read(manifest_path)
    del manifest['files']['scripts/run_attrsc_lmarena_paper.py']
    write(manifest_path, manifest)
    queue['frozen_source_manifest_sha256'] = sha256(manifest_path)
    rehash(queue, 'queue_id')
    with pytest.raises(ValueError, match='worker entrypoint'):
        campaign.validate_queue(args.root, queue)


def test_serial_loop_preserves_order_and_never_labels_raw_as_audited(prepared, monkeypatch):
    args, queue, _, _ = prepared
    args.validate_only = False
    monkeypatch.setattr(campaign, 'worker_environment', lambda q: {})
    monkeypatch.setattr(campaign.shutil, 'disk_usage', lambda p: SimpleNamespace(free=10**15))
    samples = mock_resources(prepared, monkeypatch)
    calls = []
    def worker(command, env, diagnostics, stage):
        output = Path(command[command.index('--output') + 1])
        assert not output.exists()
        output.mkdir(parents=True)
        write(output / 'result.json', {'status': 'COMPLETE'})
        calls.append(str(output))
        observed = {'exit_code': 0, 'command': command}
        write(diagnostics / f'{stage}-receipt.json', observed)
        return observed
    monkeypatch.setattr(campaign, 'measured_child', worker)
    monkeypatch.setattr(campaign, 'completed_job', lambda *a: {'optimizer_step_ledger': {'sha256': 'synthetic'}})
    def archive(job, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'synthetic archive')
        receipt = {'files': {'optimizer-step-budget.json': {'sha256': 'synthetic'}}}
        rehash(receipt, 'receipt_id')
        write(Path(str(path) + '.json'), receipt)
        return {'archive_sha256': sha256(path)}
    monkeypatch.setattr(campaign, 'archive_job', archive)
    result = campaign.run(args)
    assert calls == [j['output'] for j in queue['jobs']]
    assert result['status'] == 'RAW_CALIBRATION_COMPLETE'
    assert result['audit_and_selection_complete'] is False
    assert result['completed_trajectories'] == 288
    assert len(samples) == 288
    current = campaign.read(args.output / 'current-job.json')
    assert all(current[k] == queue['jobs'][-1][k] for k in queue['jobs'][-1])
    assert not (args.root / 'status.json').exists()
    assert campaign.run(args)['completed_trajectories'] == 288
    assert len(calls) == 288
    assert len(samples) == 288


def mock_resources(prepared, monkeypatch, *, status='VERIFIED', gpu='synthetic-GPU'):
    args, queue, reg, _ = prepared
    samples = []
    monkeypatch.setattr(campaign.resource_checks, '__file__',
                        str(Path(queue['frozen_source']) / 'scripts/verify_attrsc_calibration_resources.py'))
    def collect(registration, output, evidence_dir, root, *, held_lock):
        assert Path(registration) == Path(queue['registration_candidate'])
        assert held_lock is not None and not held_lock.closed
        assert Path(held_lock.name).resolve() == args.root / 'calibration-supervisor.lock'
        samples.append(output)
        raw = evidence_dir / 'synthetic-raw.json'
        write(raw, {'synthetic': True, 'sample': len(samples)})
        receipt = {'status': status, 'registration_id': reg['registration_id'],
            'implementation_sha256': reg['implementation_sha256'], 'policy_id': queue['budget_policy_id'],
            'resources': campaign.default_budget()['resources'], 'physical': {'gpu_uuid': gpu},
            'evidence': [record(raw)]}
        rehash(receipt, 'receipt_id')
        write(output, receipt)
        return receipt
    monkeypatch.setattr(campaign.resource_checks, 'collect', collect)
    return samples


@pytest.mark.parametrize('status,gpu', [('FAILED', 'synthetic-GPU'), ('VERIFIED', 'changed-GPU')])
def test_live_preflight_failure_stops_before_any_worker(prepared, monkeypatch, status, gpu):
    args, queue, _, _ = prepared
    args.validate_only = False
    monkeypatch.setattr(campaign, 'worker_environment', lambda q: {})
    monkeypatch.setattr(campaign.shutil, 'disk_usage', lambda p: SimpleNamespace(free=10**15))
    samples = mock_resources(prepared, monkeypatch, status=status, gpu=gpu)
    monkeypatch.setattr(campaign, 'measured_child', lambda *a: pytest.fail('worker must not launch'))
    with pytest.raises(ValueError, match='preflight failed|GPU differs'):
        campaign.run(args)
    assert len(samples) == 1
    assert campaign.read(args.output / 'status.json')['status'] == 'INCOMPLETE'
    assert not Path(queue['jobs'][0]['output']).exists()


def test_preflight_retry_uses_fresh_sample_without_worker_prefix(prepared, monkeypatch):
    args, queue, _, _ = prepared
    args.validate_only = False
    monkeypatch.setattr(campaign, 'worker_environment', lambda q: {})
    monkeypatch.setattr(campaign.shutil, 'disk_usage', lambda p: SimpleNamespace(free=10**15))
    first = mock_resources(prepared, monkeypatch, status='FAILED')
    with pytest.raises(ValueError, match='preflight failed'):
        campaign.run(args)
    prior = first[0].read_bytes()
    second = mock_resources(prepared, monkeypatch)
    def worker(command, env, diagnostics, stage):
        value = {'exit_code': 1, 'command': command}
        write(diagnostics / f'{stage}-receipt.json', value)
        return value
    monkeypatch.setattr(campaign, 'measured_child', worker)
    with pytest.raises(ValueError, match='worker failed'):
        campaign.run(args)
    assert first[0].name == 'attempt-0000-resources-acceptance.json'
    assert second[0].name == 'attempt-0001-resources-acceptance.json'
    assert first[0].read_bytes() == prior


def test_preflight_refuses_collector_outside_frozen_source(prepared, monkeypatch):
    args, queue, reg, acceptance = prepared
    monkeypatch.setattr(campaign.resource_checks, '__file__', '/unfrozen/collector.py')
    monkeypatch.setattr(campaign.resource_checks, 'collect', lambda *a, **k: pytest.fail('must not collect'))
    with (args.root / 'calibration-supervisor.lock').open('a') as lock:
        with pytest.raises(ValueError, match='registered frozen source'):
            campaign.preflight_resources(queue, reg, acceptance, args.root, lock,
                                         args.root / 'unused.json', args.root / 'unused-raw')


def test_unknown_worker_attempt_still_blocks_after_preflight_change(tmp_path):
    (tmp_path / 'attempt-0000.log').write_text('unreceipted worker output')
    write(tmp_path / 'attempt-0000-resources-acceptance.json', {'status': 'VERIFIED'})
    with pytest.raises(ValueError, match='unreceipted worker'):
        campaign.next_attempt(tmp_path)
