"""CPU/mock-only resource-proof checks; no real GPU, service, or model requests."""
from copy import deepcopy
import fcntl
import json
from pathlib import Path

import pytest

from scripts import verify_attrsc_calibration_resources as resources


@pytest.fixture
def specimen(tmp_path, monkeypatch):
    config = json.loads((Path(__file__).resolve().parents[1] / 'configs/attrsc_lmarena_paper_runtime_v1.json').read_text())
    from benchmarks.lmarena_paper.selection import configurations
    reg = {'schema_version': 1, 'protocol_id': config['protocol_id'], 'config': config,
           'configurations': configurations(config), 'implementation_sha256': 'fixture-code',
           'dataset_manifest_sha256': 'fixture-data', 'orders': {}}
    reg['registration_id'] = resources.content_id(reg)
    path = tmp_path / 'registration.json'
    path.write_text(json.dumps(reg))
    monkeypatch.setattr(resources, 'implementation_identity', lambda: 'fixture-code')
    host = {'hostname': 'fixture-host', 'boot_id': 'fixture-boot', 'cpu_count': 8,
            'cpu_affinity': list(range(8)), 'ram_total_bytes': 38 * 1024**3, 'swap_total_bytes': 0,
            'numerical_thread_environment': dict.fromkeys(resources.THREAD_VARIABLES, '1'),
            'listeners': {str(p): [{'pid': p, 'address': '127.0.0.1'}] for p in resources.PORTS},
            'processes': [{'pid': p, 'ppid': 1} for p in resources.PORTS] + [{'pid': 7000, 'ppid': 6388}],
            'service_processes': [{'pid': p, 'ppid': 1, 'uid': 0, 'exe': '/usr/local/bin/ollama',
                'cmdline': ['ollama', 'serve'], 'cpu_affinity': list(range(8)), 'num_threads': 16}
                for p in resources.PORTS] + [{'pid': 7000, 'ppid': 6388, 'uid': 0, 'exe': '/usr/local/bin/ollama',
                'cmdline': ['ollama', 'runner'], 'cpu_affinity': list(range(8)), 'num_threads': 16}]}
    gpu = {'returncode': 0, 'stdout': '0, GPU-fixture, Tesla V100-SXM2-32GB, 32768\n', 'stderr': ''}
    workers = {'returncode': 0, 'stdout': '7000, GPU-fixture, ollama, 4000\n', 'stderr': ''}
    services = {}
    for port in resources.PORTS:
        model = ({'name': config['online_model']['model'], 'digest': config['online_model']['digest']} if port == 6388
                 else {'name': 'qwen3-embedding:8b', 'digest': resources.FEEDBACK_DIGEST} if port == 6389
                 else {'name': 'llama3.1:8b', 'digest': 'secondary-fixture'})
        for endpoint in ('version', 'tags', 'ps'):
            body = {'version': 'fixture'} if endpoint == 'version' else {'models': [model]}
            services[f'{port}/{endpoint}'] = {'url': f'http://127.0.0.1:{port}/api/{endpoint}',
                                             'status': 200, 'method': 'GET', 'body': json.dumps(body)}
    calls = []
    monkeypatch.setattr(resources, '_host_snapshot', lambda: deepcopy(host))
    monkeypatch.setattr(resources, '_command', lambda argv: deepcopy(workers if 'compute-apps' in argv[1] else gpu))

    def metadata(port, endpoint):
        calls.append((port, endpoint))
        return deepcopy(services[f'{port}/{endpoint}'])

    monkeypatch.setattr(resources, '_get_metadata', metadata)
    return {'path': path, 'root': tmp_path, 'reg': reg, 'host': host, 'gpu': gpu,
            'workers': workers, 'services': services, 'calls': calls}


def collect(specimen):
    root = specimen['root']
    return resources.collect(specimen['path'], root / 'receipt.json', root / 'raw', root)


def test_real_receipt_shape_and_hashes_from_mock_sampling(specimen):
    receipt = collect(specimen)
    assert receipt['status'] == 'VERIFIED'
    assert receipt['policy_id'] == resources.content_id(specimen['reg']['config']['calibration_budget'])
    assert receipt['physical']['gpu_uuid'] == 'GPU-fixture'
    assert receipt['resources'] == specimen['reg']['config']['calibration_budget']['resources']
    assert receipt['other_experiment_gpu_workers'] == []
    assert receipt['numerical_threads'] == 1 and receipt['local_model_services_in_scope']
    assert receipt['serial_trajectory_lock']['path'] == str(specimen['root'] / 'calibration-supervisor.lock')
    assert receipt['inference_requests'] == 0
    assert len(specimen['calls']) == 9
    assert all(endpoint in {'version', 'tags', 'ps'} for _, endpoint in specimen['calls'])
    assert len(receipt['evidence']) == 14
    for item in receipt['evidence']:
        assert resources.record(Path(item['path'])) == item
    assert resources.content_id({k: v for k, v in receipt.items() if k != 'receipt_id'}) == receipt['receipt_id']


@pytest.mark.parametrize('field,value', [('cpu_count', 16), ('cpu_affinity', [0, 1]),
    ('ram_total_bytes', 64 * 1024**3), ('ram_total_bytes', 32 * 1024**3), ('swap_total_bytes', 1024)])
def test_wrong_physical_pool_fails_without_verified_status(specimen, field, value):
    specimen['host'][field] = value
    result = collect(specimen)
    assert result['status'] == 'FAILED' and result['error']
    assert 'physical' not in result


def test_other_gpu_worker_is_rejected_but_service_descendant_is_allowed(specimen):
    specimen['workers']['stdout'] += '9000, GPU-fixture, python, 2000\n'
    result = collect(specimen)
    assert result['status'] == 'FAILED' and 'other experiment GPU workers' in result['error']


@pytest.mark.parametrize('port,endpoint', [(6388, 'tags'), (6389, 'tags'), (6388, 'ps')])
def test_wrong_model_digest_and_loaded_model_fail(specimen, port, endpoint):
    name = 'qwen3.5:9b' if port == 6388 else 'qwen3-embedding:8b'
    specimen['services'][f'{port}/{endpoint}']['body'] = json.dumps({'models': [{'name': name, 'digest': 'wrong'}]})
    result = collect(specimen)
    assert result['status'] == 'FAILED'
    assert ('digest' if endpoint == 'tags' else 'loaded model') in result['error']


@pytest.mark.parametrize('inventory', ['0, GPU-fixture, Tesla V100, 16384\n',
    '0, GPU-fixture, A100, 32768\n', '0, GPU-fixture, Tesla V100, 32768\n1, GPU-second, Tesla V100, 32768\n'])
def test_wrong_gpu_inventory_is_rejected(specimen, inventory):
    specimen['gpu']['stdout'] = inventory
    assert collect(specimen)['status'] == 'FAILED'


def test_no_loaded_models_is_valid_and_does_not_trigger_inference(specimen):
    for port in resources.PORTS:
        specimen['services'][f'{port}/ps']['body'] = '{"models":[]}'
    specimen['workers']['stdout'] = ''
    assert collect(specimen)['status'] == 'VERIFIED'


def test_threads_check_client_environment_not_service_native_thread_count(specimen):
    specimen['host']['numerical_thread_environment']['OMP_NUM_THREADS'] = '16'
    result = collect(specimen)
    assert result['status'] == 'FAILED' and 'OMP/MKL/OPENBLAS' in result['error']


def test_service_requires_local_root_owned_ollama_and_same_affinity(specimen):
    specimen['host']['service_processes'][0]['uid'] = 1000
    assert collect(specimen)['status'] == 'FAILED'


def test_busy_serial_lock_prevents_sampling_and_signing(specimen):
    with (specimen['root'] / 'calibration-supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = collect(specimen)
    assert result['status'] == 'FAILED' and 'BlockingIOError' in result['error']
    assert specimen['calls'] == []
    assert not (specimen['root'] / 'raw/host-and-processes.json').exists()


def test_caller_owned_campaign_lock_is_verified_and_remains_held(specimen):
    root = specimen['root']
    lock_path = root / 'calibration-supervisor.lock'
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = resources.collect(specimen['path'], root / 'receipt.json', root / 'raw', root, held_lock=lock)
        assert result['status'] == 'VERIFIED'
        assert result['serial_trajectory_lock']['caller_owned']
        assert not lock.closed
        with lock_path.open('a') as competing:
            with pytest.raises(BlockingIOError):
                fcntl.flock(competing, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with lock_path.open('a') as acquired:
        fcntl.flock(acquired, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_caller_cannot_substitute_a_different_lock_file(specimen):
    root = specimen['root']
    (root / 'calibration-supervisor.lock').touch()
    with (root / 'other.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = resources.collect(specimen['path'], root / 'receipt.json', root / 'raw', root, held_lock=lock)
        assert result['status'] == 'FAILED' and 'campaign lock file' in result['error']
        assert not lock.closed
    assert specimen['calls'] == []
    assert not (root / 'raw/host-and-processes.json').exists()


def test_changed_registration_or_implementation_is_rejected_before_sampling(specimen, monkeypatch):
    monkeypatch.setattr(resources, 'implementation_identity', lambda: 'changed-code')
    result = collect(specimen)
    assert result['status'] == 'FAILED' and 'implementation' in result['error']
    assert specimen['calls'] == []


def test_failed_device_command_never_signs_verified_receipt(specimen):
    specimen['gpu'].update(returncode=1, stderr='device inaccessible')
    result = collect(specimen)
    assert result['status'] == 'FAILED' and 'nvidia-smi failed' in result['error']


def test_existing_receipt_and_evidence_are_not_overwritten(specimen):
    receipt = collect(specimen)
    original = (specimen['root'] / 'receipt.json').read_bytes()
    with pytest.raises(FileExistsError):
        collect(specimen)
    assert (specimen['root'] / 'receipt.json').read_bytes() == original
    assert receipt['status'] == 'VERIFIED'


def resident_namespace_fixture(specimen):
    specimen['workers']['stdout'] = '17000, GPU-fixture, [Not Found], 4000\n'
    specimen['host']['gpu_device_processes'] = [
        {'pid': 7000, 'ppid': 6388, 'create_time': 1234.5,
         'devices': ['/dev/nvidia-uvm', '/dev/nvidia0']}]
    for port in resources.PORTS:
        if port != 6388:
            specimen['services'][f'{port}/ps']['body'] = '{"models":[]}'
    body = json.loads(specimen['services']['6388/ps']['body'])
    body['models'][0]['size_vram'] = 4000 * 1024**2
    specimen['services']['6388/ps']['body'] = json.dumps(body)


def test_host_pids_are_verified_by_complete_stable_resident_cuda_inventory(specimen):
    resident_namespace_fixture(specimen)
    result = collect(specimen)
    assert result['status'] == 'VERIFIED', result.get('error')
    proof = result['physical']['gpu_process_ownership']
    assert proof['mode'] == 'stable_loaded_service_inventory'
    assert proof['driver_pids'] == [17000]
    assert proof['resident_services'][0]['local_pid'] == 7000
    assert len(specimen['calls']) == 18
    assert (specimen['root'] / 'raw/gpu-ownership-confirmation.json').is_file()


@pytest.mark.parametrize('fault', ['extra_driver', 'extra_local', 'missing_devices',
    'cpu_model', 'no_models', 'not_runner', 'missing_uvm', 'duplicate_driver'])
def test_namespace_fallback_rejects_external_or_unproven_compute(specimen, fault):
    resident_namespace_fixture(specimen)
    if fault == 'extra_driver':
        specimen['workers']['stdout'] += '19000, GPU-fixture, [Not Found], 2000\n'
    elif fault == 'extra_local':
        specimen['host']['gpu_device_processes'].append(
            {'pid': 9000, 'ppid': 1, 'create_time': 1234, 'devices': ['/dev/nvidia0']})
    elif fault == 'missing_devices':
        specimen['host'].pop('gpu_device_processes')
    elif fault in {'cpu_model', 'no_models'}:
        body = json.loads(specimen['services']['6388/ps']['body'])
        if fault == 'cpu_model':
            body['models'][0]['size_vram'] = 0
        else:
            body['models'] = []
        specimen['services']['6388/ps']['body'] = json.dumps(body)
    elif fault == 'not_runner':
        specimen['host']['service_processes'][-1]['cmdline'] = ['ollama', 'serve']
    elif fault == 'missing_uvm':
        specimen['host']['gpu_device_processes'][0]['devices'] = ['/dev/nvidia0']
    elif fault == 'duplicate_driver':
        specimen['workers']['stdout'] *= 2
    result = collect(specimen)
    assert result['status'] == 'FAILED'
    assert 'physical' not in result


@pytest.mark.parametrize('change', ['driver_pid', 'runner_restart', 'loaded_model'])
def test_resident_ownership_must_remain_stable_across_both_samples(specimen, monkeypatch, change):
    resident_namespace_fixture(specimen)
    original = resources._get_metadata
    calls = 0

    def metadata(port, endpoint):
        nonlocal calls
        calls += 1
        if calls == 9:
            if change == 'driver_pid':
                specimen['workers']['stdout'] = '27000, GPU-fixture, [Not Found], 4000\n'
            elif change == 'runner_restart':
                specimen['host']['gpu_device_processes'][0]['create_time'] += 1
            else:
                specimen['services']['6388/ps']['body'] = '{"models":[]}'
        return original(port, endpoint)

    monkeypatch.setattr(resources, '_get_metadata', metadata)
    assert collect(specimen)['status'] == 'FAILED'


def test_loaded_gate_records_probes_and_binds_resident_evidence(specimen, monkeypatch):
    from io import BytesIO
    requests = []

    class Response(BytesIO):
        status = 200

    class Opener:
        def open(self, request, timeout):
            requests.append(request)
            port = 6388 if '/api/generate' in request.full_url else 6389
            body = json.loads(specimen['services'][f'{port}/ps']['body'])
            body['models'][0]['size_vram'] = 1024**3
            specimen['services'][f'{port}/ps']['body'] = json.dumps(body)
            return Response(b'{"done":true,"prompt_eval_count":3}')

    monkeypatch.setattr(resources.urllib.request, 'build_opener', lambda *_: Opener())
    root = specimen['root']
    result = resources.load_and_collect(specimen['path'], root / 'loaded.json', root / 'loaded-raw', root)
    assert result['status'] == 'VERIFIED'
    assert result['inference_requests'] == 2
    assert [m['port'] for m in result['loaded_model_validation']['models']] == [6388, 6389]
    assert [request.full_url for request in requests] == [
        'http://127.0.0.1:6388/api/generate', 'http://127.0.0.1:6389/api/embed']
    assert json.loads(requests[0].data)['prompt'] == ''
    for item in result['evidence']:
        assert resources.record(Path(item['path'])) == item
    assert resources.content_id({k: v for k, v in result.items() if k != 'receipt_id'}) == result['receipt_id']


def test_loaded_gate_does_not_load_models_when_initial_resources_fail(specimen, monkeypatch):
    specimen['workers']['stdout'] += '9000, GPU-fixture, python, 2000\n'
    def unexpected(*_):
        pytest.fail('must not load models on unverified resources')
    monkeypatch.setattr(resources.urllib.request, 'build_opener', unexpected)
    root = specimen['root']
    with pytest.raises(ValueError, match='before model loading'):
        resources.load_and_collect(specimen['path'], root / 'loaded.json', root / 'loaded-raw', root)
    assert not (root / 'loaded.json').exists()
