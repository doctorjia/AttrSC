#!/usr/bin/env python3
"""Verify the real shared calibration host; default collection is metadata-only.

Hold the campaign's serial lock while collecting physical/process evidence.
This is a preflight receipt, not a cgroup limit or a perpetual reservation: the
formal controller must hold the same lock throughout serial execution.
--load-models also records two explicit local model probes and verifies the
registered models while resident, before formal calibration can start.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
from datetime import datetime, timezone
import fcntl
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.lmarena_paper.calibration_budget import validate_budget
from benchmarks.lmarena_paper.contracts import content_id
from benchmarks.lmarena_paper.freeze import record
from benchmarks.lmarena_paper.runtime import implementation_identity
from benchmarks.lmarena_paper.selection import validate_registration
from benchmarks.lmarena_stream.checkpoint import atomic_json

PORTS = (6388, 6389, 6390)
THREAD_VARIABLES = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')
# The frozen feedback contract names this encoder; historical runtime configs
# omit its digest. This is the same pinned digest used by the existing pilots.
FEEDBACK_DIGEST = '64b933495768fbd3b87c20583d379728a07471e0c66733a9df87cd1901b3c44b'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _host_snapshot():
    import psutil
    processes = []
    for process in psutil.process_iter(['pid', 'ppid', 'name', 'uids']):
        info = process.info
        require(info['uids'] is not None, 'cannot inspect process owner')
        processes.append({'pid': info['pid'], 'ppid': info['ppid'], 'name': info['name'],
                          'uid': info['uids'].real})
    listeners = {}
    for connection in psutil.net_connections(kind='tcp'):
        if connection.status == psutil.CONN_LISTEN and connection.laddr.port in PORTS:
            key = str(connection.laddr.port)
            listeners.setdefault(key, []).append({'pid': connection.pid, 'address': connection.laddr.ip})
    family = {item['pid'] for values in listeners.values() for item in values if item['pid'] is not None}
    while True:
        expanded = family | {p['pid'] for p in processes if p['ppid'] in family}
        if expanded == family:
            break
        family = expanded
    details = []
    for pid in sorted(family):
        process = psutil.Process(pid)
        details.append({'pid': pid, 'ppid': process.ppid(), 'uid': process.uids().real,
                        'exe': process.exe(), 'cmdline': process.cmdline(),
                        'cpu_affinity': sorted(process.cpu_affinity()),
                        'num_threads': process.num_threads(), 'rss_bytes': process.memory_info().rss})
    gpu_clients = []
    for item in processes:
        directory = Path('/proc') / str(item['pid'])
        try:
            devices = set()
            for descriptor in (directory / 'fd').iterdir():
                try:
                    target = os.readlink(descriptor)
                except FileNotFoundError:
                    continue
                if target in {'/dev/nvidia0', '/dev/nvidia-uvm'}:
                    devices.add(target)
            if '/dev/nvidia0' in devices:
                gpu_clients.append({'pid': item['pid'], 'ppid': item['ppid'],
                                    'create_time': psutil.Process(item['pid']).create_time(),
                                    'devices': sorted(devices)})
        except (FileNotFoundError, psutil.NoSuchProcess):
            # A disappearing process cannot supply ownership evidence. The
            # second complete sample below also detects changing runners.
            continue
    return {'hostname': platform.node(), 'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            'collector_pid': os.getpid(), 'cpu_count': os.cpu_count(),
            'cpu_affinity': sorted(os.sched_getaffinity(0)),
            'ram_total_bytes': psutil.virtual_memory().total, 'swap_total_bytes': psutil.swap_memory().total,
            'numerical_thread_environment': {name: os.environ.get(name) for name in THREAD_VARIABLES},
            'listeners': listeners, 'processes': processes, 'service_processes': details,
            'gpu_device_processes': gpu_clients}


def _command(argv):
    result = subprocess.run(argv, capture_output=True, text=True, timeout=15, check=False)
    return {'argv': argv, 'returncode': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr}


def _get_metadata(port, endpoint):
    require(port in PORTS and endpoint in {'version', 'tags', 'ps'}, 'metadata-only local endpoint required')
    url = f'http://127.0.0.1:{port}/api/{endpoint}'
    # Explicitly bypass HTTP proxies: both the socket owner and API are local.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(urllib.request.Request(url, method='GET'), timeout=10) as response:
        return {'url': url, 'method': 'GET', 'status': response.status,
                'body': response.read().decode('utf-8')}


def _csv_rows(result, columns):
    require(result.get('returncode') == 0, 'nvidia-smi failed: ' + result.get('stderr', ''))
    rows = [row for row in csv.reader(io.StringIO(result['stdout']), skipinitialspace=True) if row]
    require(all(len(row) == columns for row in rows), 'unexpected nvidia-smi CSV schema')
    return [[value.strip() for value in row] for row in rows]


def verify_snapshot(host, gpu_result, workers_result, services, config):
    """Pure validation separated from collection so tests never touch hardware."""
    require(host['cpu_count'] == 8 and host['cpu_affinity'] == list(range(8)),
            'requires the actual eight-vCPU host and affinity 0..7')
    require(37 * 1024**3 <= host['ram_total_bytes'] <= 40 * 1024**3 and host['swap_total_bytes'] == 0,
            'physical RAM/swap differs from the registered shared host')
    require(all(host['numerical_thread_environment'].get(name) == '1' for name in THREAD_VARIABLES),
            'numerical client OMP/MKL/OPENBLAS environment must each equal 1')
    devices = _csv_rows(gpu_result, 4)
    require(len(devices) == 1, 'requires exactly one physical GPU')
    index, gpu_uuid, model, memory = devices[0]
    require(index == '0' and gpu_uuid.startswith('GPU-') and 'V100' in model and int(memory) == 32768,
            'requires one V100 with 32768 MiB and a device UUID')
    details = {p['pid']: p for p in host['service_processes']}
    roots = {}
    for port in PORTS:
        owners = {value['pid'] for value in host['listeners'].get(str(port), [])}
        require(len(owners) == 1 and None not in owners, f'cannot identify local service owner on {port}')
        pid = owners.pop()
        require(pid in details, f'local service owner disappeared on {port}')
        process = details[pid]
        require(process['uid'] == 0 and Path(process['exe']).name == 'ollama'
                and 'serve' in process['cmdline'][1:], f'port {port} is not a root-owned Ollama server')
        roots[port] = pid
    require(len(set(roots.values())) == 3, 'requires three distinct local Ollama service roots')
    family = set(roots.values())
    while True:
        expanded = family | {p['pid'] for p in host['processes'] if p['ppid'] in family}
        if expanded == family:
            break
        family = expanded
    require(family == set(details), 'local model process family changed during sampling')
    require(all(p['cpu_affinity'] == list(range(8)) for p in details.values()),
            'local model services do not share the registered CPU pool')
    # Server thread counts are evidence only. A resident service's 16 native
    # threads are not a violation of the numerical Python-client env=1 rule.
    require(config['online_model']['model'] == 'qwen3.5:9b'
            and config['feedback']['model'] == 'qwen3-embedding:8b', 'unexpected registered local model names')
    expected = {6388: config['online_model'], 6389: {
        'model': config['feedback']['model'], 'digest': config['feedback'].get('digest', FEEDBACK_DIGEST)}}
    for port in PORTS:
        for endpoint in ('version', 'tags', 'ps'):
            response = services[f'{port}/{endpoint}']
            require(response['status'] == 200 and response['method'] == 'GET'
                    and response['url'] == f'http://127.0.0.1:{port}/api/{endpoint}', 'local metadata request failed')
            body = json.loads(response['body'])
            require(isinstance(body, dict), 'invalid Ollama metadata')
            if endpoint == 'version':
                require(isinstance(body.get('version'), str) and body['version'], 'missing Ollama version')
            else:
                require(isinstance(body.get('models'), list), 'missing Ollama model inventory')
                if port in expected:
                    spec = expected[port]
                    matches = [m for m in body['models'] if m.get('name') == spec['model']
                               and m.get('digest') == spec['digest']]
                    if endpoint == 'tags':
                        require(len(matches) == 1, f'frozen model digest missing/mismatched on {port}')
                    else:
                        require(len(matches) == len(body['models']), f'unexpected loaded model on {port}')
    ownership = verify_gpu_ownership(host, workers_result, services, gpu_uuid, roots, details, family)
    return {'gpu_uuid': gpu_uuid, 'gpu_count': 1, 'gpu_memory_mib': int(memory), 'gpu_model': model,
            'cpu_affinity': host['cpu_affinity'], 'ram_total_bytes': host['ram_total_bytes'],
            'swap_total_bytes': host['swap_total_bytes'], 'gpu_process_ownership': ownership}


def verify_gpu_ownership(host, workers_result, services, gpu_uuid, roots, details, family):
    workers = _csv_rows(workers_result, 4)
    driver_pids = [int(row[0]) for row in workers]
    require(len(set(driver_pids)) == len(workers) and all(
        pid > 0 and row[1] == gpu_uuid and int(row[3]) >= 0
        for pid, row in zip(driver_pids, workers)), 'GPU worker inventory is inconsistent')
    if set(driver_pids) <= family:
        return {'mode': 'service_process_pids', 'driver_pids': sorted(driver_pids)}

    # NVML reports host PIDs, whereas procfs in a PID namespace exposes local
    # PIDs. Do not guess a PID offset or whitelist [Not Found]. Instead prove
    # complete coverage: every resident GPU model has its own local CUDA runner,
    # every visible GPU client is such a runner, and the global driver inventory
    # contains exactly that many compute processes. No individual PID mapping is
    # claimed. collect() requires a second identical ownership proof as well.
    prefix = 'other experiment GPU workers or unverified service ownership: '
    clients = host.get('gpu_device_processes')
    require(isinstance(clients, list), prefix + 'missing local GPU device inventory')
    client_pids = [p['pid'] for p in clients]
    require(len(set(client_pids)) == len(clients) and set(client_pids) <= family,
            prefix + 'GPU devices are open outside the registered services')
    resident = []
    for port, root in roots.items():
        descendants = {root}
        while True:
            expanded = descendants | {p['pid'] for p in host['processes'] if p['ppid'] in descendants}
            if expanded == descendants:
                break
            descendants = expanded
        models = json.loads(services[f'{port}/ps']['body'])['models']
        gpu_models = [m for m in models if isinstance(m.get('size_vram'), int) and m['size_vram'] > 0]
        local = [p for p in clients if p['pid'] in descendants]
        require(len(gpu_models) == len(local) <= 1,
                prefix + f'loaded GPU model/runner inventory differs on {port}')
        for client, loaded in zip(local, gpu_models):
            process = details[client['pid']]
            require(process['uid'] == 0 and Path(process['exe']).name == 'ollama'
                    and 'runner' in process['cmdline'][1:]
                    and set(client['devices']) == {'/dev/nvidia0', '/dev/nvidia-uvm'}
                    and isinstance(client.get('create_time'), (float, int))
                    and client['create_time'] > 0,
                    prefix + 'resident model is not backed by an identified CUDA runner')
            resident.append({'port': port, 'root_pid': root, 'local_pid': client['pid'],
                             'create_time': client['create_time'], 'model': loaded['name'],
                             'digest': loaded['digest'], 'size_vram': loaded['size_vram']})
    require(len(resident) == len(clients) == len(workers) and bool(resident),
            prefix + 'global compute inventory differs from resident local CUDA models')
    return {'mode': 'stable_loaded_service_inventory', 'driver_pids': sorted(driver_pids),
            'resident_services': resident}


def collect(registration_path, output, evidence_dir, root=None, *, held_lock=None):
    registration_path, output, evidence_dir = map(lambda p: Path(p).resolve(),
                                                 (registration_path, output, evidence_dir))
    root = Path(root).resolve() if root is not None else registration_path.parent
    require(root.is_dir(), 'campaign root must already exist')
    if output.exists():
        raise FileExistsError(output)
    evidence_dir.mkdir(parents=True, exist_ok=False)
    evidence = []

    def save(name, value):
        path = evidence_dir / name
        atomic_json(path, value)
        evidence.append(record(path))

    receipt = {'schema_version': 1, 'status': 'FAILED', 'evidence': evidence,
               'captured_at_utc': datetime.now(timezone.utc).isoformat(),
               'collector': record(Path(__file__)), 'inference_requests': 0}
    try:
        registration = json.loads(registration_path.read_text())
        save('registration.json', registration)
        validate_registration(registration)
        budget = validate_budget(registration['config']['calibration_budget'])
        require(registration['implementation_sha256'] == implementation_identity(),
                'collector implementation differs from registered benchmark implementation')
        receipt.update(registration_id=registration['registration_id'],
                       implementation_sha256=registration['implementation_sha256'],
                       policy_id=content_id(budget), resources=budget['resources'])
        lock_path = root / 'calibration-supervisor.lock'
        # Internal callers may already own the controller lock. Verify the
        # actual descriptor, never trust a Boolean saying the lock is held.
        context = nullcontext(held_lock) if held_lock is not None else lock_path.open('a')
        with context as lock:
            descriptor = os.fstat(lock.fileno())
            named = lock_path.stat()
            require((descriptor.st_dev, descriptor.st_ino) == (named.st_dev, named.st_ino),
                    'supplied serial lock does not refer to the campaign lock file')
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            lock_stat = os.fstat(lock.fileno())
            named = lock_path.stat()
            require((lock_stat.st_dev, lock_stat.st_ino) == (named.st_dev, named.st_ino),
                    'campaign lock file changed during acquisition')
            lock_proof = {'path': str(lock_path), 'exclusive_nonblocking_acquired': True,
                          'held_during_sampling': True,
                          'device': lock_stat.st_dev, 'inode': lock_stat.st_ino, 'collector_pid': os.getpid(),
                          'caller_owned': held_lock is not None,
                          'scope': 'preflight sample; campaign controller must hold this same lock for execution'}
            save('serial-lock.json', lock_proof)
            host = _host_snapshot()
            save('host-and-processes.json', host)
            gpu = _command(['nvidia-smi', '--query-gpu=index,uuid,name,memory.total', '--format=csv,noheader,nounits'])
            save('nvidia-gpus.json', gpu)
            workers = _command(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid,process_name,used_gpu_memory',
                                '--format=csv,noheader,nounits'])
            save('nvidia-workers.json', workers)
            services = {}
            for port in PORTS:
                for endpoint in ('version', 'tags', 'ps'):
                    response = _get_metadata(port, endpoint)
                    services[f'{port}/{endpoint}'] = response
                    save(f'ollama-{port}-{endpoint}.json', response)
            physical = verify_snapshot(host, gpu, workers, services, registration['config'])
            if physical['gpu_process_ownership']['mode'] == 'stable_loaded_service_inventory':
                confirmation_host = _host_snapshot()
                confirmation_workers = _command(['nvidia-smi',
                    '--query-compute-apps=pid,gpu_uuid,process_name,used_gpu_memory',
                    '--format=csv,noheader,nounits'])
                confirmation_services = {f'{port}/{endpoint}': _get_metadata(port, endpoint)
                    for port in PORTS for endpoint in ('version', 'tags', 'ps')}
                save('gpu-ownership-confirmation.json', {'host': confirmation_host,
                     'workers': confirmation_workers, 'services': confirmation_services})
                confirmed = verify_snapshot(confirmation_host, gpu, confirmation_workers,
                                            confirmation_services, registration['config'])
                require(confirmed == physical, 'GPU service ownership changed during resource sampling')
            receipt.update(status='VERIFIED', physical=physical,
                enforcement_kind='single_host_physical_capacity_and_serial_trajectory_lock',
                numerical_threads=1, other_experiment_gpu_workers=[], local_model_services_in_scope=True,
                serial_trajectory_lock=lock_proof)
            # Sign/write while the serial allocation lock is still held.
            receipt['receipt_id'] = content_id(receipt)
            output.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(output, receipt)
            return receipt
    except Exception as exc:
        receipt['status'] = 'FAILED'
        receipt['error'] = f'{type(exc).__name__}: {exc}'
        receipt.pop('receipt_id', None)
        receipt['receipt_id'] = content_id(receipt)
        output.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(output, receipt)
        return receipt


def load_and_collect(registration_path, output, evidence_dir, root):
    """Prove the previously failing loaded-service case under the allocation lock."""
    registration_path, output, evidence_dir, root = map(
        lambda p: Path(p).resolve(), (registration_path, output, evidence_dir, root))
    require(not output.exists() and not evidence_dir.exists(), 'loaded-model evidence already exists')
    before = output.with_name(output.stem + '-before-load.json')
    with (root / 'calibration-supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        initial = collect(registration_path, before, evidence_dir / 'before-load', root, held_lock=lock)
        require(initial['status'] == 'VERIFIED', 'before model loading: ' + initial.get('error', ''))
        config = json.loads(registration_path.read_text())['config']
        probes = [(6388, 'generate', {'model': config['online_model']['model'],
                   'prompt': '', 'stream': False, 'keep_alive': '30m'}),
                  (6389, 'embed', {'model': config['feedback']['model'],
                   'input': 'GPU resource ownership validation', 'keep_alive': '30m'})]
        evidence = [record(before), *initial['evidence']]
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        for port, endpoint, body in probes:
            url = f'http://127.0.0.1:{port}/api/{endpoint}'
            request = urllib.request.Request(url, data=json.dumps(body).encode(),
                       headers={'Content-Type': 'application/json'}, method='POST')
            with opener.open(request, timeout=180) as response:
                result = json.loads(response.read())
                require(response.status == 200 and not result.get('error'), 'local model load probe failed')
            path = evidence_dir / f'load-{port}.json'
            atomic_json(path, {'url': url, 'request': body, 'response': result})
            evidence.append(record(path))
        loaded = []
        for port, _, body in probes:
            response = _get_metadata(port, 'ps')
            path = evidence_dir / f'loaded-{port}.json'
            atomic_json(path, response)
            evidence.append(record(path))
            models = json.loads(response['body'])['models']
            require(len(models) == 1 and models[0]['name'] == body['model']
                    and isinstance(models[0].get('size_vram'), int) and models[0]['size_vram'] > 0,
                    f'registered model is not resident on the GPU: {port}')
            loaded.append({'port': port, 'model': models[0]['name'], 'digest': models[0]['digest']})
        receipt = collect(registration_path, output, evidence_dir / 'loaded-resources', root, held_lock=lock)
        require(receipt['status'] == 'VERIFIED', 'with loaded models: ' + receipt.get('error', ''))
        receipt['evidence'].extend(evidence)
        receipt['inference_requests'] = len(probes)
        receipt['loaded_model_validation'] = {'models': loaded, 'probe_requests': len(probes),
            'scope': 'engineering resource verification; excluded from formal trajectories'}
        receipt.pop('receipt_id')
        receipt['receipt_id'] = content_id(receipt)
        atomic_json(output, receipt)
        return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registration', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--evidence-dir', type=Path, required=True)
    parser.add_argument('--root', type=Path, help='campaign root containing calibration-supervisor.lock; defaults to registration parent')
    parser.add_argument('--load-models', action='store_true',
                        help='record local model probes and verify both registered models while GPU-resident')
    args = parser.parse_args()
    if args.load_models:
        result = load_and_collect(args.registration, args.output, args.evidence_dir,
                                  args.root or args.registration.parent)
    else:
        result = collect(args.registration, args.output, args.evidence_dir, args.root)
    print(json.dumps({'status': result['status'], 'output': str(args.output.resolve()), 'error': result.get('error')}))
    raise SystemExit(0 if result['status'] == 'VERIFIED' else 1)


if __name__ == '__main__':
    main()
