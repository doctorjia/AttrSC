#!/usr/bin/env python3
"""Collect only the seven active methods; retain the old eight-method pool."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.lmarena_paper.freeze import sha256
from benchmarks.lmarena_paper.runtime import FrozenSource
from benchmarks.lmarena_paper.contracts import content_id
from benchmarks.lmarena_stream.checkpoint import atomic_json
from scripts.collect_attrsc_calibration_pool import Pool, read, now, require
from scripts.attrsc_campaign_scope import load_active


def run(args):
    root, out = args.root.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    out.chmod(0o700)
    lock = (out / 'collector.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    queue, scope, reg, _ = load_active(root, args.queue)
    dependencies = ['collect_attrsc_active_calibration_pool.py', 'collect_attrsc_calibration_pool.py',
        'attrsc_campaign_scope.py', 'run_attrsc_calibration_campaign.py']
    code = {name: sha256(ROOT / 'scripts' / name) for name in dependencies}
    identity = {'schema_version': 2, 'queue_id': queue['queue_id'], 'scope_id': scope['scope_id'],
        'registration_id': reg['registration_id'], 'dataset_manifest_sha256': reg['dataset_manifest_sha256'],
        'active_methods': scope['active_methods'], 'collector_sha256': content_id(code),
        'purpose': 'growing active-method calibration task frame only; no labels or sampling'}
    for name in dependencies:
        target = out / 'code' / name
        target.parent.mkdir(exist_ok=True)
        if target.exists(): require(sha256(target) == code[name], 'collector dependency changed')
        else: shutil.copyfile(ROOT / 'scripts' / name, target)
    atomic_json(out / 'supervisor.json', {'pid': os.getpid(), 'at_hkt': now(), 'code_hashes': code,
        'scope_id': scope['scope_id']})
    try:
        source = FrozenSource(read(Path(queue['frozen_source']).parent / 'source-manifest.json')['data_directory'])
        require(source.verification['dataset_manifest_sha256'] == reg['dataset_manifest_sha256'], 'dataset changed')
        pool = Pool(out / 'private-pool.sqlite', identity)
        pool.add_common(source, reg['registration_id'])
        while True:
            require(shutil.disk_usage(out).free >= 25 * 1024**3
                and (out / 'private-pool.sqlite').stat().st_size <= 20 * 1024**3, 'pool storage budget reached')
            for job in queue['jobs']:
                for attempt in range(3):
                    try:
                        receipt = args.controller / 'job-receipts' / f'{content_id(job)}.json'
                        pool.ingest(source, reg, job, job_receipt=receipt)
                        break
                    except FileNotFoundError:
                        if attempt == 2: raise
                        time.sleep(.1)
            present = {row[0] for row in pool.db.execute("SELECT DISTINCT method FROM exposures WHERE role='served'")}
            require(present <= set(scope['active_methods']), 'excluded method contaminated active audit frame')
            pool.db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
            state = {**pool.status(len(queue['jobs'])), 'scope_id': scope['scope_id'],
                'active_methods': scope['active_methods'], 'top_level_answer_sources': 8}
            atomic_json(out / 'status.json', state)
            print(__import__('json').dumps(state), flush=True)
            if not args.watch or state['complete_raw_runs'] == len(queue['jobs']): break
            time.sleep(60)
        pool.db.close()
    except BaseException as exc:
        atomic_json(out / 'status.json', {'status': 'INCOMPLETE', 'error': str(exc), 'at_hkt': now()})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--queue', type=Path, required=True)
    parser.add_argument('--controller', type=Path, required=True)
    parser.add_argument('--watch', action='store_true')
    run(parser.parse_args())
