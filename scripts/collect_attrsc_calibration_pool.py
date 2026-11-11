#!/usr/bin/env python3
"""Collect a growing, private calibration audit pool from committed formal prefixes.

No model calls, no labels, no sampling, no policy writes. SQLite transactions
retain every served/reference exposure while deduplicating exact judge tasks.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.lmarena_paper.contracts import JudgeTask, content_id
from benchmarks.lmarena_paper.freeze import sha256
from benchmarks.lmarena_paper.runtime import FrozenSource
from benchmarks.lmarena_stream.checkpoint import atomic_json


def read(path):
    return json.loads(Path(path).read_text())


def require(value, message):
    if not value:
        raise ValueError(message)


def now():
    return datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat()


def encoded_dict(value):
    require(value.get('@') in {'dict', 'ordered'}, 'unexpected checkpoint metadata encoding')
    return dict(value['items'])


def audit_tags(event):
    """Keep provenance identities; canonical trace retains full candidate/code text."""
    audit = dict(event.get('audit') or {})
    candidate = audit.pop('candidate', None)
    cached_query = audit.pop('cached_query', None)
    program = audit.pop('program', None)
    static_candidate = audit.pop('static_candidate', None)
    if candidate:
        audit['candidate'] = {k: v for k, v in candidate.items() if k != 'answer'}
        audit['candidate']['answer_sha256'] = content_id(candidate.get('answer', ''))
    if cached_query is not None:
        audit['cached_query_sha256'] = content_id(cached_query)
    if program is not None:
        audit['program_sha256'] = content_id(program)
    if static_candidate is not None:
        audit['static_candidate_sha256'] = content_id(static_candidate)
    return json.dumps({'served_kind': event.get('served_kind'), 'audit': audit,
        'online_verdict': event.get('online_verdict'), 'online_feedback_kind': (event.get('online_feedback') or {}).get('kind'),
        'full_provenance': 'canonical run trace.jsonl at this event_id'}, ensure_ascii=False, separators=(',', ':'))


def boundary(directory, manifest, result):
    trace = directory / 'trace.jsonl'
    if result.get('status') == 'COMPLETE':
        require(result['binding'] == manifest['binding'] and result['accounting_complete'], 'incomplete formal result')
        require(sha256(trace) == result['artifacts']['trace.jsonl'], 'completed trace changed')
        return result['cursor'], trace.stat().st_size
    pointer = directory / 'checkpoints/current.json'
    if not pointer.exists():
        return 0, 0
    generation = read(pointer)['generation']
    require(re.fullmatch(r'generation-\d{6}-[0-9a-f]{8}', generation), 'invalid checkpoint generation')
    checkpoint = directory / 'checkpoints' / generation
    proof = read(checkpoint / 'manifest.json')
    require(proof['binding'] == manifest['binding'], 'checkpoint belongs to another run')
    state_path = checkpoint / 'state.json'
    require(state_path.stat().st_size == proof['files']['state.json']['bytes']
            and sha256(state_path) == proof['files']['state.json']['sha256'], 'checkpoint metadata changed')
    state = encoded_dict(read(state_path))
    cursor = encoded_dict(state['engine'])['cursor']
    require(cursor == int(generation.split('-')[1]) and type(state['trace_bytes']) is int
            and 0 <= state['trace_bytes'] <= trace.stat().st_size, 'invalid committed trace boundary')
    # Numeric policy arrays are never loaded into this offline task collector.
    return cursor, state['trace_bytes']


class Pool:
    def __init__(self, path, identity):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.db = sqlite3.connect(path)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('PRAGMA foreign_keys=ON')
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS tasks (
                task_id TEXT PRIMARY KEY, source_group_id TEXT NOT NULL, payload_json TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS runs (
                binding TEXT PRIMARY KEY, manifest_sha256 TEXT NOT NULL, cursor INTEGER NOT NULL,
                trace_bytes INTEGER NOT NULL, prefix_sha256 TEXT NOT NULL, complete INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS exposures (
                event_id TEXT NOT NULL, role TEXT NOT NULL, task_id TEXT NOT NULL REFERENCES tasks(task_id),
                source_group_id TEXT NOT NULL, method TEXT NOT NULL, config_id TEXT, seed INTEGER NOT NULL,
                position INTEGER NOT NULL, query_id INTEGER NOT NULL, decision TEXT NOT NULL,
                baseline_tokens INTEGER NOT NULL, tags_json TEXT NOT NULL,
                PRIMARY KEY(event_id,role));
            CREATE INDEX IF NOT EXISTS task_exposure_index ON exposures(task_id);
            CREATE INDEX IF NOT EXISTS source_exposure_index ON exposures(method,role,decision);
        ''')
        expected = json.dumps(identity, sort_keys=True, separators=(',', ':'))
        stored = self.db.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()
        require(stored is None or stored[0] == expected, 'audit pool belongs to another registration/queue')
        if stored is None:
            with self.db: self.db.execute("INSERT INTO metadata VALUES('identity',?)", (expected,))

    def task(self, task, group):
        payload = json.dumps(task.payload(), ensure_ascii=False, separators=(',', ':'), sort_keys=True)
        stored = self.db.execute('SELECT source_group_id,payload_json FROM tasks WHERE task_id=?', (task.task_id,)).fetchone()
        if stored:
            require(stored == (group, payload), 'shared task payload/source ownership conflict; frozen grouping must remain unchanged')
        else:
            self.db.execute('INSERT INTO tasks VALUES(?,?,?)', (task.task_id, group, payload))

    def add_common(self, source, registration_id):
        # Three common no-cache orders are a separate exposure role. Paired
        # references in every method do not multiply this common N/H/B baseline.
        if self.db.execute("SELECT value FROM metadata WHERE key='common_reference_complete'").fetchone():
            return
        with self.db:
            for seed in (142, 143, 144):
                for position, qid in enumerate(source.order('calibration', seed)):
                    row, ref = source.rows[qid], source.references[qid]
                    task = JudgeTask(row['query'], row['context_json'], row['temporal_reference'], row['application_scope'], ref['answer'])
                    require(row['split'] == 'calibration' and task.task_id == ref['reference_task_id'], 'common reference identity changed')
                    self.task(task, row['source_group_id'])
                    self.db.execute('INSERT INTO exposures VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',
                        (f'no_cache:{registration_id}:{seed}:{position}', 'common_no_cache', task.task_id, row['source_group_id'],
                         'no_cache', None, seed, position, qid, 'reference', source.tokens[qid]['baseline_tokens'], '{}'))
            self.db.execute("INSERT INTO metadata VALUES('common_reference_complete','true')")

    def ingest(self, source, reg, job, *, job_receipt=None):
        directory = Path(job['output'])
        manifest_path = directory / 'run_manifest.json'
        if not manifest_path.exists(): return 0
        manifest, result = read(manifest_path), read(directory / 'result.json')
        binding = manifest['binding']
        require(content_id({k: v for k, v in manifest.items() if k != 'binding'}) == binding
            and manifest['purpose'] == 'formal' and manifest['split'] == 'calibration'
            and manifest['protocol_id'] == reg['protocol_id'] and manifest['evaluation_reference'] == 'ai_terra'
            and manifest['registration_id'] == reg['registration_id'] and manifest['implementation_sha256'] == reg['implementation_sha256']
            and manifest['dataset_manifest_sha256'] == reg['dataset_manifest_sha256']
            and manifest['method'] == job['method'] and manifest['seed'] == job['seed']
            and manifest['parameters'] == job['parameters'] and manifest['order_sha256'] == job['order_sha256'], 'pool accepts matching formal calibration only')
        cursor, end = boundary(directory, manifest, result)
        prior = self.db.execute('SELECT manifest_sha256,cursor,trace_bytes,prefix_sha256,complete FROM runs WHERE binding=?', (binding,)).fetchone()
        manifest_hash = sha256(manifest_path)
        if prior:
            require(prior[0] == manifest_hash and cursor >= prior[1] and end >= prior[2], 'formal prefix changed or rolled back')
        else:
            prior = (manifest_hash, 0, 0, hashlib.sha256(b'').hexdigest(), 0)
        digest = hashlib.sha256()
        path = directory / 'trace.jsonl'
        order = source.order('calibration', job['seed'])
        require(type(cursor) is int and 0 <= cursor <= len(order)
            and content_id(order) == job['order_sha256'], 'registered order/cursor changed')
        complete = False
        if job_receipt is not None and Path(job_receipt).exists():
            receipt = read(job_receipt)
            require(content_id({k: v for k, v in receipt.items() if k != 'receipt_id'}) == receipt['receipt_id']
                and receipt['status'] == 'COMPLETE_RAW_TRAJECTORY' and receipt['job_id'] == content_id(job)
                and receipt['result']['binding'] == binding, 'controller completion receipt changed')
            complete = result['status'] == 'COMPLETE' and cursor == len(order)
        if not path.exists(): return 0
        with path.open('rb') as trace:
            left = prior[2]
            while left:
                chunk = trace.read(min(left, 1024**2))
                require(chunk, 'committed prefix truncated')
                digest.update(chunk); left -= len(chunk)
            require(digest.hexdigest() == prior[3], 'previously collected prefix changed')
            position = prior[1]
            with self.db:
                while trace.tell() < end:
                    line = trace.readline(end - trace.tell())
                    require(line.endswith(b'\n'), 'committed prefix contains a torn JSONL record')
                    digest.update(line)
                    e = json.loads(line)
                    qid = order[position]
                    row = source.rows[qid]
                    request = {k: row[k] for k in ('query_id', 'query', 'context_json', 'temporal_reference', 'application_scope')}
                    require(e['query_id'] == qid and e['position'] == position and e['event_id'] == f'{binding}:{position}'
                        and e['request'] == request and row['split'] == 'calibration' and e['source_group_id'] == row['source_group_id']
                        and e['baseline_tokens'] == source.tokens[qid]['baseline_tokens'] and e['kind'] in {'hit', 'miss'}
                        and e['answer_sha256'] == content_id(e['answer']), 'formal event differs from frozen request/order')
                    ref = source.references[qid]
                    require(e['kind'] != 'miss' or e['answer'] == ref['answer'], 'MISS replay differs from frozen reference')
                    tags = audit_tags(e)
                    for role, answer in [('served', e['answer']), ('paired_reference', ref['answer'])]:
                        task = JudgeTask(row['query'], row['context_json'], row['temporal_reference'], row['application_scope'], answer)
                        require(task.task_id == e['served_task_id' if role == 'served' else 'reference_task_id'], 'task identity changed')
                        self.task(task, row['source_group_id'])
                        self.db.execute('INSERT INTO exposures VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',
                            (e['event_id'], role, task.task_id, row['source_group_id'], job['method'], job['config_id'],
                             job['seed'], position, qid, e['kind'], e['baseline_tokens'], tags))
                    position += 1
                require(trace.tell() == end and position == cursor, 'committed cursor/bytes do not reconcile')
                self.db.execute('INSERT OR REPLACE INTO runs VALUES(?,?,?,?,?,?)',
                    (binding, manifest_hash, cursor, end, digest.hexdigest(), int(complete)))
        return cursor - prior[1]

    def status(self, expected_runs):
        counts = dict(self.db.execute('SELECT role,COUNT(*) FROM exposures GROUP BY role'))
        complete = self.db.execute('SELECT COUNT(*) FROM runs WHERE complete=1').fetchone()[0]
        return {'status': 'RAW_FRAME_COMPLETE_NOT_AUDIT_REGISTERED' if complete == expected_runs else 'GROWING_UNFROZEN_POOL',
            'unique_tasks': self.db.execute('SELECT COUNT(*) FROM tasks').fetchone()[0], 'exposures': counts,
            'committed_formal_events': counts.get('served', 0), 'complete_raw_runs': complete, 'expected_raw_runs': expected_runs,
            'audit_sample_frozen': False, 'formal_Terra_labels': 0, 'selection_complete': False, 'model_calls': 0,
            'at_hkt': now()}

    def export_tasks(self, destination):
        destination = Path(destination)
        # Only the six public judge payload fields plus task ID are exported.
        # All method/config/source/probability metadata stay in this private DB.
        with destination.open('x') as handle:
            for tid, payload in self.db.execute('SELECT task_id,payload_json FROM tasks ORDER BY task_id'):
                handle.write(json.dumps({'task_id': tid, **json.loads(payload)}, ensure_ascii=False) + '\n')
        return sha256(destination)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--watch', action='store_true')
    args = p.parse_args()
    root, out = args.root.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    out.chmod(0o700)
    lock = (out / 'collector.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    code_hash = sha256(Path(__file__))
    capture = out / 'collector-at-launch.py'
    require(not capture.exists() or sha256(capture) == code_hash, 'collector code changed; preserve old pool and use a new version')
    shutil.copyfile(__file__, capture)
    atomic_json(out / 'supervisor.json', {'pid': os.getpid(), 'at_hkt': now(), 'collector_sha256': code_hash})
    status = out / 'status.json'
    try:
        queue = read(root / 'm3/calibration-queue.json')
        require(content_id({k: v for k, v in queue.items() if k != 'queue_id'}) == queue['queue_id'], 'queue changed')
        reg = read(queue['registration_candidate'])
        require(reg['registration_id'] == queue['registration_id'], 'pool queue/registration mismatch')
        from scripts.run_attrsc_calibration_campaign import validate_acceptance, validate_plan
        validate_plan(root, queue)
        validate_acceptance(root, reg)
        source = FrozenSource(read(Path(queue['frozen_source']).parent / 'source-manifest.json')['data_directory'])
        require(source.verification['dataset_manifest_sha256'] == reg['dataset_manifest_sha256'], 'pool dataset changed')
        pool = Pool(out / 'private-pool.sqlite', {'schema_version': 2, 'collector_sha256': code_hash,
            'queue_id': queue['queue_id'], 'registration_id': reg['registration_id'],
            'dataset_manifest_sha256': reg['dataset_manifest_sha256'], 'purpose': 'growing offline calibration task frame only'})
        pool.add_common(source, reg['registration_id'])
        while True:
            require(shutil.disk_usage(out).free >= 25 * 1024**3 and (out / 'private-pool.sqlite').stat().st_size <= 20 * 1024**3,
                    'offline pool disk budget reached; retain INCOMPLETE and review storage before continuing')
            stages = read(root / 'campaign-stages.json')
            controller = root / stages['m3_controller_directory']
            for job in queue['jobs']:
                # A rotating current checkpoint can disappear between reads;
                # retry that snapshot, never consume an uncommitted trace tail.
                for attempt in range(3):
                    try:
                        pool.ingest(source, reg, job, job_receipt=controller / 'job-receipts' / f'{content_id(job)}.json')
                        break
                    except FileNotFoundError:
                        if attempt == 2: raise
                        time.sleep(.1)
            pool.db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
            state = pool.status(len(queue['jobs']))
            atomic_json(status, state)
            print(json.dumps(state), flush=True)
            if not args.watch or state['complete_raw_runs'] == len(queue['jobs']): break
            time.sleep(60)
        pool.db.close()
    except BaseException as exc:
        atomic_json(status, {'status': 'INCOMPLETE', 'error': str(exc), 'at_hkt': now()})
        raise


if __name__ == '__main__':
    main()
