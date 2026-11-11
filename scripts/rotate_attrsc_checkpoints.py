#!/usr/bin/env python3
"""Move closed formal checkpoints into a fully verified, lossless run archive."""
from __future__ import annotations

import fcntl
import json
from pathlib import Path
import tempfile

from scripts.archive_attrsc_paper_run import archive_run, digest, inventory, restore, safe_name
from benchmarks.lmarena_paper.contracts import content_id
from benchmarks.lmarena_stream.checkpoint import atomic_json


def rotate(directory, archive):
    directory, archive = Path(directory).resolve(), Path(archive).resolve()
    receipt_path = archive.with_name(archive.name + '.json')
    pointer_path = directory / 'checkpoint-archive.json'
    if not receipt_path.exists():
        receipt = archive_run(directory, archive)
    else:
        receipt = json.loads(receipt_path.read_text())
    if content_id({k: v for k, v in receipt.items() if k != 'receipt_id'}) != receipt.get('receipt_id') \
            or receipt.get('status') != 'VERIFIED' or receipt.get('purpose') != 'formal' \
            or receipt.get('run_status') != 'COMPLETE' or receipt.get('source') != str(directory) \
            or digest(archive) != receipt['archive_sha256']:
        raise ValueError('invalid or changed formal run archive')
    lock = (directory / 'worker.lock').open('r+b')
    with lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = json.loads((directory / 'result.json').read_text())
        if result.get('status') != 'COMPLETE' or not result.get('accounting_complete') \
                or result['binding'] != receipt['run_binding']:
            raise ValueError('rotation requires the same complete, billed formal run')
        removed = {name: v for name, v in receipt['files'].items() if name.startswith('checkpoints/')}
        for name in removed:
            safe_name(name)
        expected = {'schema_version': 1, 'archive': str(archive), 'receipt': str(receipt_path),
            'archive_sha256': receipt['archive_sha256'], 'receipt_id': receipt['receipt_id'],
            'run_binding': receipt['run_binding'], 'removed_files': removed,
            'retained': 'trace, answers, resources, manifests, results and all physical usage journals remain directly readable',
            'restore': 'restore the complete archive into a fresh directory; every checkpoint byte is retained'}
        if pointer_path.exists():
            prior = json.loads(pointer_path.read_text())
            if {k: v for k, v in prior.items() if k != 'status'} != expected:
                raise ValueError('checkpoint archive pointer changed')
        else:
            # Verify again before pruning, including when an archive was left by
            # a prior controller that exited before publishing its pointer.
            with tempfile.TemporaryDirectory(prefix='.rotation-verify-', dir=archive.parent) as temp:
                restore(archive, receipt, Path(temp) / 'run')
            if inventory(directory) != receipt['files']:
                raise ValueError('source changed after lossless archive verification')
            atomic_json(pointer_path, {**expected, 'status': 'PRUNING'})
        actual = inventory(directory)
        actual.pop('checkpoint-archive.json')
        # Only registered checkpoint files can be absent after an interrupted
        # prune; all retained outputs and all remaining files must still match.
        retained = {n: v for n, v in receipt['files'].items() if n not in removed}
        if any(actual.get(n) != v for n, v in retained.items()) or any(
                n not in receipt['files'] or v != receipt['files'][n] for n, v in actual.items()):
            raise ValueError('run differs from its archive; refusing checkpoint pruning')
        for name in removed:
            (directory / name).unlink(missing_ok=True)
        checkpoint = directory / 'checkpoints'
        if checkpoint.exists():
            for subdir in sorted((p for p in checkpoint.rglob('*') if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
                subdir.rmdir()
            checkpoint.rmdir()
        atomic_json(pointer_path, {**expected, 'status': 'CHECKPOINTS_ARCHIVED'})
    return {'status': 'CHECKPOINTS_ARCHIVED', 'receipt_id': receipt['receipt_id'],
            'checkpoint_bytes_in_archive': sum(v['bytes'] for v in removed.values()),
            'archive_bytes': receipt['archive_bytes'], 'archive_sha256': receipt['archive_sha256']}
