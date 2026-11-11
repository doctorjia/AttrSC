#!/usr/bin/env python3
"""Lossless, verified archives of closed experiment runs; never deletes originals."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import sys
import tarfile
import tempfile

import zstandard as zstd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.lmarena_paper.contracts import content_id
from benchmarks.lmarena_stream.checkpoint import atomic_json

RESERVE = 5 * 1024**3


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def inventory(directory):
    result = {}
    for path in sorted(directory.rglob('*')):
        mode = path.lstat().st_mode
        if stat.S_ISDIR(mode):
            continue
        if not stat.S_ISREG(mode):
            raise ValueError('run archive permits regular files only: ' + str(path))
        result[path.relative_to(directory).as_posix()] = {
            'bytes': path.stat().st_size, 'sha256': digest(path), 'mode': stat.S_IMODE(mode)}
    return result


def safe_name(name):
    path = PurePosixPath(name)
    if path.is_absolute() or '..' in path.parts or not path.parts or path.as_posix() != name:
        raise ValueError('unsafe archive member name')
    return path


def restore(archive, receipt, destination):
    archive, destination = Path(archive), Path(destination)
    body = {k: v for k, v in receipt.items() if k != 'receipt_id'}
    if content_id(body) != receipt.get('receipt_id') or receipt.get('status') != 'VERIFIED':
        raise ValueError('unverified archive receipt')
    if digest(archive) != receipt['archive_sha256']:
        raise ValueError('archive checksum mismatch')
    if destination.exists():
        raise FileExistsError(destination)
    files = receipt['files']
    for name in files:
        safe_name(name)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(destination.parent).free < sum(f['bytes'] for f in files.values()) + RESERVE:
        raise OSError('insufficient space for lossless restore plus reserve')
    destination.mkdir()
    found = set()
    # Stream extraction explicitly: no links, special files, path traversal,
    # duplicate members or decompression beyond the registered byte sizes.
    with archive.open('rb') as compressed, zstd.ZstdDecompressor().stream_reader(compressed) as stream:
        with tarfile.open(fileobj=stream, mode='r|') as tar:
            for member in tar:
                safe_name(member.name)
                expected = files.get(member.name)
                if not member.isfile() or member.name in found or expected is None \
                        or member.size != expected['bytes']:
                    raise ValueError('archive members differ from receipt')
                target = destination / member.name
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source, target.open('xb') as sink:
                    shutil.copyfileobj(source, sink, length=1024**2)
                os.chmod(target, expected['mode'])
                if digest(target) != expected['sha256']:
                    raise ValueError('restored file checksum mismatch: ' + member.name)
                found.add(member.name)
    if found != set(files) or inventory(destination) != files:
        raise ValueError('restored file inventory mismatch')
    return {'files': len(found), 'bytes': sum(f['bytes'] for f in files.values()), 'status': 'VERIFIED'}


def archive_run(directory, output, *, closed_engineering=False):
    directory, output = Path(directory).resolve(), Path(output).resolve()
    if output.is_relative_to(directory):
        raise ValueError('archive must be outside its source run')
    receipt_path = output.with_name(output.name + '.json')
    partial = output.with_name(output.name + '.partial')
    if any(p.exists() for p in (output, receipt_path, partial)):
        raise FileExistsError('archive outputs are immutable; choose a fresh output')
    # The runtime holds this same lock while any trace/state may be changing.
    lock_path = directory / 'worker.lock'
    with lock_path.open('r+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = json.loads((directory / 'run_manifest.json').read_text())
        result = json.loads((directory / 'result.json').read_text())
        if result.get('binding') != manifest.get('binding') or not result.get('accounting_complete'):
            raise ValueError('closed run must have matching binding and complete billing')
        formal = manifest.get('purpose') == 'formal' and result.get('status') == 'COMPLETE'
        engineering = closed_engineering and manifest.get('purpose') == 'pilot' \
            and result.get('status') in {'COMPLETE', 'INTERRUPTED'} and result.get('cursor', 0) > 0
        if not (formal or engineering):
            raise ValueError('only complete formal runs or explicitly closed engineering runs may be archived')
        files = inventory(directory)
        total = sum(f['bytes'] for f in files.values())
        output.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(output.parent).free < 2 * total + RESERVE:
            raise OSError('insufficient space for archive and full verification restore plus reserve')
        with partial.open('xb') as compressed, zstd.ZstdCompressor(level=6).stream_writer(compressed) as stream:
            with tarfile.open(fileobj=stream, mode='w|', format=tarfile.PAX_FORMAT) as tar:
                for name, info in files.items():
                    member = tarfile.TarInfo(name)
                    member.size, member.mode = info['bytes'], info['mode']
                    with (directory / name).open('rb') as source:
                        tar.addfile(member, source)
        receipt = {'schema_version': 1, 'status': 'VERIFIED', 'source': str(directory),
            'run_binding': manifest['binding'], 'run_status': result['status'],
            'purpose': manifest['purpose'], 'files': files, 'uncompressed_bytes': total,
            'archive_bytes': partial.stat().st_size, 'archive_sha256': digest(partial),
            'compression': 'zstd:6+tar', 'originals_retained': True,
            'verification': 'full independent decompression and exact per-file inventory/sha256/mode comparison'}
        receipt['receipt_id'] = content_id(receipt)
        with tempfile.TemporaryDirectory(prefix='.attrsc-archive-verify-', dir=output.parent) as temp:
            restore(partial, receipt, Path(temp) / 'run')
        if inventory(directory) != files:
            raise ValueError('source changed during archive verification')
        os.replace(partial, output)
        atomic_json(receipt_path, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    pack = sub.add_parser('archive')
    pack.add_argument('--run', type=Path, required=True)
    pack.add_argument('--output', type=Path, required=True)
    pack.add_argument('--closed-engineering', action='store_true')
    unpack = sub.add_parser('restore')
    unpack.add_argument('--archive', type=Path, required=True)
    unpack.add_argument('--receipt', type=Path, required=True)
    unpack.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'archive':
        receipt = archive_run(args.run, args.output, closed_engineering=args.closed_engineering)
        print(json.dumps({k: v for k, v in receipt.items() if k != 'files'}))
    else:
        print(json.dumps(restore(args.archive, json.loads(args.receipt.read_text()), args.output)))


if __name__ == '__main__':
    main()
