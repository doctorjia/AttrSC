"""Capture a dirty checkout and local experiment identities without running models."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tarfile
import urllib.request


def sha256(path: Path) -> str:
    before = path.stat()
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f'file changed while hashing: {path}')
    return h.hexdigest()


def record(path: Path) -> dict:
    return {'path': str(path.resolve()), 'bytes': path.stat().st_size, 'sha256': sha256(path)}


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n')


def command(args: list[str], cwd: Path) -> dict:
    try:
        p = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=45)
        return {'argv': args, 'returncode': p.returncode, 'stdout': p.stdout, 'stderr': p.stderr}
    except (OSError, subprocess.TimeoutExpired) as e:
        return {'argv': args, 'error': str(e)}


def capture(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    git = lambda *args: subprocess.check_output(['git', *args], cwd=root)
    (output / 'git-status.txt').write_bytes(git('status', '--porcelain=v1', '-uall'))
    (output / 'tracked.patch').write_bytes(git('diff', '--binary', 'HEAD'))
    (output / 'staged.patch').write_bytes(git('diff', '--cached', '--binary'))
    paths = sorted(set(x for x in git('ls-files', '-z', '--cached', '--others', '--exclude-standard')
                       .decode().split('\0') if x))
    # Large untracked analysis traces are reference artifacts, not source code.
    source = [p for p in paths if (root / p).is_file() and (
        p.split('/')[0] in {'attrsc', 'baseline', 'benchmarks', 'scripts', 'tests', 'docs', 'configs'}
        or '/' not in p or (p.startswith(('analysis/', 'notebooks/')) and Path(p).suffix in {'.py', '.ipynb', '.md'})
    ) and '__pycache__' not in Path(p).parts]
    with tarfile.open(output / 'source.tar.gz', 'w:gz') as tar:
        for p in source:
            tar.add(root / p, arcname=p, recursive=False)
    write_json(output / 'source-files.json', [record(root / p) for p in source])
    # A bundle preserves the exact base commit even if the branch later moves.
    result = command(['git', 'bundle', 'create', str(output / 'repository.bundle'), 'HEAD'], root)
    if result.get('returncode') != 0:
        raise RuntimeError(result)
    print(f'archived {len(source)} source files', flush=True)
    roots = [root / 'data/AnswerReuse-Arena', root / 'data/lmarena_arena_human_preference_140k/data',
             root / 'data/lmarena_arena_human_preference_140k_qa/train.parquet',
             root / 'data/lmarena_arena_human_preference_140k_qa/cleaning_report.json',
             root / 'data/AnswerReuse-Arena_decontaminated_v1']
    names = ['attrsc_lmarena', 'attrsc_lmarena_six_caches', 'attrsc_lmarena_streaming_v2',
             'attrsc_lmarena_track_b_global', 'attrsc_lmarena_track_b_decontaminated_v1',
             'vcache_llm_judge_seed42_20261028_formal', 'lmarena_gencache_vcache_native_qwen']
    roots += [root / 'results' / n for n in names]
    files = {root / p for p in paths if (root / p).is_file() and p not in source}
    for p in roots:
        if p.is_file():
            files.add(p)
        elif p.is_dir():
            files.update(x for x in p.rglob('*') if x.is_file() and '__pycache__' not in x.parts)
    with (output / 'artifact-inventory.jsonl').open('w') as f:
        for i, p in enumerate(sorted(files)):
            f.write(json.dumps(record(p), sort_keys=True) + '\n')
            if i % 250 == 0:
                print(f'hashed artifact {i + 1}/{len(files)}', flush=True)
    env = {'captured_at_utc': datetime.now(timezone.utc).isoformat(), 'python': platform.python_version(),
           'platform': platform.platform(), 'cpu_count': os.cpu_count(),
           'disk': shutil.disk_usage(root)._asdict(),
           'thread_settings': {k: os.environ.get(k) for k in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                                                            'OPENBLAS_NUM_THREADS', 'TOKENIZERS_PARALLELISM']},
           'commands': [command(a, root) for a in [
               ['python', '-m', 'pip', 'freeze', '--all'], ['uname', '-a'], ['lscpu'], ['free', '-b'],
               ['nvidia-smi', '--query-gpu=name,uuid,driver_version,memory.total', '--format=csv'],
               ['ps', '-eo', 'pid,comm'], ['ss', '-ltnp']]],
           'packages': sorted([{'name': d.metadata['Name'], 'version': d.version,
                                'direct_url': d.read_text('direct_url.json')}
                               for d in importlib.metadata.distributions()], key=lambda d: d['name'].lower())}
    models = {}
    # Local metadata endpoints only; these do not load weights or run inference.
    for port in [6388, 6389, 6390]:
        for endpoint in ['version', 'tags', 'ps']:
            try:
                url = f'http://127.0.0.1:{port}/api/{endpoint}'
                with urllib.request.urlopen(url, timeout=2) as response:
                    models[f'{port}/{endpoint}'] = json.load(response)
            except (OSError, ValueError) as e:
                models[f'{port}/{endpoint}'] = {'error': str(e)}
    write_json(output / 'environment.json', env)
    write_json(output / 'model-services.json', models)
    upstream = Path('/tmp/vCache')
    if upstream.is_dir():
        write_json(output / 'vcache-upstream.json', {
            'head': command(['git', 'rev-parse', 'HEAD'], upstream),
            'status': command(['git', 'status', '--porcelain=v1'], upstream)})
        with tarfile.open(output / 'vcache-upstream.tar.gz', 'w:gz') as tar:
            tar.add(upstream, arcname='vCache', filter=lambda info: None if '__pycache__' in info.name else info)
    tokenizer = root / 'cache/qwen3_5_tokenizer/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a'
    if tokenizer.is_dir():
        with tarfile.open(output / 'tokenizer.tar.gz', 'w:gz', dereference=True) as tar:
            tar.add(tokenizer, arcname='tokenizer')
        write_json(output / 'tokenizer-files.json', [record(p) for p in sorted(tokenizer.iterdir()) if p.is_file()])
    manifest = {'freeze_id': output.name, 'protocol_id': 'attrsc_lmarena_paper_v1',
                'captured_at_utc': datetime.now(timezone.utc).isoformat(),
                'head': git('rev-parse', 'HEAD').decode().strip(),
                'branch': git('branch', '--show-current').decode().strip(),
                'source_files': len(source), 'artifact_files': len(files),
                'source_restore': 'git init; git fetch repository.bundle HEAD; checkout --detach FETCH_HEAD; apply tracked.patch; overlay source.tar.gz; optionally apply staged.patch to index',
                'large_artifacts': 'SHA-256 references in artifact-inventory.jsonl; keep original paths available',
                'mutated_old_runs': False, 'resumed_campaign': False,
                'files': {p.name: record(p) for p in sorted(output.iterdir()) if p.is_file()}}
    write_json(output / 'freeze_manifest.json', manifest)
    print(json.dumps({'freeze': str(output), 'source_files': len(source), 'artifact_files': len(files)}), flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    capture(args.root, args.output)


if __name__ == '__main__':
    main()
