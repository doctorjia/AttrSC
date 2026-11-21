"""Publish the explicitly prepared AnswerReuse-Arena payload, then verify the Hub."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os

# Keep Xet transfer cache within this release's local output directory.
ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault('HF_XET_CACHE', str(ROOT / 'results/hf_release_20261111/xet_cache'))
from huggingface_hub import HfApi, get_token

CONTROL = Path(__file__).resolve().parent
REPO = 'DoctorJia/AnswerReuse-Arena'


def digest(path, algorithm='sha256', git_blob=False):
    h = hashlib.new(algorithm)
    if git_blob:
        h.update(f'blob {path.stat().st_size}\0'.encode())
    with path.open('rb') as handle:
        for data in iter(lambda: handle.read(8 * 1024**2), b''):
            h.update(data)
    return h.hexdigest()


def matches_remote(file, record, local):
    if file.size != record['bytes']:
        return False
    if file.lfs:
        value = file.lfs.get('sha256') if isinstance(file.lfs, dict) else file.lfs.sha256
        return value == record['sha256']
    return file.blob_id == digest(local, 'sha1', git_blob=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    plan = json.loads((CONTROL / 'upload_plan.json').read_text())
    assert plan['repo_id'] == REPO
    stage = Path(plan['stage'])
    records = plan['files']
    if not args.verify_only and not get_token():
        raise SystemExit('No Hugging Face token is configured. Run hf auth login on this host with write access to DoctorJia/AnswerReuse-Arena, then rerun this command.')
    for record in records:
        path = stage / record['path']
        assert path.stat().st_size == record['bytes'] and digest(path) == record['sha256'], f'Staged file changed: {record["path"]}'
    print(f'Local payload verified: {len(records)} files, {plan["total_bytes"]} bytes', flush=True)
    api = HfApi()
    info = api.repo_info(REPO, repo_type='dataset', files_metadata=True)
    before = {x.rfilename: x for x in info.siblings}
    pending = []
    for record in records:
        name = record['path']
        existing = before.get(name)
        if existing is not None and matches_remote(existing, record, stage / name):
            continue
        if existing is not None and not (name == 'README.md' and existing.size == 27):
            raise RuntimeError(f'Existing remote file differs: {name}. Inspect it before replacing.')
        pending.append(name)
    if pending and not args.verify_only:
        identity = api.whoami()
        print('Authenticated account:', identity.get('name'), flush=True)
        print(f'Uploading {len(pending)} missing or initial-card files to {REPO}', flush=True)
        commit = api.upload_folder(
            repo_id=REPO, repo_type='dataset', folder_path=stage,
            allow_patterns=pending, parent_commit=info.sha,
            commit_message='Release AnswerReuse-Arena benchmark, frozen inputs and construction vectors',
            commit_description='Publish the approved benchmark/paper/evaluation_embeddings/construction layout with source attribution, pinned upstream downloads, SHA-256 manifests and restore mappings. Final experiment results and human audit bundles are not included.',
        )
        print('Commit:', commit.oid, flush=True)
        info = api.repo_info(REPO, repo_type='dataset', revision=commit.oid, files_metadata=True)
    remote = {x.rfilename: x for x in info.siblings}
    failures = [x['path'] for x in records if x['path'] not in remote or not matches_remote(remote[x['path']], x, stage / x['path'])]
    if failures:
        raise RuntimeError('Remote verification failed for: ' + ', '.join(failures))
    receipt = {
        'repo_id': REPO, 'revision': info.sha,
        'url': f'https://huggingface.co/datasets/{REPO}/tree/{info.sha}',
        'verified_at_utc': datetime.now(timezone.utc).isoformat(),
        'file_count': len(records), 'total_bytes': plan['total_bytes'],
        'verification': 'Every release file matched Hub size and LFS SHA-256 or Git blob identity; local staged SHA-256 checked before comparison.',
        'remote_extra_files': sorted(set(remote) - {x['path'] for x in records}),
    }
    (CONTROL / 'upload_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
