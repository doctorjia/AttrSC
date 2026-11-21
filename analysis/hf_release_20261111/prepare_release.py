"""Prepare only the approved AnswerReuse-Arena release files; never uploads."""
from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parents[2]
CONTROL = Path(__file__).resolve().parent
STAGE = ROOT / 'results/hf_release_20261111/upload'
INVENTORY = ROOT / 'analysis/public_release_inventory_20261111'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def main():
    validation = json.loads((CONTROL / 'payload_validation.json').read_text())
    assert validation['status'] == 'passed', 'Payload validation must pass before staging'
    STAGE.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader((INVENTORY / 'local_data_upload_confirmed.csv').open(encoding='utf-8-sig')))
    construction = json.loads((INVENTORY / 'construction_manifest.json').read_text())
    construction_paths = {x['local_path']: x['proposed_hf_path'] for x in construction['files']}
    expected = {x['local_path']: x['sha256'] for x in construction['files']}
    core = json.loads((ROOT / 'data/AnswerReuse-Arena/dataset_manifest.json').read_text())
    for record in core['outputs'].values():
        expected['data/AnswerReuse-Arena/' + Path(record['path']).name] = record['sha256']
    paper = json.loads((ROOT / 'results/attrsc_lmarena_paper_v1/data/dataset_manifest.json').read_text())
    for name, record in paper['files'].items():
        expected['results/attrsc_lmarena_paper_v1/data/' + name] = record['sha256']
    for record in paper['source_files'] + paper['embedding_files']:
        source = Path(record['path']).relative_to(ROOT).as_posix().replace('data/attrsc_LMArena/', 'data/AnswerReuse-Arena/')
        expected[source] = record['sha256']
    approved = []
    prefixes = {
        'answerreuse_core': ('data/AnswerReuse-Arena/', 'benchmark/'),
        'paper_prepared': ('results/attrsc_lmarena_paper_v1/data/', 'paper/'),
        'query_embeddings': ('results/attrsc_lmarena_six_caches/shared/', 'evaluation_embeddings/'),
        'cleaned_qa': ('data/lmarena_arena_human_preference_140k_qa/', 'construction/source_qa/'),
    }
    for row in rows:
        group, local = row['group'], row['local_path']
        if group in prefixes:
            old, new = prefixes[group]
            assert local.startswith(old)
            remote = new + local[len(old):]
        elif group == 'construction_reproduction':
            remote = construction_paths[local]
        elif group == 'construction_mining_manifest':
            remote = 'construction/provenance/mining_manifest.json'
        else:
            continue
        approved.append((local, remote, local))
    approved.extend([
        ('data/lmarena_arena_human_preference_140k_qa/qdrant_qwen3_embedding_8b/import_manifest.json',
         'construction/provenance/import_manifest.json',
         'data/lmarena_arena_human_preference_140k_qa/qdrant_qwen3_embedding_8b/import_manifest.json'),
        ('analysis/hf_release_20261111/reference_schema.parquet', 'construction/reference_schema.parquet',
         'data/AnswerReuse-Arena/reference_schema.parquet'),
    ])
    for name in ('README.md', 'LICENSE.md', 'upstream_sources.json', 'source_downloads.md',
                 'payload_validation.json', 'restore.py'):
        approved.append(('analysis/hf_release_20261111/' + name, name, None))
    paths = [x[1] for x in approved]
    assert len(paths) == len(set(paths)), 'duplicate target paths'
    records, restore = [], []
    for local, remote, target in approved:
        src, dst = ROOT / local, STAGE / remote
        assert src.is_file(), f'Missing release input: {local}'
        before = src.stat()
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        sha = digest(dst)
        after = src.stat()
        assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), f'Source changed: {local}'
        if local in expected:
            assert sha == expected[local], f'Frozen SHA mismatch: {local}'
        item = {'path': remote, 'bytes': dst.stat().st_size, 'sha256': sha,
                'component': remote.split('/')[0] if '/' in remote else 'release_metadata'}
        records.append(item)
        if target:
            restore.append({**item, 'local_path': target})
        print(f'Prepared {remote}: {item["bytes"]} bytes', flush=True)
    write_json(STAGE / 'restore_map.json', {
        'schema_version': 1,
        'target': 'AttrSC repository root',
        'note': 'Paths are repository-relative. Original frozen manifests retain historical absolute paths; use a new local preparation and registration when relocation changes identity.',
        'files': restore,
    })
    p = STAGE / 'restore_map.json'
    records.append({'path': p.name, 'bytes': p.stat().st_size, 'sha256': digest(p), 'component': 'release_metadata'})
    write_json(STAGE / 'release_manifest.json', {
        'schema_version': 1, 'repo_id': 'DoctorJia/AnswerReuse-Arena',
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'contents': 'Frozen benchmark, paper preparation inputs, evaluation embeddings, construction supplement and provenance; no final experiment result or completed human audit bundle.',
        'files': sorted(records, key=lambda x: x['path']),
        'total_listed_bytes': sum(x['bytes'] for x in records),
        'hash_scope': 'All payload and documentation files except release_manifest.json and SHA256SUMS. SHA256SUMS additionally covers release_manifest.json; repository revision identifies the complete release.',
    })
    p = STAGE / 'release_manifest.json'
    records.append({'path': p.name, 'bytes': p.stat().st_size, 'sha256': digest(p), 'component': 'release_metadata'})
    (STAGE / 'SHA256SUMS').write_text(''.join(f'{x["sha256"]}  {x["path"]}\n' for x in sorted(records,key=lambda x:x['path'])))
    p = STAGE / 'SHA256SUMS'
    records.append({'path': p.name, 'bytes': p.stat().st_size, 'sha256': digest(p), 'component': 'release_metadata'})
    actual = {p.relative_to(STAGE).as_posix() for p in STAGE.rglob('*') if p.is_file()}
    assert actual == {x['path'] for x in records}, f'Unexpected staging files: {actual - {x["path"] for x in records}}'
    write_json(CONTROL / 'upload_plan.json', {'repo_id': 'DoctorJia/AnswerReuse-Arena', 'stage': str(STAGE),
                                           'files': records, 'total_bytes': sum(x['bytes'] for x in records)})
    print(json.dumps({'files': len(records), 'total_bytes': sum(x['bytes'] for x in records), 'stage': str(STAGE)}))


if __name__ == '__main__':
    main()
