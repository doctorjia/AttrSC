import json
from pathlib import Path

import pytest

from benchmarks.lmarena_paper.contracts import JudgeTask, content_id
from benchmarks.lmarena_paper.freeze import sha256
from benchmarks.lmarena_stream.checkpoint import CheckpointStore, atomic_json
from scripts.collect_attrsc_calibration_pool import Pool, audit_tags


def fixture(tmp_path):
    task = JudgeTask('用户\u2028问题', '[]', '', '', '共同答案')
    rows = {qid: {'query_id': qid, 'query': task.query, 'context_json': '[]', 'temporal_reference': '',
                  'application_scope': '', 'source_group_id': 'group', 'split': 'calibration'} for qid in (10, 20)}
    source = type('Source', (), {'rows': rows,
        'references': {q: {'answer': task.answer, 'reference_task_id': task.task_id} for q in rows},
        'tokens': {q: {'baseline_tokens': 7} for q in rows},
        'order': lambda self, split, seed: [10, 20]})()
    reg = {'protocol_id': 'attrsc_lmarena_paper_ai_audit_v2', 'registration_id': 'unit-registration',
           'implementation_sha256': 'unit-source', 'dataset_manifest_sha256': 'unit-data'}
    directory = tmp_path / 'run'
    directory.mkdir()
    job = {'output': str(directory), 'method': 'gptcache', 'config_id': 'unit-config',
           'parameters': {'cosine_threshold': .82}, 'seed': 142, 'order_sha256': content_id([10, 20])}
    manifest = {**reg, **{k: job[k] for k in ('method', 'parameters', 'seed', 'order_sha256')},
                'purpose': 'formal', 'split': 'calibration', 'evaluation_reference': 'ai_terra'}
    manifest['binding'] = content_id(manifest)
    atomic_json(directory / 'run_manifest.json', manifest)
    atomic_json(directory / 'result.json', {'status': 'RUNNING', 'binding': manifest['binding']})
    events = [{'query_id': qid, 'position': i, 'event_id': f'{manifest["binding"]}:{i}',
               'request': {k: row[k] for k in ('query_id', 'query', 'context_json', 'temporal_reference', 'application_scope')},
               'source_group_id': 'group', 'baseline_tokens': 7, 'kind': 'miss' if i == 0 else 'hit',
               'answer': task.answer, 'answer_sha256': content_id(task.answer),
               'served_task_id': task.task_id, 'reference_task_id': task.task_id}
              for i, (qid, row) in enumerate(rows.items())]
    pool = Pool(tmp_path / 'pool.sqlite', {'unit': True})
    pool.add_common(source, reg['registration_id'])
    return source, reg, job, manifest, events, pool


def commit(job, manifest, events):
    directory = Path(job['output'])
    path = directory / 'trace.jsonl'
    path.write_text(''.join(json.dumps(e, ensure_ascii=False) + '\n' for e in events))
    store = CheckpointStore(directory / 'checkpoints', manifest['binding'], reserve_bytes=0)
    store.save({'engine': {'cursor': len(events)}, 'policy': {}, 'seen_queries': {}, 'trace_bytes': path.stat().st_size})


def test_dedup_keeps_all_exposures_and_common_baseline_separate(tmp_path):
    source, reg, job, manifest, events, pool = fixture(tmp_path)
    commit(job, manifest, events)
    assert pool.ingest(source, reg, job) == 2
    assert pool.ingest(source, reg, job) == 0
    state = pool.status(288)
    assert state['unique_tasks'] == 1
    assert state['exposures'] == {'common_no_cache': 6, 'paired_reference': 2, 'served': 2}
    assert pool.db.execute("SELECT SUM(baseline_tokens) FROM exposures WHERE role='common_no_cache'").fetchone()[0] == 42
    assert pool.db.execute("SELECT SUM(baseline_tokens) FROM exposures WHERE role='served'").fetchone()[0] == 14
    destination = tmp_path / 'blind.jsonl'
    pool.export_tasks(destination)
    with destination.open(newline='\n') as stream: exported = [json.loads(line) for line in stream]
    assert len(exported) == 1 and exported[0]['query'] == '用户\u2028问题'
    assert set(exported[0]) == {'task_id', 'query', 'context', 'temporal_reference', 'application_scope', 'answer', 'evidence', 'rubric_id'}


def test_torn_tail_ignored_until_commit_then_delta_is_idempotent(tmp_path):
    source, reg, job, manifest, events, pool = fixture(tmp_path)
    commit(job, manifest, events[:1])
    with (Path(job['output']) / 'trace.jsonl').open('ab') as stream: stream.write(b'{"uncommitted":')
    assert pool.ingest(source, reg, job) == 1
    commit(job, manifest, events)
    assert pool.ingest(source, reg, job) == 1
    assert pool.ingest(source, reg, job) == 0
    assert pool.status(288)['committed_formal_events'] == 2


def test_corrupt_delta_rolls_back_entire_database_transaction(tmp_path):
    source, reg, job, manifest, events, pool = fixture(tmp_path)
    events[1]['baseline_tokens'] = 999
    commit(job, manifest, events)
    with pytest.raises(ValueError, match='frozen request'):
        pool.ingest(source, reg, job)
    assert pool.status(288)['committed_formal_events'] == 0
    assert pool.db.execute('SELECT COUNT(*) FROM runs').fetchone()[0] == 0
    events[1]['baseline_tokens'] = 7
    commit(job, manifest, events)
    assert pool.ingest(source, reg, job) == 2


def test_collected_prefix_mutation_and_cross_source_task_alias_rejected(tmp_path):
    source, reg, job, manifest, events, pool = fixture(tmp_path)
    commit(job, manifest, events)
    pool.ingest(source, reg, job)
    path = Path(job['output']) / 'trace.jsonl'
    path.write_bytes(path.read_bytes().replace(b'group', b'other', 1))
    with pytest.raises(ValueError, match='prefix changed'):
        pool.ingest(source, reg, job)
    task = JudgeTask('用户\u2028问题', '[]', '', '', '共同答案')
    with pytest.raises(ValueError, match='ownership conflict'):
        with pool.db: pool.task(task, 'other-source')
    assert pool.status(288)['unique_tasks'] == 1


def test_complete_flag_requires_controller_receipt_and_never_means_audit_done(tmp_path):
    source, reg, job, manifest, events, pool = fixture(tmp_path)
    commit(job, manifest, events)
    directory = Path(job['output'])
    atomic_json(directory / 'result.json', {'status': 'COMPLETE', 'binding': manifest['binding'],
        'accounting_complete': True, 'cursor': 2, 'artifacts': {'trace.jsonl': sha256(directory / 'trace.jsonl')}})
    pool.ingest(source, reg, job)
    assert pool.status(1)['complete_raw_runs'] == 0
    receipt = {'status': 'COMPLETE_RAW_TRAJECTORY', 'job_id': content_id(job), 'result': {'binding': manifest['binding']}}
    receipt['receipt_id'] = content_id(receipt)
    done = tmp_path / 'unit-completion-receipt.json'
    atomic_json(done, receipt)
    pool.ingest(source, reg, job, job_receipt=done)
    state = pool.status(1)
    assert state['status'] == 'RAW_FRAME_COMPLETE_NOT_AUDIT_REGISTERED'
    assert not state['audit_sample_frozen'] and not state['selection_complete'] and state['formal_Terra_labels'] == 0


def test_private_tag_compaction_preserves_candidate_and_program_content_identity():
    answer = 'candidate text ' * 10000
    program = {'source': 'def answer(x): return x\n' * 100, 'bootstrap': False}
    tags = json.loads(audit_tags({'audit': {'candidate': {'entry_id': 'e1', 'origin_query_id': 10, 'answer': answer},
        'cached_query': 'old query', 'program': program, 'reason': 'program_output'}, 'served_kind': 'program_output'}))
    assert len(json.dumps(tags)) < 1000
    assert tags['audit']['candidate'] == {'entry_id': 'e1', 'origin_query_id': 10, 'answer_sha256': content_id(answer)}
    assert tags['audit']['program_sha256'] == content_id(program)
    assert tags['audit']['reason'] == 'program_output' and tags['full_provenance'].endswith('event_id')
