"""Independent task export and analysis. Policies never import evaluation outputs."""
from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq

from benchmarks.lmarena_stream.checkpoint import atomic_json
from .contracts import JudgeTask, content_id, validate_judgment
from .freeze import sha256
from .metrics import summarize
from .selection import validate_registration
from .jsonl import read_jsonl


def read_events(directory):
    return read_jsonl(Path(directory) / 'trace.jsonl')


def export_tasks(source, directories, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    tasks, mapping = {}, []
    for directory in directories:
        manifest = json.loads((Path(directory) / 'run_manifest.json').read_text())
        if manifest['dataset_manifest_sha256'] != source.verification['dataset_manifest_sha256']:
            raise ValueError('run belongs to another dataset')
        for e in read_events(directory):
            r = e['request']
            served = JudgeTask(r['query'], r['context_json'], r['temporal_reference'], r['application_scope'], e['answer'])
            ref = JudgeTask(r['query'], r['context_json'], r['temporal_reference'], r['application_scope'],
                            source.references[e['query_id']]['answer'])
            if served.task_id != e['served_task_id'] or ref.task_id != e['reference_task_id']:
                raise ValueError('task text differs from archived identity')
            for kind, task in [('served', served), ('reference', ref)]:
                tasks[task.task_id] = task.payload()
                mapping.append({'event_id': e['event_id'], 'kind': kind, 'task_id': task.task_id,
                                'source_group_id': e['source_group_id']})
    output.mkdir(parents=True)
    # Task data itself contains no method, online verdict, class/proxy or source preference.
    (output / 'tasks.jsonl').write_text(''.join(json.dumps({'task_id': tid, **payload}, ensure_ascii=False) + '\n'
                                                for tid, payload in sorted(tasks.items())))
    (output / 'event-task-map.jsonl').write_text(''.join(json.dumps(m) + '\n' for m in mapping))
    atomic_json(output / 'manifest.json', {'task_count': len(tasks), 'event_exposures': len(mapping) // 2,
                'dataset_manifest_sha256': source.verification['dataset_manifest_sha256'],
                'tasks_sha256': sha256(output / 'tasks.jsonl'), 'mapping_sha256': sha256(output / 'event-task-map.jsonl')})
    return {'tasks': len(tasks), 'events': len(mapping) // 2}


def load_judgments(path):
    path = Path(path)
    rows = pq.read_table(path).to_pylist() if path.suffix == '.parquet' else read_jsonl(path)
    judgments = {}
    for row in rows:
        value = validate_judgment({k: row[k] for k in ('verdict', 'reason', 'rationale', 'evidence')})
        if row['task_id'] in judgments and judgments[row['task_id']] != value:
            raise ValueError('conflicting verdict for a shared task')
        judgments[row['task_id']] = value
    return judgments


def analyze_runs(source, registration, directories, judgments, *, audit=None, inference=True):
    validate_registration(registration)
    events, seeds, records = [], [], []
    method, cid, parameters, environment_id = None, None, None, None
    complete, accounting = True, True
    physical, source_records, split, order_extra, frozen_points_id = 0, [], None, {}, None
    from .runtime import usage_summary
    for directory in directories:
        directory = Path(directory)
        manifest = json.loads((directory / 'run_manifest.json').read_text())
        result = json.loads((directory / 'result.json').read_text())
        body = {k: v for k, v in manifest.items() if k != 'binding'}
        if content_id(body) != manifest['binding'] or result['binding'] != manifest['binding']:
            raise ValueError('run binding changed')
        if manifest['registration_id'] != registration['registration_id'] \
                or manifest['implementation_sha256'] != registration['implementation_sha256'] \
                or manifest['dataset_manifest_sha256'] != registration['dataset_manifest_sha256'] \
                or manifest['dataset_manifest_sha256'] != source.verification['dataset_manifest_sha256']:
            raise ValueError('run/registration/data mismatch')
        if manifest['protocol_id'] != registration['protocol_id'] or (
                registration['protocol_id'] == 'attrsc_lmarena_paper_ai_audit_v2'
                and manifest.get('evaluation_reference') != 'ai_terra'):
            raise ValueError('run evaluation protocol/source differs from registration')
        current_cid = content_id(manifest['parameters'])[:12]
        if method is None:
            method, cid, parameters, split = manifest['method'], current_cid, manifest['parameters'], manifest['split']
            frozen_points_id = manifest['frozen_point_id']
            environment_id = content_id(manifest['runtime_environment'])
        if (manifest['method'], current_cid, manifest['split']) != (method, cid, split) \
                or manifest['frozen_point_id'] != frozen_points_id \
                or content_id(manifest['runtime_environment']) != environment_id \
                or manifest['purpose'] != 'formal' or manifest['parameters'] != registration['configurations'][method][cid]:
            raise ValueError('analysis must pool one registered formal config and split')
        seed = manifest['seed']
        if seed in seeds:
            raise ValueError('duplicate order')
        order = source.order(split, seed)
        rows = read_events(directory)
        usage_path = directory / 'usage.jsonl'
        usage, positions, roles = usage_summary(usage_path) if usage_path.exists() else (
            {'calls': 0, 'input_tokens': 0, 'output_tokens': 0, 'unknown_calls': 0}, {}, [])
        if usage != result['physical_llm_usage']:
            raise ValueError('result does not reconcile with physical billing journal')
        if [e['query_id'] for e in rows] != order[:len(rows)] or len(rows) > len(order) \
                or manifest['order_sha256'] != content_id(order):
            raise ValueError('trace order changed')
        for position, event in enumerate(rows):
            qid = event['query_id']
            row = source.rows[qid]
            expected_request = {k: row[k] for k in ('query_id', 'query', 'context_json', 'temporal_reference', 'application_scope')}
            actual_task = JudgeTask(row['query'], row['context_json'], row['temporal_reference'],
                                    row['application_scope'], event['answer'])
            if event['event_id'] != f'{manifest["binding"]}:{position}' or event['position'] != position \
                    or event['request'] != expected_request or event['source_group_id'] != row['source_group_id'] \
                    or event['baseline_tokens'] != source.tokens[qid]['baseline_tokens'] \
                    or event['reference_task_id'] != source.references[qid]['reference_task_id'] \
                    or event['served_task_id'] != actual_task.task_id or event['answer_sha256'] != content_id(event['answer']) \
                    or (event['kind'] == 'miss' and event['answer'] != source.references[qid]['answer']):
                raise ValueError('trace content differs from frozen event contract')
            event['seed'] = seed
            event['extra_tokens'] = sum(c.get('input_tokens', 0) + c.get('output_tokens', 0) for c in event['costs'])
            receipt = positions.get(position, {})
            paid = receipt.get('input_tokens', 0) + receipt.get('output_tokens', 0)
            if paid < event['extra_tokens']:
                accounting = False
            if paid > event['extra_tokens']:
                event['costs'].append({'category': 'failed_or_replayed_attempt',
                                      'input_tokens': paid - event['extra_tokens'], 'output_tokens': 0})
                event['extra_tokens'] = paid
        complete &= result['status'] == 'COMPLETE' and len(rows) == len(order)
        accounting &= result['accounting_complete'] is True
        order_extra[str(seed)] = usage.get('input_tokens', 0) + usage.get('output_tokens', 0)
        physical += order_extra[str(seed)]
        seeds.append(seed)
        events.extend(rows)
        records.append(result)
        source_records.append({'manifest_sha256': sha256(directory / 'run_manifest.json'),
                               'result_sha256': sha256(directory / 'result.json'),
                               'trace_sha256': sha256(directory / 'trace.jsonl'),
                               'usage_sha256': sha256(usage_path) if usage_path.exists() else None,
                               'usage_by_model_role': roles})
    if not events:
        raise ValueError('no recorded events')
    expected_seeds = registration['config']['selection'][f'{split}_seeds']
    complete &= sorted(seeds) == expected_seeds
    measured = sum(e['extra_tokens'] for e in events)
    # Every actual LLM call must reconcile with its physical receipt journal.
    accounting &= physical == measured or physical > measured  # rolled-back retries remain charged
    summary = summarize(events, judgments, audit=audit, extra_tokens=physical if accounting else None,
                        accounting_complete=bool(accounting), trajectory_complete=bool(complete),
                        inference=inference, bootstrap_replicates=registration['config']['selection']['bootstrap_replicates'],
                        bootstrap_seed=registration['config']['selection']['bootstrap_seed'], order_extra_tokens=order_extra)
    record = {'split': split, 'method': method, 'config_id': cid, 'parameters': parameters,
              'registration_id': registration['registration_id'],
              'dataset_manifest_sha256': registration['dataset_manifest_sha256'], 'seeds': sorted(seeds),
              'implementation_sha256': registration['implementation_sha256'],
              'frozen_points_id': frozen_points_id,
              'runtime_environment_id': environment_id,
              'summary': summary, 'run_artifacts': source_records, 'judgments_sha256': content_id(judgments),
              'audit_sha256': content_id(audit), 'run_accounting': records}
    record['analysis_id'] = content_id(record)
    return record
