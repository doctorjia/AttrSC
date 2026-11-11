"""Verify the isolated Terra protocol and its immutable evidence, never policy input."""
from __future__ import annotations

from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path

import numpy as np

from .contracts import content_id, validate_judgment
from .freeze import sha256
from .jsonl import read_jsonl

PROTOCOL = 'attrsc_lmarena_paper_ai_audit_v2'
MODEL = 'gpt-6.1-terra'
ROLES = ('A', 'B', 'C_initial', 'C_final')


def read(path):
    return json.loads(Path(path).read_text())


def qc_uniform(task):
    return int(content_id([20261106, 'terra_agreement_qc', task])[:16], 16) / 2**64


def registered_inputs(directory):
    directory = Path(directory)
    registration = read(directory / 'registration.json')
    if content_id({k: v for k, v in registration.items() if k != 'registration_id'}) != registration['registration_id']:
        raise ValueError('Terra registration identity changed')
    if registration.get('protocol_id') != PROTOCOL or registration.get('evaluation_reference') != 'ai_terra' \
            or registration.get('audit_reference_kind') != 'ai_terra' \
            or registration.get('model_requested') != MODEL or registration.get('effort_requested') != 'high':
        raise ValueError('unapproved audit reference/model identity')
    for relative, key in [('audit/tasks.jsonl', 'tasks_sha256'), ('private/frame.jsonl', 'frame_sha256'),
                          ('private/source-design.json', 'source_design_sha256'), ('schema.json', 'schema_sha256')]:
        if sha256(directory / relative) != registration[key]:
            raise ValueError('registered Terra inputs changed: ' + relative)
    for role in ROLES:
        if sha256(directory / f'prompt-{role}.txt') != registration['prompt_sha256'][role]:
            raise ValueError('registered Terra prompt changed')
    task_rows = read_jsonl(directory / 'audit/tasks.jsonl')
    tasks = {row['task_id']: {k: v for k, v in row.items() if k != 'task_id'} for row in task_rows}
    frame = {row['task_id']: row for row in read_jsonl(directory / 'private/frame.jsonl')}
    blind = read(directory / 'private/blind-map.json')
    if len(tasks) != len(task_rows) or len(tasks) != registration['sample_tasks'] \
            or set(blind.values()) != set(tasks) or len(blind) != len(tasks) \
            or set(tasks) != {tid for tid, row in frame.items() if row['selected']}:
        raise ValueError('Terra sample/identity coverage changed')
    design = read(directory / 'private/source-design.json')
    for tid, payload in tasks.items():
        if content_id(payload) != tid:
            raise ValueError('blind task payload changed')
    for tid, row in frame.items():
        if not row['strata'] or any(s not in design['strata'] for s in row['strata']):
            raise ValueError('missing probability-design membership')
        expected = 1 - math.prod(1 - design['strata'][s]['n'] / design['strata'][s]['N'] for s in row['strata'])
        if not math.isclose(row['pi'], expected, rel_tol=1e-12, abs_tol=1e-12) or not 0 < row['pi'] <= 1 \
                or row['qc_u'] != qc_uniform(tid) or row['qc_eligible'] != (qc_uniform(tid) < .1):
            raise ValueError('union probability or preallocated QC identity changed')
    return registration, tasks, frame, blind


def validate_review(directory, blind, task, role, registration, *, arguments=None):
    directory = Path(directory)
    path = directory / 'audit' / role / f'{blind}.json'
    record = read(path)
    if record['task_id'] != content_id(task) or record['role'] != role or record['blind_id'] != blind \
            or record['registration_id'] != registration['registration_id'] or record['accounting_complete'] is not True:
        raise ValueError('review role/task/registration/accounting mismatch')
    validate_judgment(record['judgment'])
    visible = {'blind_id': blind, **task}
    text = (directory / f'prompt-{role}.txt').read_text() + '\nTASK DATA:\n' + json.dumps(visible, ensure_ascii=False)
    if arguments is not None:
        text += '\nANONYMOUS REVIEW ARGUMENTS:\n' + json.dumps(arguments, ensure_ascii=False)
    receipts = []
    if not 1 <= len(record['attempts']) <= registration['max_retries'] + 1:
        raise ValueError('attempt coverage or finite retry rule violated')
    for index, receipt in enumerate(record['attempts']):
        attempt = directory / 'attempts' / role / blind / f'attempt-{index}'
        if read(attempt / 'receipt.json') != receipt or (attempt / 'input.txt').read_text() != text:
            raise ValueError('attempt receipt or blind input differs from archived role')
        for name, key in [('events.jsonl', 'events_sha256'), ('stderr.log', 'stderr_sha256'), ('input.txt', 'input_sha256')]:
            if sha256(attempt / name) != receipt[key]:
                raise ValueError('immutable attempt artifact changed')
        if receipt['model_requested'] != MODEL or receipt['effort_requested'] != 'high' or receipt['usage'] is None:
            raise ValueError('missing or different model/usage identity')
        events = read_jsonl(attempt / 'events.jsonl')
        end = [e for e in events if e.get('type') == 'turn.completed']
        if len(end) != 1 or end[0]['usage'] != receipt['usage']:
            raise ValueError('physical usage does not match raw completed-turn receipt')
        if not any(e.get('type') == 'thread.started' and e['thread_id'] == receipt['session_id'] for e in events):
            raise ValueError('missing raw session identity')
        usage = receipt['usage']
        if any(type(usage.get(k)) is not int or usage[k] < 0 for k in ('input_tokens', 'output_tokens')):
            raise ValueError('invalid physical token usage')
        contexts = []
        for rollout in (attempt / 'state/sessions').rglob('*.jsonl'):
            contexts.extend(e['payload'] for e in read_jsonl(rollout) if e.get('type') == 'turn_context')
        if not contexts or any(c.get('model') != MODEL or c.get('effort') != 'high' or c.get('cwd') != '/audit'
                               or c.get('approval_policy') != 'never' for c in contexts):
            raise ValueError('actual session model/effort/isolation differs from registration')
        web = [e['item'] for e in events if e.get('type') == 'item.completed' and e.get('item', {}).get('type') == 'web_search']
        if web != receipt['web_actions'] or content_id(web) != receipt['web_receipt_sha256'] \
                or len(web) > registration['max_web_actions']:
            raise ValueError('evidence tool identity/budget mismatch')
        if index == len(record['attempts']) - 1 and receipt['exit_code'] == 0:
            if validate_judgment(read(attempt / 'judgment.json')) != record['judgment']:
                raise ValueError('saved judgment differs from raw role output')
        receipts.append({'blind_id': blind, 'task_id': record['task_id'], 'role': role, 'attempt': index,
            'session_id': receipt['session_id'], 'input_tokens': usage['input_tokens'], 'output_tokens': usage['output_tokens'],
            'cached_input_tokens': usage.get('cached_input_tokens'), 'reasoning_output_tokens': usage.get('reasoning_output_tokens'),
            'wall_seconds': receipt['wall_seconds'], 'started_at_hkt': receipt['started_at_hkt'],
            'finished_at_hkt': receipt['finished_at_hkt'], 'web_actions': len(web), 'web_receipts': web,
            'currency_cost': receipt['currency_cost'], 'source_receipt_sha256': sha256(attempt / 'receipt.json')})
    return record, receipts


def verify_pilot(directory, judges_directory, *, primary_tasks_path=None):
    """No acceptance is inferred from a status flag: verify raw identities and receipts."""
    directory, judges_directory = Path(directory), Path(judges_directory)
    registration, tasks, frame, blind = registered_inputs(directory)
    committed = set(p.stem for p in (directory / 'audit/final').glob('*.json'))
    if committed - set(blind):
        raise ValueError('unexpected final review')
    if len(committed) != len(tasks):
        return {'status': 'PENDING', 'completed': len(committed), 'expected': len(tasks)}
    usage, finals, sessions = [], {}, set()
    for bid, tid in blind.items():
        a, ar = validate_review(directory, bid, tasks[tid], 'A', registration)
        b, br = validate_review(directory, bid, tasks[tid], 'B', registration)
        usage += ar + br
        av, bv = a['judgment']['verdict'], b['judgment']['verdict']
        route = 'disagreement_or_unresolved' if av != bv or 'unresolved' in (av, bv) else 'agreement_qc' if frame[tid]['qc_eligible'] else None
        chosen = a
        if route:
            initial, ir = validate_review(directory, bid, tasks[tid], 'C_initial', registration)
            chosen, cr = validate_review(directory, bid, tasks[tid], 'C_final', registration,
                arguments={'independent_initial': initial['judgment'], 'review_1': a['judgment'], 'review_2': b['judgment']})
            if datetime.fromisoformat(initial['finished_at_hkt']) > datetime.fromisoformat(cr[0]['started_at_hkt']):
                raise ValueError('C arguments exposed before independent initial judgment committed')
            usage += ir + cr
        final = read(directory / 'audit/final' / f'{bid}.json')
        if {k: final[k] for k in ('verdict', 'reason', 'rationale', 'evidence')} != chosen['judgment'] \
                or final['task_id'] != tid or final['C_route'] != route or final['pi'] != frame[tid]['pi'] \
                or final['label_source'] != ('C' if route else 'AB_agreement') \
                or final.get('evaluation_reference') != 'ai_terra' or final.get('audit_reference_kind') != 'ai_terra':
            raise ValueError('final label/source/routing differs from isolated judgments')
        finals[tid] = final
    for row in usage:
        if row['session_id'] in sessions:
            raise ValueError('roles or tasks reused a session')
        sessions.add(row['session_id'])
    from .runtime import usage_summary
    judges = {}
    for name in ('primary_judge', 'secondary_judge'):
        path = judges_directory / name
        manifest = read(path / 'judge_manifest.json')
        rows = read_jsonl(path / 'judgments.jsonl')
        expected_tasks, expected_hash = tasks, registration['tasks_sha256']
        if name == 'primary_judge' and primary_tasks_path is not None:
            population = read_jsonl(primary_tasks_path)
            expected_tasks = {r['task_id']: {k: v for k, v in r.items() if k != 'task_id'} for r in population}
            expected_hash = sha256(Path(primary_tasks_path))
            if len(expected_tasks) != len(population) or any(content_id(v) != t for t, v in expected_tasks.items()) \
                    or any(expected_tasks.get(t) != v for t, v in tasks.items()):
                raise ValueError('primary population task payload differs from audit sample')
        if manifest['tasks_sha256'] != expected_hash or {r['task_id'] for r in rows} != set(expected_tasks) \
                or len(rows) != len(expected_tasks):
            raise ValueError('J/J2 did not score exactly the same task sample')
        for row in rows:
            validate_judgment({k: row[k] for k in ('verdict', 'reason', 'rationale', 'evidence')})
            if row['judge_identity'] != manifest['judge_identity']:
                raise ValueError('judge model/tokenizer identity changed')
        actual = usage_summary(path / 'offline-usage.jsonl')[0]
        if actual != read(path / 'offline-cost.json') or actual['unknown_calls']:
            raise ValueError('J/J2 physical usage incomplete or irreconcilable')
        judges[name] = {'rows': {r['task_id']: r for r in rows}, 'usage': actual,
                        'manifest_sha256': sha256(path / 'judge_manifest.json'),
                        'judgments_sha256': sha256(path / 'judgments.jsonl')}
    result = {'status': 'VERIFIED', 'protocol_id': PROTOCOL, 'evaluation_reference': 'ai_terra',
        'audit_reference_kind': 'ai_terra', 'registration_id': registration['registration_id'],
        'tasks': len(tasks), 'frame_tasks': len(frame), 'unique_sessions': len(sessions),
        'roles': dict(Counter(r['role'] for r in usage)),
        'C_routes': dict(Counter(r['C_route'] or 'AB_agreement' for r in finals.values())),
        'verdicts': dict(Counter(r['verdict'] for r in finals.values())),
        'physical_usage': {k: sum(r.get(k) or 0 for r in usage) for k in
                           ('input_tokens', 'output_tokens', 'cached_input_tokens', 'reasoning_output_tokens', 'web_actions')},
        'currency_cost': None, 'currency_cost_status': 'NOT_EXPOSED_BY_SUBSCRIPTION_CLI',
        'J_usage': {name: value['usage'] for name, value in judges.items()},
        'finals_sha256': content_id(finals), 'usage_sha256': content_id(usage),
        'checks': {'blind_input_identity': True, 'A_B_new_sessions': True, 'C_initial_before_arguments': True,
            'preallocated_QC': True, 'union_pi': True, 'physical_usage': True, 'same_J_J2_sample': True},
        'scope': 'calibration engineering pilot only; no formal selection or population-risk claim'}
    return result, usage, finals, judges, frame


class VerifiedTerraAudit(dict):
    """Created only after verifying task, role, model and physical evidence files."""


def load_ai_audit(path):
    """External complete=true cannot substitute for actual A/B/C evidence."""
    document = read(path)
    if document.get('audit_reference_kind') != 'ai_terra' or document.get('evaluation_reference') != 'ai_terra':
        raise ValueError('AI protocol requires explicit ai_terra audit source')
    checked = verify_pilot(document['terra_directory'], document['judges_directory'],
                           primary_tasks_path=document.get('primary_tasks_path'))
    if isinstance(checked, dict):
        raise ValueError('Terra audit is not fully scored')
    verified, _, finals, _, frame = checked
    if set(document['frame']) != set(frame) or set(document['sample']) != set(finals):
        raise ValueError('analysis audit frame/sample differs from verified Terra protocol')
    for tid, row in document['frame'].items():
        if row['pi'] != frame[tid]['pi']:
            raise ValueError('analysis audit probability differs from registered union pi')
    for tid, judgment in document['sample'].items():
        if (judgment if isinstance(judgment, str) else judgment['verdict']) != finals[tid]['verdict']:
            raise ValueError('analysis labels differ from immutable final Terra labels')
    result = VerifiedTerraAudit(document)
    result['validation'] = {'status': 'VERIFIED', 'protocol_id': PROTOCOL,
        'registration_id': verified['registration_id'], 'evidence_receipt_id': content_id(verified),
        'tasks': verified['tasks'], 'unique_sessions': verified['unique_sessions']}
    return result


def pilot_budget(verified, usage, finals, judges, frame):
    """Measured pilot costs and descriptive residuals, not formal precision guarantees."""
    n = len(finals)
    groups = {g for row in frame.values() if row['selected'] for g in row['source_groups']}
    residuals = {}
    for name, value in judges.items():
        residuals[name] = {}
        for side in ('low', 'high'):
            def indicator(v):
                return int(v == 'valid' or (side == 'high' and v == 'unresolved'))
            diffs = np.array([indicator(finals[t]['verdict']) - indicator(value['rows'][t]['verdict']) for t in finals])
            residuals[name][side] = {'mean': float(diffs.mean()), 'sample_variance': float(diffs.var(ddof=1)),
                'status': 'DESCRIPTIVE_SELECTED_TASK_RESIDUALS; not a design/cluster variance estimator'}
    roles = {}
    for role in ROLES:
        rows = [r for r in usage if r['role'] == role]
        times = [r['wall_seconds'] for r in rows]
        roles[role] = {'executions': len(rows), 'wall_seconds_sum': sum(times),
            'wall_seconds_p50': float(np.median(times)) if times else None,
            'wall_seconds_p95': float(np.quantile(times, .95)) if times else None,
            'input_tokens': sum(r['input_tokens'] for r in rows), 'output_tokens': sum(r['output_tokens'] for r in rows),
            'web_actions': sum(r['web_actions'] for r in rows)}
    return {'protocol_id': PROTOCOL, 'status': 'PILOT_MEASURED_FORMAL_QUOTAS_PENDING', 'unique_tasks': n,
        'source_groups_in_sample': len(groups), 'roles': roles, 'residuals': residuals,
        'total_tokens': verified['physical_usage'], 'currency_cost': None,
        'currency_cost_status': verified['currency_cost_status'], 'final_verdicts': verified['verdicts'],
        'C_route_fraction': sum(1 for r in finals.values() if r['C_route']) / n,
        'tokens_per_unique_task': (verified['physical_usage']['input_tokens'] + verified['physical_usage']['output_tokens']) / n,
        'human_annotation_hours': 0,
        'formal_design_requirements': ['actual calibration task/source frame', 'nine-source task-union probabilities',
            'paired/source-group precision budget', '2000 joint source/design replicate weights', 'test quotas frozen before test scoring'],
        'limitations': ['same-model correlated errors are not sampling uncertainty',
                       'subscription currency/credits not returned; never impute zero',
                       'historical failed/preflight runs are separate diagnostic costs, not zero-cost accepted work']}
