"""Reject forged usage, shared sessions and premature C arguments."""
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import json

import pytest

from benchmarks.lmarena_paper.ai_audit import validate_review
from benchmarks.lmarena_paper.contracts import content_id
from benchmarks.lmarena_paper.freeze import sha256
from benchmarks.lmarena_paper.ai_audit import VerifiedTerraAudit
from benchmarks.lmarena_paper.metrics import summarize
from benchmarks.lmarena_paper.selection import register, configurations


def review_fixture(tmp_path):
    task = {'query': '2+2?', 'context': [], 'temporal_reference': 'unknown', 'application_scope': 'arithmetic',
            'answer': '4', 'evidence': [], 'rubric_id': 'answer_validity_v1'}
    registration = {'registration_id': 'reg', 'max_retries': 2, 'max_web_actions': 6}
    (tmp_path / 'prompt-A.txt').write_text('frozen rubric')
    directory = tmp_path / 'attempts/A/P1/attempt-0'
    (directory / 'state/sessions').mkdir(parents=True)
    judgment = {'verdict': 'valid', 'reason': 'numeric', 'rationale': 'Direct addition', 'evidence': []}
    inp = 'frozen rubric\nTASK DATA:\n' + json.dumps({'blind_id': 'P1', **task}, ensure_ascii=False)
    (directory / 'input.txt').write_text(inp)
    usage = {'input_tokens': 30, 'output_tokens': 10, 'reasoning_output_tokens': 2, 'cached_input_tokens': 0}
    events = [{'type': 'thread.started', 'thread_id': 'session'}, {'type': 'turn.completed', 'usage': usage}]
    (directory / 'events.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in events))
    (directory / 'stderr.log').write_text('')
    (directory / 'judgment.json').write_text(json.dumps(judgment))
    (directory / 'state/sessions/rollout.jsonl').write_text(json.dumps({'type': 'turn_context',
        'payload': {'model': 'gpt-6.1-terra', 'effort': 'high', 'cwd': '/audit', 'approval_policy': 'never'}}) + '\n')
    receipt = {'model_requested': 'gpt-6.1-terra', 'effort_requested': 'high', 'usage': usage, 'session_id': 'session',
               'web_actions': [], 'web_receipt_sha256': content_id([]), 'exit_code': 0, 'wall_seconds': 1.,
               'started_at_hkt': '2026-11-06T00:00:00+08:00', 'finished_at_hkt': '2026-11-06T00:00:01+08:00',
               'currency_cost': None}
    for name, key in [('events.jsonl', 'events_sha256'), ('stderr.log', 'stderr_sha256'), ('input.txt', 'input_sha256')]:
        receipt[key] = sha256(directory / name)
    (directory / 'receipt.json').write_text(json.dumps(receipt))
    record = {'task_id': content_id(task), 'role': 'A', 'blind_id': 'P1', 'registration_id': 'reg',
              'accounting_complete': True, 'judgment': judgment, 'attempts': [receipt]}
    (tmp_path / 'audit/A').mkdir(parents=True)
    (tmp_path / 'audit/A/P1.json').write_text(json.dumps(record))
    return task, registration, directory, record


def test_review_checks_raw_config_usage_and_input(tmp_path):
    task, registration, directory, record = review_fixture(tmp_path)
    saved, usage = validate_review(tmp_path, 'P1', task, 'A', registration)
    assert saved['judgment']['verdict'] == 'valid'
    assert usage[0]['reasoning_output_tokens'] == 2
    assert usage[0]['currency_cost'] is None
    (directory / 'input.txt').write_text('method identity or reference leaked')
    with pytest.raises(ValueError, match='blind input'):
        validate_review(tmp_path, 'P1', task, 'A', registration)


def test_missing_or_forged_usage_is_not_accepted_from_complete_flag(tmp_path):
    task, registration, directory, record = review_fixture(tmp_path)
    record['attempts'][0]['usage']['input_tokens'] = 0
    (directory / 'receipt.json').write_text(json.dumps(record['attempts'][0]))
    (tmp_path / 'audit/A/P1.json').write_text(json.dumps(record))
    with pytest.raises(ValueError, match='physical usage'):
        validate_review(tmp_path, 'P1', task, 'A', registration)


def test_different_actual_model_or_effort_is_rejected(tmp_path):
    task, registration, directory, record = review_fixture(tmp_path)
    (directory / 'state/sessions/rollout.jsonl').write_text(json.dumps({'type': 'turn_context',
        'payload': {'model': 'gpt-6.1-sol', 'effort': 'high', 'cwd': '/audit', 'approval_policy': 'never'}}) + '\n')
    with pytest.raises(ValueError, match='actual session model'):
        validate_review(tmp_path, 'P1', task, 'A', registration)


def test_ai_reference_cannot_be_laundered_by_complete_flag():
    from tests.test_lmarena_paper_metrics import event, census
    labels = {'s': 'valid', 'r': 'valid'}
    audit = {**census(labels), 'evaluation_reference': 'ai_terra', 'audit_reference_kind': 'ai_terra'}
    with pytest.raises(ValueError, match='raw A/B/C'):
        summarize([event(1), event(2)], labels, audit=audit, inference=False)
    verified = VerifiedTerraAudit(audit)
    verified['validation'] = {'status': 'VERIFIED', 'evidence_receipt_id': 'fixture-only'}
    result = summarize([event(1), event(2)], labels, audit=verified, inference=False)
    assert result['evaluation_reference'] == 'ai_terra'
    assert result['estimator'] == 'census_ai_terra'


def test_ai_protocol_registration_preserves_eight_methods_and_search_grid(tmp_path):
    config = json.loads((Path(__file__).resolve().parents[1] / 'configs/attrsc_lmarena_paper_runtime_v1.json').read_text())
    before = configurations(config)
    config['protocol_id'] = 'attrsc_lmarena_paper_ai_audit_v2'
    config['evaluation'] = {'evaluation_reference': 'ai_terra', 'audit_reference_kind': 'ai_terra',
                            'model': 'gpt-6.1-terra', 'reasoning_effort': 'high'}
    source = type('Source', (), {'verification': {'dataset_manifest_sha256': 'fixture'},
                                 'order': lambda self, split, seed: [seed]})()
    result = register(source, config, tmp_path / 'registration.json')
    assert result['protocol_id'] == config['protocol_id']
    assert result['configurations'] == before
    assert len(result['configurations']) == 8
    assert {len(v) for v in result['configurations'].values()} == {12}
    config['evaluation']['model'] = 'another-model'
    with pytest.raises(ValueError, match='reference/model/effort'):
        configurations(config)
