"""The completed Terra path is exercised with paid calls and writes blocked."""
import json
from pathlib import Path

import pytest

from benchmarks.lmarena_paper.contracts import content_id
from benchmarks.lmarena_paper.freeze import sha256
from benchmarks.lmarena_paper.selection import configurations
from benchmarks.lmarena_stream.checkpoint import atomic_json
from scripts import verify_attrsc_terra_completed_resume as resume
from tests.test_lmarena_paper_ai_audit import review_fixture


@pytest.fixture
def completed(tmp_path, monkeypatch):
    pilot, judges = tmp_path / 'pilot', tmp_path / 'judges'
    pilot.mkdir()
    task, original, _, saved = review_fixture(pilot)
    original['executor_sha256'] = sha256(Path(resume.terra.__file__))
    atomic_json(pilot / 'registration.json', original)
    atomic_json(pilot / 'schema.json', {})
    for role in resume.terra.ROLE:
        if role != 'A':
            (pilot / f'prompt-{role}.txt').write_text('fixture unused prompt')
    (pilot / 'audit/tasks.jsonl').write_text(json.dumps({'task_id': saved['task_id'], **task}) + '\n')
    (pilot / 'private').mkdir()
    atomic_json(pilot / 'private/blind-map.json', {'P1': saved['task_id']})
    for name in ('primary_judge', 'secondary_judge'):
        (judges / name).mkdir(parents=True)
        for filename in ('judge_manifest.json', 'judgments.jsonl', 'offline-usage.jsonl', 'offline-cost.json'):
            atomic_json(judges / name / filename, {})
    raw = {'status': 'VERIFIED', 'protocol_id': 'attrsc_lmarena_paper_ai_audit_v2',
           'registration_id': original['registration_id'], 'unique_sessions': 1, 'tasks': 1}
    stored = {**raw, 'receipt_id': content_id(raw)}
    atomic_json(pilot / 'audit/receipt.json', stored)
    usage = [{'role': 'A', 'blind_id': 'P1', 'session_id': 'session'}]
    monkeypatch.setattr(resume, 'verify_pilot', lambda *args: (raw, usage))
    config = json.loads((resume.ROOT / 'configs/attrsc_lmarena_paper_runtime_v1.json').read_text())
    config['protocol_id'] = raw['protocol_id']
    config['evaluation'] = {'evaluation_reference': 'ai_terra', 'audit_reference_kind': 'ai_terra',
        'model': 'gpt-6.1-terra', 'reasoning_effort': 'high',
        'pilot_receipt_path': str(pilot / 'audit/receipt.json'),
        'pilot_receipt_sha256': sha256(pilot / 'audit/receipt.json')}
    new = {'config': config, 'configurations': configurations(config),
           'implementation_sha256': 'fixture-new-source', 'protocol_id': raw['protocol_id']}
    new['registration_id'] = content_id(new)
    registration = tmp_path / 'new-registration.json'
    atomic_json(registration, new)
    return pilot, judges, registration, tmp_path / 'resume.json'


def test_completed_resume_reuses_original_identity_without_calls_or_mutation(completed):
    pilot, judges, registration, output = completed
    before = resume.immutable_evidence(pilot, judges, registration)
    receipt = resume.verify_completed_resume(*completed)
    assert receipt['status'] == 'VERIFIED_NO_REPLAYED_CALLS'
    assert receipt['completed_role_results'] == receipt['raw_session_count'] == 1
    assert receipt['original_registration_id'] == 'reg'
    assert receipt['new_registration_id'] != 'reg'
    assert receipt['replayed_calls'] == 0 and receipt['evidence_writes_blocked']
    assert receipt['evidence'] == before == resume.immutable_evidence(pilot, judges, registration)
    assert resume.read(output) == receipt


@pytest.mark.parametrize('entry', ['subprocess', 'write', 'mkdir'])
def test_completed_resume_fails_closed_before_any_replay_or_write(completed, monkeypatch, entry):
    pilot, judges, registration, output = completed
    before = resume.immutable_evidence(pilot, judges, registration)
    def bad_review(*args, **kwargs):
        if entry == 'subprocess':
            resume.terra.subprocess.Popen(['paid-cli-must-not-start'])
        elif entry == 'write':
            (pilot / 'audit/A/P1.json').write_text('changed')
        else:
            (pilot / 'new-attempt').mkdir()
    monkeypatch.setattr(resume.terra, 'review', bad_review)
    with pytest.raises(RuntimeError, match='paid call or evidence mutation'):
        resume.verify_completed_resume(*completed)
    assert not output.exists()
    assert before == resume.immutable_evidence(pilot, judges, registration)


def test_missing_completed_result_cannot_trigger_a_new_review(completed):
    (completed[0] / 'audit/A/P1.json').unlink()
    with pytest.raises(ValueError, match='completed roles'):
        resume.verify_completed_resume(*completed)
    assert not completed[3].exists()


def test_output_cannot_be_written_into_original_pilot(completed):
    with pytest.raises(ValueError, match='outside the original'):
        resume.verify_completed_resume(*completed[:3], completed[0] / 'new-proof.json')


def test_new_registration_must_bind_original_pilot_receipt(completed):
    new = resume.read(completed[2])
    new['config']['evaluation']['pilot_receipt_sha256'] = 'wrong'
    new['registration_id'] = content_id({k: v for k, v in new.items() if k != 'registration_id'})
    atomic_json(completed[2], new)
    with pytest.raises(ValueError, match='retain the verified'):
        resume.verify_completed_resume(*completed)
