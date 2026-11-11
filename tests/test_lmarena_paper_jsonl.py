"""Literal Unicode separators must survive the whole evaluation/export path."""
import json
import pytest
from benchmarks.lmarena_paper.jsonl import read_jsonl
from benchmarks.lmarena_paper.evaluation import read_events, load_judgments
from benchmarks.lmarena_paper.runtime import finalize_artifacts
from scripts.run_attrsc_terra_pilot import qc_uniform, sandbox_command
from scripts import run_attrsc_terra_pilot as terra


def test_literal_unicode_and_newline_boundaries_in_final_export(tmp_path):
    text = 'literal\u0085next\u2028paragraph\u2029end'
    event = {'query_id': 7, 'event_id': 'one', 'request': {'query': text}, 'answer': text,
             'answer_sha256': 'hash', 'served_kind': 'cached', 'served_task_id': 'served',
             'reference_task_id': 'ref', 'audit': {'reason': 'fixture'}, 'lookup_seconds': .1, 'audit_hash_seconds': .2,
             'update_seconds': .3, 'online_seconds': .4, 'report': {'memory': {}}}
    path = tmp_path / 'trace.jsonl'
    path.write_text(json.dumps(event, ensure_ascii=False) + '\n')
    assert read_jsonl(path) == read_events(tmp_path) == [event]
    assert set(finalize_artifacts(tmp_path, [7])) == {'trace.jsonl', 'answers.parquet', 'resources.jsonl'}
    import pyarrow.parquet as pq
    assert pq.read_table(tmp_path / 'answers.parquet').to_pylist()[0]['answer'] == text


def test_judgment_unicode_and_corrupt_tail_is_not_silently_dropped(tmp_path):
    path = tmp_path / 'judgments.jsonl'
    row = {'task_id': 'one', 'verdict': 'valid', 'reason': 'other', 'rationale': 'a\u2028b', 'evidence': []}
    path.write_text(json.dumps(row, ensure_ascii=False) + '\n')
    assert load_judgments(path)['one']['rationale'] == row['rationale']
    with path.open('a') as handle:
        handle.write('{"incomplete":')
    with pytest.raises(json.JSONDecodeError):
        read_jsonl(path)


def test_qc_eligibility_is_task_based_and_independent_of_sample_or_verdict():
    values = [qc_uniform(str(i)) for i in range(2000)]
    assert values == [qc_uniform(str(i)) for i in range(2000)]
    assert all(0 <= x < 1 for x in values)
    assert 140 < sum(x < .1 for x in values) < 260


def test_reviewer_mounts_exclude_host_data_and_other_reviews(tmp_path):
    command = sandbox_command(tmp_path)
    mounts = [(command[i + 1], command[i + 2]) for i, arg in enumerate(command) if arg in ('--bind', '--ro-bind')]
    assert (str(tmp_path), '/audit') in mounts
    assert not any(source in ('/', '/root', '/root/.codex', '/proc', '/tmp', '/root/AttrSC') for source, _ in mounts)
    assert '--model' in command and command[command.index('--model') + 1] == 'gpt-6.1-terra'
    assert 'model_reasoning_effort="high"' in command


@pytest.mark.parametrize('a,b,qc,expected', [
    ('valid', 'valid', False, None), ('invalid', 'invalid', True, 'agreement_qc'),
    ('valid', 'invalid', False, 'disagreement_or_unresolved'),
    ('unresolved', 'unresolved', False, 'disagreement_or_unresolved')])
def test_terra_routes_unresolved_and_qc_and_commits_initial_before_arguments(tmp_path, monkeypatch, a, b, qc, expected):
    calls = []
    (tmp_path / 'audit/final').mkdir(parents=True)
    def fake_review(dest, blind, task, role, registration, arguments=None):
        calls.append((role, arguments))
        verdict = a if role == 'A' else b if role == 'B' else 'unresolved'
        if role == 'C_initial':
            assert arguments is None
        if role == 'C_final':
            assert calls[-2][0] == 'C_initial'
            assert set(arguments) == {'independent_initial', 'review_1', 'review_2'}
        return {'judgment': {'verdict': verdict, 'reason': 'other', 'rationale': 'checked', 'evidence': []},
                'accounting_complete': True}
    monkeypatch.setattr(terra, 'review', fake_review)
    result = terra.audit_one(tmp_path, 'P1', {'task_id': 'task'}, {'registration_id': 'reg'},
                            {'qc_eligible': qc, 'pi': .25})
    assert result['C_route'] == expected
    assert result['label_source'] == ('C' if expected else 'AB_agreement')
    assert [x[0] for x in calls] == (['A', 'B', 'C_initial', 'C_final'] if expected else ['A', 'B'])


def test_usage_receipts_keep_reasoning_and_cached_usage(tmp_path):
    events = [{'type': 'thread.started', 'thread_id': 'session'},
        {'type': 'item.completed', 'item': {'type': 'web_search', 'action': {'query': 'official source'}}},
        {'type': 'turn.completed', 'usage': {'input_tokens': 10, 'cached_input_tokens': 2,
                                            'output_tokens': 6, 'reasoning_output_tokens': 3}}]
    path = tmp_path / 'events.jsonl'
    path.write_text(''.join(json.dumps(e) + '\n' for e in events))
    _, usage, session, web = terra.parse_events(path)
    assert usage['reasoning_output_tokens'] == 3 and usage['cached_input_tokens'] == 2
    assert session == 'session' and len(web) == 1
