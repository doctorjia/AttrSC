"""Offline fixtures only: never inspect host credentials or call a live API."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts import probe_attrsc_deepseek_feasibility as probe


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def data(tmp_path):
    directory = tmp_path / 'data'
    directory.mkdir()
    rows = [{'query_id': i, 'query': f'What is {i} plus one?' + ' ' * i,
             'context_json': '[]', 'temporal_reference': '', 'application_scope': 'general',
             'split': 'calibration' if i < 6 else 'test'} for i in range(8)]
    refs = [{'query_id': i, 'answer': str(i + 1)} for i in range(8)]
    pq.write_table(pa.Table.from_pylist(rows), directory / 'eligible_requests.parquet')
    pq.write_table(pa.Table.from_pylist(refs), directory / 'reference_answers.parquet')
    write_json(directory / 'protocol.json', {'data': {'calibration_order_seeds': [142]}})
    write_json(directory / 'orders/calibration_seed_142.json', {'query_ids': [4, 2, 0, 5, 1, 3]})
    files = {str(p.relative_to(directory)): {'sha256': probe.sha256(p), 'bytes': p.stat().st_size}
             for p in directory.rglob('*') if p.is_file()}
    write_json(directory / 'dataset_manifest.json', {'protocol_id': 'attrsc_lmarena_paper_v1', 'files': files})
    return directory


def good_response(kind, *, model=probe.MODEL, usage=None):
    if kind == 'offline_judge':
        text = json.dumps({'verdict': 'unresolved', 'reason': 'insufficient_evidence',
                           'rationale': 'Offline transport fixture.', 'evidence': []})
    elif kind == 'yesno':
        text = 'YES'
    else:
        # Parsing must not execute this source or read environment variables.
        text = "raise RuntimeError('do not execute generated code')"
    return {'model': model, 'choices': [{'finish_reason': 'stop', 'message': {'content': text}}],
            'usage': usage or {'prompt_tokens': 20, 'completion_tokens': 5, 'total_tokens': 25,
                              'prompt_cache_hit_tokens': 8, 'prompt_cache_miss_tokens': 12}}


def kind_from_payload(payload):
    system = payload['messages'][0]['content']
    return 'codegen' if 'CodeGenLLM' in system else 'offline_judge' if 'rubric' in system else 'yesno'


def models():
    return {'data': [{'id': probe.MODEL, 'owned_by': 'deepseek', 'name': 'DeepSeek-V4.1-Flash'}]}


def test_official_endpoint_credentials_and_redirect_guards():
    assert probe.credentials({'OPENAI_API_KEY': 'fixture-only', 'OPENAI_BASE_URL': 'https://api.deepseek.com/'}) == (
        'https://api.deepseek.com', 'fixture-only')
    assert probe.credentials({'DEEPSEEK_API_KEY': 'fixture-preferred', 'OPENAI_API_KEY': 'fixture-secondary'})[1] == 'fixture-preferred'
    for url in ('http://api.deepseek.com', 'https://api.deepseek.com.evil.test',
                'https://api.deepseek.com@evil.test', 'https://user:secret@api.deepseek.com',
                'https://api.deepseek.com?key=x', 'https://api.deepseek.com/other'):
        with pytest.raises(ValueError):
            probe.official_base_url(url)
    with pytest.raises(ValueError, match='required'):
        probe.credentials({})


def test_task_identity_calibration_only_templates_and_frozen_hashes(data):
    tasks, metadata = probe.prepare_tasks(data, 3)
    assert set(tasks) == set(probe.KINDS)
    assert all(len(values) == 3 for values in tasks.values())
    assert set(metadata['selected_query_ids']) <= set(range(6))
    assert len(set(metadata['selected_query_ids'])) == 3
    for kind, values in tasks.items():
        for item in values:
            assert item['payload']['model'] == probe.MODEL
            assert item['payload']['thinking'] == {'type': 'disabled'}
            assert item['payload']['temperature'] == 0
            assert item['locally_counted_input_tokens'] is None
            assert item['tokenizer_context_preflight'] == 'NOT_VALIDATED'
            assert len(item['payload']['messages']) == 2
            assert item['task_id'] == probe.content_id([kind, item['payload']])
    assert tasks['offline_judge'][0]['payload']['messages'][0]['content'] == probe.JUDGE_INSTRUCTION
    assert 'CURRENT REQUEST DATA' in tasks['yesno'][0]['payload']['messages'][1]['content']
    assert 'sys.argv[1]' in tasks['codegen'][0]['payload']['messages'][1]['content']
    with (data / 'protocol.json').open('a') as handle:
        handle.write(' ')
    with pytest.raises(ValueError, match='changed'):
        probe.prepare_tasks(data, 3)


def test_usage_unknown_and_peak_offpeak_bounds():
    unknown = probe.cost_from_usage(None)
    assert not unknown['usage_measured'] and unknown['usd_upper'] is None
    assert not probe.cost_from_usage({'prompt_tokens': True, 'completion_tokens': 4})['usage_measured']
    assert not probe.cost_from_usage({'prompt_tokens': 10, 'completion_tokens': 2, 'total_tokens': 99})['usage_measured']
    value = probe.cost_from_usage({'prompt_tokens': 100, 'completion_tokens': 20,
                                  'prompt_cache_hit_tokens': 40, 'prompt_cache_miss_tokens': 60})
    expected = (40 * .006 + 60 * .30 + 20 * 1.20) / 1e6
    assert value['cache_split_measured']
    assert value['usd_upper'] == pytest.approx(expected)
    assert value['usd_lower'] == pytest.approx(expected / 2)
    no_split = probe.cost_from_usage({'prompt_tokens': 100, 'completion_tokens': 20})
    assert no_split['usage_measured'] and not no_split['cache_split_measured']
    assert no_split['usd_lower'] <= value['usd_lower'] <= value['usd_upper'] <= no_split['usd_upper']


def test_parsing_is_syntax_only_and_exact_yesno():
    assert probe.parse_answer('yesno', ' YES\n') == {'token': 'yes'}
    with pytest.raises(ValueError):
        probe.parse_answer('yesno', 'YES because ...')
    result = probe.parse_answer('codegen', "```python\nraise RuntimeError('not executed')\n```")
    assert result['code_executed'] is False and result['semantic_correctness'] == 'NOT_TESTED'


def test_complete_probe_reuses_task_set_and_journals_each_request_without_secret(data, tmp_path):
    requests, active = [], {'n': 0, 'peak': 0}

    async def handler(request):
        assert request.url.host == 'api.deepseek.com'
        if request.method == 'GET':
            return httpx.Response(200, json=models())
        payload = json.loads(request.content)
        requests.append(payload)
        active['n'] += 1
        active['peak'] = max(active['peak'], active['n'])
        await asyncio.sleep(.002)
        active['n'] -= 1
        return httpx.Response(200, json=good_response(kind_from_payload(payload)))

    output = tmp_path / 'probe'
    report = asyncio.run(probe.probe(data, output, tasks_per_kind=3, concurrencies=(16, 32, 64),
        key='fixture-secret-must-not-appear', transport=httpx.MockTransport(handler)))
    assert report['status'] == 'ENGINEERING_PROBE_COMPLETED'
    assert len(requests) == 27 and report['totals']['parsed_successes'] == 27
    assert report['production_acceptance'] == 'NOT_ISSUED'
    assert report['tokenizer_context_preflight'] == 'NOT_VALIDATED'
    for kind in probe.KINDS:
        cells = [c for c in report['cells'] if c['kind'] == kind]
        assert len({c['task_set_sha256'] for c in cells}) == 1
    journal = [json.loads(line) for line in (output / 'requests.jsonl').read_text().splitlines()]
    starts = [row for row in journal if row['event'] == 'start']
    receipts = [row for row in journal if row['event'] == 'receipt']
    assert len(starts) == len(receipts) == len({row['call_id'] for row in starts}) == 27
    assert {row['call_id'] for row in starts} == {row['call_id'] for row in receipts}
    for path in output.rglob('*.json*'):
        assert 'fixture-secret-must-not-appear' not in path.read_text()
    with pytest.raises(FileExistsError):
        asyncio.run(probe.probe(data, output, tasks_per_kind=3, key='fixture-only', transport=httpx.MockTransport(handler)))


def test_model_unavailable_fails_closed_without_chat_requests(data, tmp_path):
    called = []
    def handler(request):
        called.append(request.method)
        return httpx.Response(200, json={'data': [{'id': 'other', 'owned_by': 'deepseek'}]})
    report = asyncio.run(probe.probe(data, tmp_path / 'bad-model', tasks_per_kind=2,
        key='fixture-only', transport=httpx.MockTransport(handler)))
    assert report['status'] == 'INCOMPLETE' and report['error_type'] == 'ValueError'
    assert called == ['GET'] and report['totals']['attempted_requests'] == 0


def test_http_failure_unknown_usage_and_no_automatic_retry(data, tmp_path):
    chats = []
    def handler(request):
        if request.method == 'GET':
            return httpx.Response(200, json=models())
        chats.append(request)
        return httpx.Response(429, json={'error': {'message': 'fixture rate limit'}})
    report = asyncio.run(probe.probe(data, tmp_path / 'rate-limit', tasks_per_kind=2, concurrencies=(16,),
        key='fixture-only', transport=httpx.MockTransport(handler)))
    assert report['status'] == 'ENGINEERING_PROBE_COMPLETED_WITH_FAILURES'
    assert len(chats) == report['totals']['http_429'] == 6
    assert report['totals']['unknown_cost_requests'] == 6
    assert not report['totals']['total_cost_known']


def test_model_mismatch_stops_remaining_cells_but_retains_usage(data, tmp_path):
    chats = []
    def handler(request):
        if request.method == 'GET':
            return httpx.Response(200, json=models())
        chats.append(request)
        return httpx.Response(200, json=good_response('offline_judge', model='unexpected-model'))
    report = asyncio.run(probe.probe(data, tmp_path / 'model-mismatch', tasks_per_kind=2,
        key='fixture-only', transport=httpx.MockTransport(handler)))
    assert report['status'] == 'INCOMPLETE' and len(report['cells']) == 1
    assert 1 <= len(chats) <= 2
    assert report['totals']['unknown_cost_requests'] == 0
    assert report['totals']['parsed_successes'] == 0


def test_timeouts_and_parse_failures_keep_per_request_accounting(data, tmp_path):
    async def handler(request):
        if request.method == 'GET':
            return httpx.Response(200, json=models())
        payload = json.loads(request.content)
        kind = kind_from_payload(payload)
        if kind == 'offline_judge':
            await asyncio.sleep(.02)
        response = good_response(kind)
        response['choices'][0]['message']['content'] = 'bad output'
        return httpx.Response(200, json=response)
    report = asyncio.run(probe.probe(data, tmp_path / 'timeout', tasks_per_kind=2, concurrencies=(16,),
        key='fixture-only', timeout=.005, transport=httpx.MockTransport(handler)))
    assert report['totals']['timeouts'] == 2
    assert report['totals']['unknown_cost_requests'] == 2
    assert report['totals']['response_schema_failures'] == 4
    assert report['totals']['started_requests_without_terminal_receipt'] == 0


def test_actual_concurrency_bound_and_distinct_call_ids(tmp_path):
    async def exercise():
        output = tmp_path / 'cell'
        (output / 'responses').mkdir(parents=True)
        journal = probe.Journal(output / 'requests.jsonl')
        tasks = [probe.task('yesno', [{'role': 'system', 'content': 'YES/NO'},
                    {'role': 'user', 'content': f'Fixture {i}'}], i, 'fixture', 32) for i in range(40)]
        async def handler(request):
            await asyncio.sleep(.01)
            return httpx.Response(200, json=good_response('yesno'))
        try:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                return await probe.run_cell(client, 'https://api.deepseek.com', tasks, 16, output, journal, 'fixture-only')
        finally:
            journal.close()
    result = asyncio.run(exercise())
    assert result['maximum_observed_in_flight'] == 16
    assert result['parsed_successes'] == result['attempted_requests'] == 40


def test_provider_reflected_secret_is_redacted_from_all_artifacts(data, tmp_path):
    secret = 'fixture-provider-reflected-secret'
    def handler(request):
        if request.method == 'GET':
            return httpx.Response(200, json=models())
        return httpx.Response(200, json=good_response('offline_judge', model=secret))
    output = tmp_path / 'redacted'
    report = asyncio.run(probe.probe(data, output, tasks_per_kind=1, concurrencies=(16,),
        key=secret, transport=httpx.MockTransport(handler)))
    assert report['status'] == 'INCOMPLETE'
    assert report['totals']['response_models'] == ['[REDACTED]']
    assert all(secret not in path.read_text() for path in output.rglob('*.json*'))
