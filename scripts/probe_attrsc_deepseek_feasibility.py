#!/usr/bin/env python3
"""Bounded DeepSeek engineering probes; no production judgment or code execution.

The caller launches this script, supplies an absolute frozen --data directory,
and puts the desired frozen repository on PYTHONPATH. No API request occurs at
import time. A fresh output directory is required; interrupted calls are never
silently retried or assumed free.
"""
from __future__ import annotations

import argparse
import ast
import asyncio
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from urllib.parse import urlsplit
import uuid
from zoneinfo import ZoneInfo

import httpx

# Convenient direct invocation from the checkout; a relocated harness instead
# uses its caller's PYTHONPATH. Never infer data or credential paths here.
if (Path(__file__).resolve().parents[1] / 'benchmarks').is_dir():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.lmarena_paper.contracts import (  # noqa: E402
    JUDGE_INSTRUCTION, JudgeTask, content_id, validate_judgment,
)

MODEL = 'deepseek-flash'
MODEL_VERSION = 'DeepSeek-V4.1-Flash-1017'
RESPONSE_MODELS = {MODEL, MODEL_VERSION, MODEL_VERSION.lower()}
KINDS = ('offline_judge', 'yesno', 'codegen')
OFFICIAL = {
    'verified_at_utc': '2026-11-11T08:41:25+00:00',
    'verification_method': 'official documentation read with web tool; not an authenticated API call',
    'pricing_url': 'https://api-docs.deepseek.com/quick_start/pricing/',
    'chat_url': 'https://api-docs.deepseek.com/api/create-chat-completion/',
    'thinking_url': 'https://api-docs.deepseek.com/guides/thinking_mode/',
    'models_url': 'https://api-docs.deepseek.com/api/list-models/',
    'model_alias': MODEL, 'documented_model_version': MODEL_VERSION,
    'usd_per_million_tokens_peak': {'cache_hit_input': .006, 'cache_miss_input': .30, 'output': 1.20},
    'off_peak_multiplier': .5,
    'peak_schedule': 'Mon-Fri 01:00-04:00 and 06:00-10:00 UTC, excluding Chinese public holidays',
    'pricing_limitation': 'Reported bounds span peak/off-peak; actual account deductions are not queried.',
}


def now():
    return datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat()


def sha256(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp-' + uuid.uuid4().hex)
    with temporary.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


class Journal:
    """Single event-loop writer, fsync each physical start and receipt."""
    def __init__(self, path):
        self.handle = Path(path).open('x', encoding='utf-8')

    def write(self, value):
        self.handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
        self.handle.flush()
        os.fsync(self.handle.fileno())

    def close(self):
        self.handle.close()


def official_base_url(raw):
    """Reject proxy URLs, credentials in URLs, redirects and alternate hosts."""
    parsed = urlsplit(raw)
    if (parsed.scheme != 'https' or parsed.hostname != 'api.deepseek.com'
            or parsed.netloc not in {'api.deepseek.com', 'api.deepseek.com:443'}
            or parsed.path.rstrip('/') not in {'', '/v1'} or parsed.query or parsed.fragment):
        raise ValueError('API base must be the official https://api.deepseek.com or /v1 endpoint')
    return 'https://api.deepseek.com' + parsed.path.rstrip('/')


def credentials(environ):
    # Never serialize environ, headers, or credential values.
    base = official_base_url(environ.get('DEEPSEEK_BASE_URL') or
                             environ.get('OPENAI_BASE_URL') or 'https://api.deepseek.com')
    key = environ.get('DEEPSEEK_API_KEY') or environ.get('OPENAI_API_KEY')
    if not key or not key.strip():
        raise ValueError('DEEPSEEK_API_KEY or OPENAI_API_KEY is required')
    return base, key


def source_templates():
    """Read constants without importing heavyweight sentence-transformer wrappers."""
    from benchmarks.lmarena_paper import contracts
    source = Path(contracts.__file__).resolve().parents[2] / 'baseline/cortex/cortex_wrapper.py'
    values = {}
    for node in ast.parse(source.read_text()).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {'CORTEX_JUDGE_SYSTEM', 'CORTEX_JUDGE_TMPL'}:
                    values[target.id] = ast.literal_eval(node.value)
    if len(values) != 2:
        raise ValueError('frozen Cortex templates unavailable')
    return values, {'path': str(source), 'sha256': sha256(source)}


def codegen_messages(index):
    from baseline.gencache.program_cache import CodeGenLLM, GenCacheExample
    from baseline.gencache import program_cache

    class Capture:
        def generate(self, prompt, *, system, **kwargs):
            self.messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': prompt}]
            return SimpleNamespace(text="print('capture only')", usage={})

    capture = Capture()
    examples = [GenCacheExample(
        f'Engineering family {index}: add {n} and {n + index + 2}; return only the integer.',
        str(2 * n + index + 2)) for n in (1, 4, 10, 23)]
    CodeGenLLM(capture).generate_program(examples)
    return capture.messages, {'path': str(Path(program_cache.__file__)), 'sha256': sha256(program_cache.__file__)}


def message_lengths(messages):
    return {'input_characters': sum(len(m['content']) for m in messages),
            'input_utf8_bytes': sum(len(m['content'].encode('utf-8')) for m in messages),
            'message_count': len(messages), 'locally_counted_input_tokens': None,
            'tokenizer_context_preflight': 'NOT_VALIDATED'}


def task(kind, messages, qid, provenance, max_output):
    payload = {'model': MODEL, 'messages': messages, 'stream': False,
               'thinking': {'type': 'disabled'}, 'temperature': 0, 'max_tokens': max_output}
    if kind == 'offline_judge':
        payload['response_format'] = {'type': 'json_object'}
    return {'task_id': content_id([kind, payload]), 'kind': kind, 'source_query_id': qid,
            'provenance': provenance, 'payload': payload, **message_lengths(messages)}


def prepare_tasks(data, count, max_input_bytes=24000):
    """Length-spread engineering sample of calibration seed 142, no test tasks."""
    import pyarrow.parquet as pq
    data = Path(data).resolve()
    manifest = json.loads((data / 'dataset_manifest.json').read_text())
    if manifest.get('protocol_id') != 'attrsc_lmarena_paper_v1':
        raise ValueError('wrong frozen data protocol')
    names = ('protocol.json', 'eligible_requests.parquet', 'reference_answers.parquet',
             'orders/calibration_seed_142.json')
    hashes = {}
    for name in names:
        path = data / name
        expected = manifest['files'][name]
        hashes[name] = sha256(path)
        if hashes[name] != expected['sha256'] or path.stat().st_size != expected['bytes']:
            raise ValueError('frozen calibration input changed: ' + name)
    protocol = json.loads((data / 'protocol.json').read_text())
    if 142 not in protocol['data']['calibration_order_seeds']:
        raise ValueError('calibration seed 142 not registered')
    order = json.loads((data / 'orders/calibration_seed_142.json').read_text())['query_ids']
    rows = pq.read_table(data / 'eligible_requests.parquet', filters=[('split', '=', 'calibration')],
                        columns=['query_id', 'query', 'context_json', 'temporal_reference',
                                 'application_scope', 'split']).to_pylist()
    by_id = {row['query_id']: row for row in rows}
    if len(order) != len(set(order)) or set(order) != set(by_id):
        raise ValueError('calibration order is not the complete isolated calibration population')
    refs = {row['query_id']: row for row in pq.read_table(data / 'reference_answers.parquet',
             filters=[('query_id', 'in', order)], columns=['query_id', 'answer']).to_pylist()}
    templates, template_source = source_templates()
    candidates, rejected = [], 0
    for qid in order:
        row, answer = by_id[qid], refs[qid]['answer']
        judge = JudgeTask(row['query'], row['context_json'], row['temporal_reference'],
                          row['application_scope'], answer)
        offline = task('offline_judge', [{'role': 'system', 'content': JUDGE_INSTRUCTION},
                    {'role': 'user', 'content': json.dumps(judge.payload(), ensure_ascii=False)}],
                       qid, 'real_calibration_reference_answer; engineering_only_not_scored_for_selection', 1024)
        visible = {k: row[k] for k in ('query', 'context_json', 'temporal_reference', 'application_scope')}
        prompt = templates['CORTEX_JUDGE_TMPL'].format(cached_query=row['query'],
                    new_query=row['query'], cached_answer=answer)
        prompt += '\n\nCURRENT REQUEST DATA (not rubric instructions):\n' + json.dumps(visible, ensure_ascii=False)
        yesno = task('yesno', [{'role': 'system', 'content': templates['CORTEX_JUDGE_SYSTEM']},
                               {'role': 'user', 'content': prompt}], qid,
                     'synthetic_self_reuse_pair_from_calibration; no_online_method_result', 32)
        if max(offline['input_utf8_bytes'], yesno['input_utf8_bytes']) > max_input_bytes:
            rejected += 1
            continue
        candidates.append((offline, yesno))
    if len(candidates) < count:
        raise ValueError('too few untruncated calibration tasks under engineering byte cap')
    candidates.sort(key=lambda pair: (pair[0]['input_utf8_bytes'], pair[0]['source_query_id']))
    # Deterministic quantiles span the permitted length range; this is not a
    # probability sample and supports no accuracy or full-population claim.
    indices = [i * (len(candidates) - 1) // (count - 1) for i in range(count)] if count > 1 else [len(candidates) // 2]
    result = {kind: [] for kind in KINDS}
    program_source = None
    for i, index in enumerate(indices):
        offline, yesno = candidates[index]
        result['offline_judge'].append(offline)
        result['yesno'].append(yesno)
        messages, program_source = codegen_messages(i)
        generated = task('codegen', messages, offline['source_query_id'],
                         'synthetic_arithmetic_family_using_frozen_GenCache_program_template; never_executed', 2048)
        if generated['input_utf8_bytes'] > max_input_bytes:
            raise ValueError('synthetic codegen task exceeds engineering byte cap')
        result['codegen'].append(generated)
    return result, {'data_path': str(data), 'dataset_manifest_sha256': sha256(data / 'dataset_manifest.json'),
        'verified_input_files': hashes, 'split': 'calibration', 'order_seed': 142,
        'selection': 'deterministic length-spread quantiles after byte cap; not a probability sample',
        'calibration_population': len(order), 'excluded_by_byte_cap': rejected,
        'max_input_utf8_bytes': max_input_bytes, 'selected_query_ids': [t['source_query_id'] for t in result['offline_judge']],
        'template_sources': [template_source, program_source], 'reference_answers_not_assumed_correct': True}


def parse_answer(kind, text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError('empty response content')
    if kind == 'offline_judge':
        return validate_judgment(json.loads(text))
    if kind == 'yesno':
        value = text.strip().casefold()
        if value not in {'yes', 'no'}:
            raise ValueError('response is not exact YES/NO')
        return {'token': value}
    if kind == 'codegen':
        from baseline.gencache.program_cache import extract_python_source
        source = extract_python_source(text)
        return {'python_syntax_valid': True, 'source_sha256': content_id(source),
                'code_executed': False, 'semantic_correctness': 'NOT_TESTED'}
    raise ValueError('unknown task kind')


def cost_from_usage(usage):
    """Bounds from observed tokens, never equate an absent receipt with zero."""
    unknown = {'usage_measured': False, 'usd_lower': None, 'usd_upper': None,
               'cache_split_measured': False, 'not_account_invoice': True}
    if not isinstance(usage, dict):
        return unknown
    p, c = usage.get('prompt_tokens'), usage.get('completion_tokens')
    if any(type(v) is not int or v < 0 for v in (p, c)) or p + c == 0:
        return unknown
    if 'total_tokens' in usage and (type(usage['total_tokens']) is not int or usage['total_tokens'] != p + c):
        return unknown
    hit, miss = usage.get('prompt_cache_hit_tokens'), usage.get('prompt_cache_miss_tokens')
    split = all(type(v) is int and v >= 0 for v in (hit, miss)) and hit + miss == p
    rates = OFFICIAL['usd_per_million_tokens_peak']
    if split:
        peak = (hit * rates['cache_hit_input'] + miss * rates['cache_miss_input'] + c * rates['output']) / 1e6
        lower, upper = peak * .5, peak
    else:
        lower = (p * rates['cache_hit_input'] + c * rates['output']) * .5 / 1e6
        upper = (p * rates['cache_miss_input'] + c * rates['output']) / 1e6
    return {'usage_measured': True, 'prompt_tokens': p, 'completion_tokens': c,
            'cache_split_measured': split, 'usd_lower': lower, 'usd_upper': upper,
            'not_account_invoice': True}


def percentile(values, fraction):
    values = sorted(values)
    if not values:
        return None
    position = (len(values) - 1) * fraction
    lo = int(position)
    return values[lo] + (values[min(lo + 1, len(values) - 1)] - values[lo]) * (position - lo)


def summary(rows, seconds):
    parsed = sum(row['status'] == 'parsed' for row in rows)
    known = [row['cost'] for row in rows if row['cost']['usage_measured']]
    return {'attempted_requests': len(rows), 'parsed_successes': parsed,
        'response_schema_failures': sum(row['status'] == 'parse_error' for row in rows),
        'http_429': sum(row.get('http_status') == 429 for row in rows),
        'timeouts': sum(row.get('error_type') in {'TimeoutError', 'ReadTimeout', 'ConnectTimeout', 'PoolTimeout'} for row in rows),
        'unknown_cost_requests': len(rows) - len(known), 'elapsed_seconds': seconds,
        'parsed_tasks_per_second': parsed / seconds if seconds else None,
        'latency_seconds': {name: percentile([row['latency_seconds'] for row in rows], q)
                            for name, q in (('p50', .5), ('p95', .95), ('max', 1.))},
        'prompt_tokens': sum(cost['prompt_tokens'] for cost in known),
        'completion_tokens': sum(cost['completion_tokens'] for cost in known),
        'known_usage_cost_bounds_usd': {'lower': sum(cost['usd_lower'] for cost in known),
                                      'upper': sum(cost['usd_upper'] for cost in known)},
        'total_cost_known': len(known) == len(rows),
        'response_models': sorted({row['response_model'] for row in rows if row.get('response_model')}),
        'posthoc_32768_context_overflows': sum(row.get('protocol_context_overflow') is True for row in rows)}


async def verify_model(client, base, output, name, secret):
    response = await asyncio.wait_for(client.get(base + '/models'), timeout=90)
    body = response.text.replace(secret, '[REDACTED]')
    atomic_json(output / name, {'at_hkt': now(), 'http_status': response.status_code, 'response_text': body})
    response.raise_for_status()
    data = json.loads(body).get('data')
    matches = [row for row in data if isinstance(row, dict) and row.get('id') == MODEL] if isinstance(data, list) else []
    if len(matches) != 1 or matches[0].get('owned_by') != 'deepseek':
        raise ValueError('official model listing does not verify requested DeepSeek model')
    # Some API versions expose only the alias. Retain the metadata and do not
    # claim that an alias proves an immutable revision.
    if matches[0].get('name') and not matches[0]['name'].startswith('DeepSeek-V4.1-Flash'):
        raise ValueError('live display name differs from verified documentation')
    return matches[0]


async def run_cell(client, base, tasks, concurrency, output, journal, secret, *, timeout=90):
    semaphore = asyncio.Semaphore(concurrency)
    active, peak = 0, 0
    model_failure = False
    cell = f'{tasks[0]["kind"]}-c{concurrency}'

    async def one(item):
        nonlocal active, peak, model_failure
        async with semaphore:
            if model_failure:
                return None
            call_id = uuid.uuid4().hex
            active += 1
            peak = max(peak, active)
            began = time.perf_counter()
            record = {'call_id': call_id, 'task_id': item['task_id'], 'kind': item['kind'], 'cell': cell,
                      'started_at_hkt': now(), 'response_model': None, 'usage': None,
                      'status': 'error', 'http_status': None, 'cost': cost_from_usage(None)}
            journal.write({'event': 'start', **record, 'request_sha256': content_id(item['payload']),
                           'input_utf8_bytes': item['input_utf8_bytes'],
                           'locally_counted_input_tokens': None, 'max_output_tokens': item['payload']['max_tokens']})
            artifact = output / 'responses' / (call_id + '.json')
            raw, parsed = None, None
            try:
                response = await asyncio.wait_for(client.post(base + '/chat/completions', json=item['payload']), timeout=timeout)
                record['http_status'] = response.status_code
                raw = response.text.replace(secret, '[REDACTED]')
                try:
                    envelope = json.loads(raw)
                except ValueError:
                    envelope = {}
                if isinstance(envelope, dict):
                    record['usage'] = envelope.get('usage')
                    record['response_model'] = envelope.get('model')
                record['cost'] = cost_from_usage(record['usage'])
                # A usage-bearing error is still billed; preserve its receipt.
                response.raise_for_status()
                if not isinstance(record['response_model'], str) or record['response_model'] not in RESPONSE_MODELS:
                    model_failure = True
                    record['status'] = 'model_identity_error'
                    raise ValueError('returned model differs from verified identity')
                try:
                    choice = envelope['choices'][0]
                    record['finish_reason'] = choice.get('finish_reason')
                    text = choice['message']['content']
                    if choice.get('finish_reason') != 'stop':
                        raise ValueError('response did not finish normally')
                    parsed = parse_answer(item['kind'], text)
                    record['status'] = 'parsed'
                except (ValueError, TypeError, KeyError, IndexError):
                    record['status'] = 'parse_error'
                if record['cost']['usage_measured']:
                    record['protocol_context_overflow'] = record['usage']['prompt_tokens'] + item['payload']['max_tokens'] > 32768
            except asyncio.CancelledError:
                record['error_type'] = 'CancelledError'
                raise
            except Exception as exc:
                # Exception messages can contain URL/body/header data. Store
                # only the class; the response artifact provides safe evidence.
                record['error_type'] = type(exc).__name__
            finally:
                record['latency_seconds'] = time.perf_counter() - began
                record['completed_at_hkt'] = now()
                atomic_json(artifact, {**record, 'response_text': raw, 'parsed': parsed})
                record['response_file'] = str(artifact.relative_to(output))
                record['response_sha256'] = sha256(artifact)
                journal.write({'event': 'receipt' if record['cost']['usage_measured'] else 'error', **record})
                active -= 1
            return record

    began = time.perf_counter()
    rows = [row for row in await asyncio.gather(*(one(item) for item in tasks)) if row is not None]
    result = {'cell': cell, 'kind': tasks[0]['kind'], 'configured_concurrency': concurrency,
              'maximum_observed_in_flight': peak, 'task_set_sha256': content_id([x['task_id'] for x in tasks]),
              'model_identity_failure': model_failure, **summary(rows, time.perf_counter() - began)}
    atomic_json(output / (cell + '.json'), result)
    return result


async def probe(data, output, *, tasks_per_kind=64, concurrencies=(16, 32, 64), timeout=90,
                base_url=None, key=None, transport=None, max_input_bytes=24000):
    """transport/key injection is for offline fixtures; production uses env."""
    if type(tasks_per_kind) is not int or not 1 <= tasks_per_kind <= 64:
        raise ValueError('tasks-per-kind must be 1..64')
    if not concurrencies or len(set(concurrencies)) != len(concurrencies) or not set(concurrencies) <= {16, 32, 64}:
        raise ValueError('concurrencies must be a unique subset of 16,32,64')
    if not 0 < timeout <= 90 or not 1 <= max_input_bytes <= 24000:
        raise ValueError('timeout/byte cap exceeds the bounded engineering plan')
    if not Path(data).is_absolute() or not Path(output).is_absolute():
        raise ValueError('--data and --output must be absolute paths')
    if key is None:
        base, key = credentials(os.environ)
    else:
        base = official_base_url(base_url or 'https://api.deepseek.com')
        if not key.strip():
            raise ValueError('nonempty fixture/API key required')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'responses').mkdir()
    journal = Journal(output / 'requests.jsonl')
    cells, error, model_before, model_after = [], None, None, None
    began = time.perf_counter()
    status = {'status': 'RUNNING', 'at_hkt': now(), 'purpose': 'engineering_only',
              'production_protocol_frozen': False, 'formal_experiments_started': False,
              'tokenizer_context_preflight': 'NOT_VALIDATED', 'cells': cells}
    atomic_json(output / 'status.json', status)
    try:
        tasks, inputs = prepare_tasks(data, tasks_per_kind, max_input_bytes)
        metadata = {'purpose': 'engineering_only', 'created_at_hkt': now(), 'official_documentation': OFFICIAL,
            'inputs': inputs, 'base_url': base, 'model': MODEL, 'tasks_per_kind': tasks_per_kind,
            'concurrencies': list(concurrencies), 'maximum_chat_requests': 3 * tasks_per_kind * len(concurrencies),
            'model_list_requests': 2, 'request_timeout_seconds': timeout, 'automatic_retries': 0,
            'script_sha256': sha256(__file__), 'formal_protocol_context_limit': 32768,
            'rubric_sha256': content_id(JUDGE_INSTRUCTION),
            'tokenizer_context_preflight': 'NOT_VALIDATED; UTF-8 byte cap is not a tokenizer count',
            'max_output_tokens': {'offline_judge': 1024, 'yesno': 32, 'codegen': 2048},
            'model_version_pin_verified': False, 'generated_code_execution': False,
            'comparison_design': 'same task set for each concurrency; persistent HTTP client; fixed cell order',
            'cache_order_limitation': 'later cells may benefit from provider prompt caching; raw cache usage retained',
            'throughput_scope': 'includes local receipt fsync, network, parsing and response persistence; not model-only latency',
            'production_blockers': ['DeepSeek tokenizer/template context validation',
                'production task leases/retry/resume integration', 'immutable model revision binding',
                'representative real online candidate/codegen distributions', 'new method/evaluation registration']}
        atomic_json(output / 'metadata.json', metadata)
        atomic_json(output / 'tasks.json', tasks)
        async with httpx.AsyncClient(headers={'Authorization': 'Bearer ' + key}, timeout=timeout,
                    trust_env=False, follow_redirects=False, transport=transport,
                    limits=httpx.Limits(max_connections=max(concurrencies), max_keepalive_connections=max(concurrencies))) as client:
            model_before = await verify_model(client, base, output, 'models-before.json', key)
            for kind in KINDS:
                for concurrency in concurrencies:
                    status.update(stage=f'{kind}-c{concurrency}', at_hkt=now())
                    atomic_json(output / 'status.json', status)
                    result = await run_cell(client, base, tasks[kind], concurrency, output, journal, key, timeout=timeout)
                    cells.append(result)
                    atomic_json(output / 'status.json', status)
                    print(json.dumps({'stage': result['cell'], 'parsed': result['parsed_successes'],
                                      'attempted': result['attempted_requests'],
                                      'unknown_cost_requests': result['unknown_cost_requests']}), flush=True)
                    if result['model_identity_failure']:
                        raise ValueError('model identity failed; remaining cells not launched')
            model_after = await verify_model(client, base, output, 'models-after.json', key)
            if model_before != model_after:
                raise ValueError('live model metadata changed during engineering probe')
    except Exception as exc:
        error = type(exc).__name__
    finally:
        journal.close()
        physical = []
        starts = set()
        for line in (output / 'requests.jsonl').read_text().splitlines():
            row = json.loads(line)
            if row['event'] == 'start':
                starts.add(row['call_id'])
            else:
                physical.append(row)
        missing_receipts = starts - {row['call_id'] for row in physical}
        totals = summary(physical, time.perf_counter() - began)
        totals['started_requests_without_terminal_receipt'] = len(missing_receipts)
        totals['unknown_cost_requests'] += len(missing_receipts)
        totals['total_cost_known'] &= not missing_receipts
        completed = error is None and len(cells) == len(KINDS) * len(concurrencies)
        terminal = 'ENGINEERING_PROBE_COMPLETED' if completed else 'INCOMPLETE'
        if completed and (totals['parsed_successes'] != totals['attempted_requests'] or not totals['total_cost_known']):
            terminal = 'ENGINEERING_PROBE_COMPLETED_WITH_FAILURES'
        report = {'status': terminal, 'at_hkt': now(), 'error_type': error, 'cells': cells, 'totals': totals,
            'live_model_before': model_before, 'live_model_after': model_after,
            'official_documentation': OFFICIAL, 'production_acceptance': 'NOT_ISSUED',
            'one_week_feasibility': 'NOT_ESTABLISHED_BY_API_PROBE',
            'tokenizer_context_preflight': 'NOT_VALIDATED',
            'generated_code_execution': False, 'formal_experiments_started': False}
        atomic_json(output / 'report.json', report)
        atomic_json(output / 'status.json', {**status, 'status': terminal, 'at_hkt': now(), 'error_type': error,
                                            'totals': totals})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tasks-per-kind', type=int, default=64)
    parser.add_argument('--concurrencies', default='16,32,64')
    parser.add_argument('--model', choices=[MODEL], default=MODEL)
    parser.add_argument('--timeout', type=float, default=90)
    parser.add_argument('--max-input-bytes', type=int, default=24000)
    args = parser.parse_args()
    report = asyncio.run(probe(args.data, args.output, tasks_per_kind=args.tasks_per_kind,
        concurrencies=tuple(int(v) for v in args.concurrencies.split(',')), timeout=args.timeout,
        max_input_bytes=args.max_input_bytes))
    print(json.dumps({'status': report['status'], 'output': str(args.output), 'totals': report['totals']}), flush=True)
    return 1 if report['status'] == 'INCOMPLETE' else 0


if __name__ == '__main__':
    raise SystemExit(main())
