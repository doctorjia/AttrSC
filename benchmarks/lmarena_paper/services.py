"""Frozen Ollama model checks and finite, receipt-preserving independent judging."""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import httpx

from attrsc.llm.base import LLMResponse
from benchmarks.lmarena_stream.checkpoint import atomic_json
from benchmarks.lmarena_stream.durable import DurableLog
from .contracts import JUDGE_INSTRUCTION, content_id, validate_judgment
from .freeze import sha256
from .jsonl import read_jsonl


class FrozenOllamaLLM:
    def __init__(self, base_url, specification, *, seed, max_tokens=2048, count_input=None):
        self.base_url, self.specification = base_url.rstrip('/'), specification
        self.model_id, self.seed, self.max_tokens = specification['model'], seed, max_tokens
        self.count_input = count_input
        self.client = httpx.Client(timeout=600, trust_env=False)
        self.usage_observer = None
        tags = self.client.get(self.base_url + '/api/tags')
        tags.raise_for_status()
        matches = [m for m in tags.json()['models'] if m['name'] == self.model_id]
        if len(matches) != 1 or matches[0]['digest'] != specification['digest']:
            raise ValueError('live model digest differs from frozen identity')

    def preflight(self, prompt, *, system=None, **kwargs):
        from .adapters import ContextOverflow
        if self.count_input and self.count_input(system, prompt) + kwargs.get('max_tokens', self.max_tokens) > 32768:
            raise ContextOverflow('online context overflow; do not truncate or create a label')

    def generate(self, prompt, *, system=None, json_mode=False, **kwargs):
        messages = ([{'role': 'system', 'content': system}] if system else []) + [{'role': 'user', 'content': prompt}]
        payload = {'model': self.model_id, 'messages': messages, 'stream': False, 'think': False,
                   'options': {'temperature': 0, 'num_ctx': 32768, 'seed': self.seed,
                               'num_predict': kwargs.get('max_tokens', self.max_tokens)}}
        if json_mode:
            payload['format'] = 'json'
        response = self.client.post(self.base_url + '/api/chat', json=payload)
        response.raise_for_status()
        result = response.json()
        inp, out = result.get('prompt_eval_count'), result.get('eval_count')
        if self.usage_observer:
            self.usage_observer(inp, out)
        if not result.get('message', {}).get('content', '').strip():
            raise ValueError('empty final model answer')
        return LLMResponse(result['message']['content'], usage={'prompt_tokens': inp, 'completion_tokens': out})

    def close(self):
        self.client.close()


def judge_tasks(tasks_path, output, backend, *, identity, count_input, max_context=32768,
                max_output=1024, retries=2):
    """Independent offline verdicts. Context overflow is unresolved, never truncated.

    count_input must use the frozen judge tokenizer and include its chat template.
    No policy, backend reference comparison or strategy callbacks are accepted.
    """
    tasks_path, output = Path(tasks_path), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    binding = {'tasks_sha256': sha256(tasks_path), 'judge_identity': identity,
               'rubric_sha256': content_id(JUDGE_INSTRUCTION), 'max_context': max_context,
               'max_output': max_output, 'max_retries': retries}
    manifest = output / 'judge_manifest.json'
    if manifest.exists() and json.loads(manifest.read_text()) != binding:
        raise ValueError('judge input/model/rubric changed on resume')
    atomic_json(manifest, binding)
    from .runtime import ReceiptLLM
    journal = ReceiptLLM(backend, output / 'offline-usage.jsonl', 'offline_judge')
    path = output / 'judgments.jsonl'
    existing = {row['task_id'] for row in read_jsonl(path)} if path.exists() else set()
    log = DurableLog(path, committed_bytes=path.stat().st_size if path.exists() else None,
                     reserve=0, maximum=512 * 1024**2)
    try:
        for row in read_jsonl(tasks_path):
            tid = row.pop('task_id')
            if content_id(row) != tid:
                raise ValueError('judge task identity changed')
            if tid in existing:
                continue
            prompt = json.dumps(row, ensure_ascii=False)
            verdict, attempts = None, []
            if count_input(JUDGE_INSTRUCTION, prompt) + max_output <= max_context:
                for attempt in range(retries + 1):
                    start = perf_counter()
                    journal.position = tid
                    try:
                        response = journal.generate(prompt, system=JUDGE_INSTRUCTION, json_mode=True, max_tokens=max_output)
                        value = validate_judgment(json.loads(response.text))
                        attempts.append({'attempt': attempt, 'status': 'accepted', 'usage': response.usage,
                                         'seconds': perf_counter() - start})
                        verdict = value
                        break
                    except Exception as exc:
                        attempts.append({'attempt': attempt, 'status': 'failed', 'error': type(exc).__name__,
                                         'seconds': perf_counter() - start})
            if verdict is None:
                verdict = {'verdict': 'unresolved', 'reason': 'insufficient_evidence', 'evidence': [],
                           'rationale': 'Context overflow; no truncation' if not attempts else 'Finite judge attempts exhausted'}
            log.write({'task_id': tid, **verdict, 'attempts': attempts, 'judge_identity': identity})
    finally:
        totals = journal.totals()
        atomic_json(output / 'offline-cost.json', totals)
        journal.log.close()
        log.close()
    return {'tasks_scored': len(read_jsonl(path)), 'physical_usage': totals}
