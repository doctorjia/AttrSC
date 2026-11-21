"""Sequential paper replay, with private source data and transactional event boundaries."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, fields, is_dataclass
from datetime import datetime
from enum import Enum
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import sys
from time import perf_counter
import uuid

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from benchmarks.lmarena_stream.checkpoint import CheckpointStore, atomic_json
from benchmarks.lmarena_stream.contracts import Decision, Feedback, Observation, Update
from benchmarks.lmarena_stream.durable import DurableLog
from .adapters import CausalEncoder, ContextLLM, decision_audit, export_policy, make_policy, restore_policy
from .contracts import JudgeTask, VisibleRequest, content_id
from .data import verify
from .freeze import sha256
from .capacity import EVICTION_POLICIES, bounded_parameters


@dataclass(frozen=True)
class PolicyRequest(VisibleRequest):
    position: int

    @property
    def prompt(self):
        return self.query


class FrozenSource:
    """Evaluator only: no iterator, references or vector-table handles in policies."""
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.verification = verify(self.directory)
        self.protocol = json.loads((self.directory / 'protocol.json').read_text())
        self.rows = {r['query_id']: r for r in pq.read_table(self.directory / 'eligible_requests.parquet').to_pylist()}
        self.references = {r['query_id']: r for r in pq.read_table(self.directory / 'reference_answers.parquet').to_pylist()}
        self.tokens = {r['query_id']: r for r in pq.read_table(self.directory / 'baseline_tokens.parquet').to_pylist()}
        self.embedding_rows = {r['query_id']: r['embedding_row'] for r in
                               pq.read_table(self.directory / 'embedding_rows.parquet').to_pylist()}
        em = json.loads((self.directory / 'embedding_manifest.json').read_text())
        self.vectors = np.load(em['files'][2]['path'], mmap_mode='r', allow_pickle=False)

    def order(self, split, seed):
        if split not in {'calibration', 'test'} or seed not in self.protocol['data'][f'{split}_order_seeds']:
            raise ValueError('split/seed absent from frozen protocol')
        return json.loads((self.directory / f'orders/{split}_seed_{seed}.json').read_text())['query_ids']


def state_digest(value):
    """Hash structured state without executable serialization or expanding numeric arrays."""
    digest = hashlib.sha256()
    primitive_types = (str, int, float, bool, type(None))
    def visit(obj):
        # Most nodes are primitive cache metadata. Preserve the byte encoding,
        # avoiding dataclass/tensor reflection on every string and counter.
        if type(obj) in primitive_types:
            digest.update(repr(obj).encode())
            digest.update(b'\0')
            return
        if isinstance(obj, np.generic):
            obj = obj.item()
        if isinstance(obj, Enum):
            visit(obj.value)
        elif isinstance(obj, np.ndarray) or (hasattr(obj, 'detach') and hasattr(obj, 'cpu')):
            array = obj.detach().cpu().numpy() if hasattr(obj, 'detach') else obj
            digest.update(str((array.dtype.str, array.shape)).encode())
            digest.update(np.ascontiguousarray(array).tobytes())
        elif is_dataclass(obj):
            visit({f.name: getattr(obj, f.name) for f in fields(obj)})
        elif isinstance(obj, dict):
            for key, item in obj.items():
                # Wall-clock entry metadata is not part of policy selection/learning.
                if key in {'created_at', 'last_hit_at', 'last_accessed', 'last_access', 'peak_rss_bytes', 'peak_vram_bytes'}:
                    continue
                visit(key)
                visit(item)
        elif isinstance(obj, (list, tuple, set, frozenset)):
            digest.update(type(obj).__name__.encode())
            for item in sorted(obj, key=repr) if isinstance(obj, (set, frozenset)) else obj:
                visit(item)
        elif isinstance(obj, datetime):
            digest.update(b'datetime')
        elif hasattr(obj, '__dict__'):
            visit(vars(obj))
        else:
            digest.update(repr(obj).encode())
        digest.update(b'\0')
    visit(value)
    return digest.hexdigest()


class ReceiptLLM:
    """Append-only physical billing survives failed updates and rolled-back events."""
    def __init__(self, backend, path, method, *, reserve=0):
        self.backend, self.method = backend, method
        self.model_id = getattr(backend, 'model_id', 'qwen3.5:9b')
        path = Path(path)
        # Preserve a torn append as unknown work, rather than silently treating it
        # as a free call. The worker lock excludes concurrent repair/writers.
        torn = False
        if path.exists():
            offset = 0
            with path.open('rb') as handle:
                for line in handle:
                    try:
                        if not line.endswith(b'\n'):
                            raise ValueError('partial append')
                        json.loads(line)
                    except (ValueError, UnicodeDecodeError):
                        torn = True
                        break
                    offset += len(line)
            if torn:
                with path.open('rb+') as handle:
                    handle.seek(offset)
                    path.with_suffix('.partial-' + uuid.uuid4().hex).write_bytes(handle.read())
                    handle.truncate(offset)
        self.log = DurableLog(path, committed_bytes=path.stat().st_size if path.exists() else None,
                              reserve=reserve, maximum=512 * 1024**2)
        if torn:
            self.log.write({'kind': 'start', 'call_id': 'torn-' + uuid.uuid4().hex, 'position': None,
                            'model': self.model_id, 'role': 'unknown_interrupted_call'})
        self.position, self.call_id = None, None
        self.received = False
        if hasattr(backend, 'usage_observer'):
            backend.usage_observer = self.receipt

    def receipt(self, input_tokens, output_tokens):
        if self.received:
            raise ValueError('duplicate usage receipt for call')
        if any(type(t) is not int or t < 0 for t in (input_tokens, output_tokens)) or input_tokens + output_tokens == 0:
            return
        self.received = True
        self.log.write({'kind': 'receipt', 'call_id': self.call_id, 'position': self.position,
                        'model': self.model_id, 'role': self.role, 'input_tokens': input_tokens,
                        'output_tokens': output_tokens, 'seconds': perf_counter() - self.started})

    def generate(self, prompt, **kwargs):
        self.call_id, self.received = uuid.uuid4().hex, False
        system = kwargs.get('system', '') or ''
        self.role = (('validator' if 'ValidLLM' in system else 'codegen') if self.method == 'gencache'
                     else 'offline_judge' if self.method == 'offline_judge' else 'online_verifier')
        self.started = perf_counter()
        self.log.write({'kind': 'start', 'call_id': self.call_id, 'position': self.position,
                        'model': self.model_id, 'role': self.role, 'prompt_sha256': content_id([system, prompt])})
        try:
            response = self.backend.generate(prompt, **kwargs)
            if not self.received:
                usage = response.usage or {}
                self.receipt(usage.get('prompt_tokens'), usage.get('completion_tokens'))
            self.log.write({'kind': 'end', 'call_id': self.call_id, 'status': 'returned'})
            return response
        except Exception as exc:
            self.log.write({'kind': 'end', 'call_id': self.call_id, 'status': 'failed', 'error': type(exc).__name__})
            raise

    def preflight(self, prompt, **kwargs):
        if hasattr(self.backend, 'preflight'):
            self.backend.preflight(prompt, **kwargs)

    def totals(self):
        return usage_summary(self.log.path)[0]


def usage_summary(path):
    starts, receipts, totals, by_position, by_role = set(), set(), Counter(), {}, {}
    from .jsonl import read_jsonl
    for row in read_jsonl(path):
        if row['kind'] == 'start':
            if row['call_id'] in starts:
                raise ValueError('duplicate call start')
            starts.add(row['call_id'])
        elif row['kind'] == 'receipt':
            if row['call_id'] in receipts or row['call_id'] not in starts:
                raise ValueError('duplicate or orphan physical receipt')
            if any(type(row[k]) is not int or row[k] < 0 for k in ('input_tokens', 'output_tokens')):
                raise ValueError('invalid physical token receipt')
            receipts.add(row['call_id'])
            values = {k: row[k] for k in ('input_tokens', 'output_tokens')}
            totals.update(values)
            by_position.setdefault(row['position'], Counter()).update(values)
            by_role.setdefault((row['model'], row['role']), Counter()).update(values)
    return ({**dict(totals), 'calls': len(starts), 'unknown_calls': len(starts - receipts)}, by_position,
            [{'model': model, 'role': role, **dict(values)} for (model, role), values in by_role.items()])


def implementation_identity():
    root = Path(__file__).resolve().parents[2]
    paths = [p for directory in ('benchmarks', 'baseline', 'attrsc')
             for p in (root / directory).rglob('*.py') if 'MVR-Cache' not in p.parts]
    return content_id({str(p.relative_to(root)): sha256(p) for p in sorted(paths)})


def environment_identity():
    packages = {}
    for name in ('numpy', 'scipy', 'pydantic', 'pyarrow', 'spacy', 'torch', 'transformers',
                 'sentence-transformers', 'vcache'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(),
            'packages': packages, 'threads_and_device': {k: os.environ.get(k) for k in (
                'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'CUDA_VISIBLE_DEVICES')}}


def finalize_artifacts(destination, order):
    from .jsonl import read_jsonl
    events = read_jsonl(destination / 'trace.jsonl')
    if [e['query_id'] for e in events] != order:
        raise ValueError('completed trace differs from frozen request order')
    temp = destination / ('answers.tmp-' + uuid.uuid4().hex)
    pq.write_table(pa.Table.from_pylist([{k: e[k] for k in ('event_id', 'query_id', 'request', 'answer',
                   'answer_sha256', 'served_kind', 'served_task_id', 'reference_task_id', 'audit')}
                   for e in events]), temp)
    os.replace(temp, destination / 'answers.parquet')
    temp = destination / ('resources.tmp-' + uuid.uuid4().hex)
    temp.write_text(''.join(json.dumps({'event_id': e['event_id'], 'lookup_seconds': e['lookup_seconds'],
        'audit_hash_seconds': e['audit_hash_seconds'],
        'update_seconds': e['update_seconds'], 'online_seconds': e['online_seconds'],
        'memory': e['report']['memory'], 'service_rss_bytes': None,
        'latency_scope': 'runner wall time; service contention not isolated'}) + '\n' for e in events))
    os.replace(temp, destination / 'resources.jsonl')
    return {name: sha256(destination / name) for name in ('trace.jsonl', 'answers.parquet', 'resources.jsonl')}


def run(source, destination, *, method, parameters, split, seed, llm=None, answer_encoder=None,
        decomposer=None, backend_factory=None, training=None, device='cuda:0', stop_after=None,
        checkpoint_every=100, reserve=0, purpose='pilot', registration_id=None, frozen_point_id=None,
        protocol_id='attrsc_lmarena_paper_v1', evaluation_reference=None, calibration_budget=None):
    """Run a fresh policy or resume its last committed boundary. No offline scorer is accepted.

    stop_after is an absolute committed cursor, suitable for graceful interruption.
    Every event retains pre-state identity and exact returned text for later judging.
    """
    if type(checkpoint_every) is not int or checkpoint_every < 1:
        raise ValueError('checkpoint_every must be positive')
    from .calibration_budget import apply_training_budget
    training = apply_training_budget(training, method, split, calibration_budget)
    active_budget = calibration_budget if split == 'calibration' else None
    order = source.order(split, seed)
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    lock = (destination / 'worker.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    parameters = bounded_parameters(parameters)
    identity = {'protocol_id': protocol_id, 'dataset_manifest_sha256':
                source.verification['dataset_manifest_sha256'], 'split': split, 'seed': seed,
                'order_sha256': content_id(order), 'method': method, 'parameters': parameters,
                'training': training, 'device': device, 'purpose': purpose,
                'registration_id': registration_id, 'frozen_point_id': frozen_point_id,
                'runtime_environment': environment_identity(),
                'representation': 'native_bge_multivector' if method == 'mvr_cache_online' else 'shared_qwen',
                'implementation_sha256': implementation_identity(), 'expected_requests': len(order),
                'capacity': parameters['capacity'], 'eviction': True,
                'eviction_policy': EVICTION_POLICIES[method], 'feedback': 'post_miss_answer_cosine_ge_0.8',
                'offline_labels_visible': False, 'encoding_input': 'query only'}
    if active_budget is not None:
        identity['calibration_budget'] = active_budget
    if evaluation_reference is not None:
        identity['evaluation_reference'] = evaluation_reference
    binding = content_id(identity)
    manifest_path = destination / 'run_manifest.json'
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != {**identity, 'binding': binding}:
            raise ValueError('run identity changed; use a new directory')
    else:
        atomic_json(manifest_path, {**identity, 'binding': binding})
    old_status_path = destination / 'result.json'
    previous = json.loads(old_status_path.read_text()) if old_status_path.exists() else {}
    step_budget = None
    if active_budget is not None:
        from .step_budget import StepBudget
        budget_path = destination / 'optimizer-step-budget.json'
        if not budget_path.exists() and (previous or (destination / 'checkpoints/current.json').exists()
                                        or (destination / 'trace.jsonl').exists()):
            raise ValueError('calibration step ledger missing; cannot reset a prior run budget')
        step_budget = StepBudget(budget_path, binding,
                                active_budget['max_optimizer_steps_per_trajectory'])
    if previous.get('status') == 'COMPLETE':
        if step_budget is not None and any(previous.get('calibration_step_budget', {}).get(k) != v
                                           for k, v in step_budget.summary().items()):
            raise ValueError('completed calibration step ledger changed')
        for name, expected in previous['artifacts'].items():
            if sha256(destination / name) != expected:
                raise ValueError('completed artifact changed')
        lock.close()
        return previous
    store = CheckpointStore(destination / 'checkpoints', binding, reserve_bytes=reserve)
    saved = store.load()
    unmeasured = previous.get('unmeasured_interruption', False) or previous.get('status') == 'RUNNING'
    cursor = saved['engine']['cursor'] if saved else 0
    trace_path = destination / 'trace.jsonl'
    if saved is None and trace_path.exists() and trace_path.stat().st_size == 0:
        trace_path.unlink()
    log = DurableLog(destination / 'trace.jsonl', committed_bytes=saved['trace_bytes'] if saved else None,
                     reserve=reserve, maximum=4 * 1024**3)
    journal = ReceiptLLM(llm, destination / 'usage.jsonl', method, reserve=reserve) if llm is not None else None
    context_llm = ContextLLM(journal, strict=method in {'cortex', 'krites'}) if journal else None
    encoder = CausalEncoder(answer_encoder)
    policy = make_policy(method, parameters, encoder=encoder, llm=context_llm, decomposer=decomposer,
                         training=training, backend_factory=backend_factory, device=device)
    setup_costs = list(previous.get('setup_costs', []))
    failed_work = list(previous.get('failed_work', []))
    if log.tail_costs:
        failed_work.append({'reason': 'rolled_back_tail', 'costs': [
            {'category': category, **dict(values)} for category, values in log.tail_costs.items()]})
    atomic_json(old_status_path, {'status': 'RUNNING', 'binding': binding, 'cursor': cursor,
                                'unmeasured_interruption': unmeasured})
    status, error, artifacts, phase, inflight_costs = 'INCOMPLETE', None, {}, 'initialization', []
    try:
        random.seed(seed)
        np.random.seed(seed)
        initial = policy.initialize(seed)
        # Lazy imports in constructors must not consume the run's global RNG stream.
        random.seed(seed)
        np.random.seed(seed)
        setup_costs += [asdict(c) for c in initial.costs]
        if saved:
            restore_policy(policy, saved['policy'])
            encoder.seen = saved['seen_queries']
        if step_budget is not None and method == 'mvr_cache_online':
            policy.optimizer_step_budget = step_budget
        def commit():
            store.save({'engine': {'cursor': cursor}, 'policy': export_policy(policy),
                        'seen_queries': encoder.seen, 'trace_bytes': log.offset})
        if saved is None:
            commit()
        while cursor < len(order) and (stop_after is None or cursor < stop_after):
            phase = 'decide'
            qid = order[cursor]
            row = source.rows[qid]
            public = VisibleRequest.from_private_row(row)
            request = PolicyRequest(**asdict(public), position=cursor)
            if method != 'mvr_cache_online':
                encoder.expose(public.query, source.vectors[source.embedding_rows[qid]])
            if context_llm:
                context_llm.request = request
                context_llm.verdict = None
                journal.position = cursor
            hash_started = perf_counter()
            audit_state = export_policy(policy)
            pre_budget = step_budget.summary() if step_budget is not None else None
            if pre_budget is not None:
                # The physical allowance affects future learning after rollback,
                # but must never itself be restored from a model checkpoint.
                audit_state = {'policy': audit_state, 'physical_step_budget': pre_budget}
            before = state_digest(audit_state)
            hash_seconds = perf_counter() - hash_started
            started = perf_counter()
            step = policy.decide(request)
            inflight_costs = [asdict(c) for c in step.costs]
            decision = step.action
            if not isinstance(decision, Decision):
                raise ValueError('paper policies must commit HIT/MISS without reference-access verification')
            lookup_seconds = perf_counter() - started
            audit = decision_audit(policy, decision)
            feedback, online_feedback = None, None
            feedback_costs = []
            if decision.kind == 'miss':
                # This is the first read of the current private reference after a committed MISS.
                answer = source.references[qid]['answer']
                observation = None
                if method in {'vcache', 'mvr_cache_online'} and decision.candidate is not None:
                    if answer_encoder is None:
                        raise ValueError('post-MISS answer feedback requires a measured encoder')
                    start = perf_counter()
                    vectors = [np.asarray(answer_encoder.encode(t), dtype=np.float64)
                               for t in (decision.candidate.answer, answer)]
                    if any(v.ndim != 1 or not np.isfinite(v).all() or np.linalg.norm(v) == 0 for v in vectors) \
                            or vectors[0].shape != vectors[1].shape:
                        raise ValueError('invalid feedback embedding; do not create a negative observation')
                    cosine = float(np.clip(np.dot(*vectors) / np.prod([np.linalg.norm(v) for v in vectors]), -1, 1))
                    observation = Observation(decision.candidate, cosine >= .8)
                    online_feedback = {'kind': 'answer_cosine', 'cosine': cosine, 'equivalent': cosine >= .8}
                    feedback_costs = [{'category': 'embedding', 'calls': 2, 'input_tokens': 0, 'output_tokens': 0,
                                       'seconds': perf_counter() - start, 'gpu_seconds': 0, 'optimizer_steps': 0}]
                feedback = Feedback('miss', answer, observation)
            else:
                answer = decision.candidate.answer
            task = JudgeTask(public.query, public.context_json, public.temporal_reference, public.application_scope, answer)
            # No judgment is computed here; update cannot observe offline labels.
            update_started = perf_counter()
            phase = 'update'
            inflight_costs += feedback_costs
            report = policy.update(Update(request, decision, feedback))
            # Only GenCache re-encodes historical exemplar queries. Other policies
            # already store their cache vectors; retaining every HIT vector here
            # would needlessly duplicate the full population in checkpoints.
            retained = {entry[2]['prompt'] for entries in policy.cache._db.clusters.values() for entry in entries} \
                if method == 'gencache' else set()
            encoder.seen = {text: vector for text, vector in encoder.seen.items() if text in retained}
            elapsed = perf_counter() - started
            event = {'event_id': f'{binding}:{cursor}', 'position': cursor, 'query_id': qid,
                     'source_group_id': row['source_group_id'], 'source_battle_id': row['source_battle_id'],
                     'evaluation_session_id': row['evaluation_session_id'], 'kind': decision.kind,
                     'served_kind': 'replay_reference' if decision.kind == 'miss' else
                                    'program_output' if method == 'gencache' else 'verbatim_cache',
                     'request': asdict(public), 'answer': answer, 'answer_sha256': content_id(answer),
                     'served_task_id': task.task_id, 'reference_task_id': source.references[qid]['reference_task_id'],
                     'baseline_tokens': source.tokens[qid]['baseline_tokens'], 'pre_state_sha256': before,
                     'audit': audit, 'online_feedback': online_feedback,
                     'online_verdict': context_llm.verdict if context_llm else None,
                     'costs': [asdict(c) for c in (*step.costs, *report.costs)] + feedback_costs,
                     'report': asdict(report), 'lookup_seconds': lookup_seconds,
                     'audit_hash_seconds': hash_seconds,
                     'update_seconds': perf_counter() - update_started, 'online_seconds': elapsed}
            if pre_budget is not None:
                event['pre_calibration_step_budget'] = pre_budget
            log.write(event)
            inflight_costs = []
            cursor += 1
            if cursor % checkpoint_every == 0:
                commit()
        commit()
        status = 'COMPLETE' if cursor == len(order) else 'INTERRUPTED'
        if status == 'COMPLETE':
            phase = 'artifacts'
            artifacts = finalize_artifacts(destination, order)
    except Exception as exc:
        status = 'INCOMPLETE'
        error = f'{type(exc).__name__}: {exc}'
        if hasattr(exc, 'report'):
            failed_work.append({'position': cursor, 'pre_update_costs': inflight_costs, **asdict(exc.report)})
        elif phase != 'artifacts':
            unmeasured = True
    finally:
        receipts = journal.totals() if journal else {'calls': 0, 'input_tokens': 0, 'output_tokens': 0, 'unknown_calls': 0}
        result = {'status': status, 'binding': binding, 'cursor': cursor, 'expected_requests': len(order),
                  'accounting_complete': not unmeasured and receipts['unknown_calls'] == 0 and error is None,
                  'unmeasured_interruption': unmeasured, 'physical_llm_usage': receipts, 'setup_costs': setup_costs,
                  'failed_work': failed_work,
                  'artifacts': artifacts,
                  'error': error, 'diagnostics': policy.diagnostics() if error is None else None}
        if step_budget is not None:
            try:
                budget_summary = step_budget.summary()
            except Exception as exc:
                budget_summary = {'accounting_complete': False, 'error': str(exc)}
            result['calibration_step_budget'] = {
                **budget_summary,
                'unit': 'native_nn_optimizer_step',
                'training_applicable': method == 'mvr_cache_online',
                'max_optimizer_steps_per_update': active_budget['max_optimizer_steps_per_update'],
            }
            result['accounting_complete'] &= result['calibration_step_budget']['accounting_complete']
        atomic_json(old_status_path, result)
        log.close()
        if journal:
            journal.log.close()
        policy.close()
        lock.close()
    return result
