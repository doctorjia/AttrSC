#!/usr/bin/env python3
"""Calibration-only actual Cortex/Krites calls with the unchanged frozen runtime."""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def now():
    return datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat()


def make_order(method, order, vectors):
    """Only query vectors select these deliberately biased engineering examples."""
    import numpy as np
    if method == 'cortex':
        scores = vectors[:128] @ vectors.T
        families = sorted(range(min(128, len(vectors))), key=lambda i: -float(np.sort(scores[i])[-5]))[:4]
        return list(dict.fromkeys(order[j] for i in families for j in np.argsort(-scores[i])[:5])), 1
    if method != 'krites' or len(order) <= 512:
        raise ValueError('unsupported branch or insufficient calibration prefix')
    best = (vectors[512:] @ vectors[:512].T).max(axis=1)
    selected = np.flatnonzero((best >= .82) & (best < .85))[:20] + 512
    if not len(selected):
        raise ValueError('no registered .82–.85 Krites grey-zone calibration examples')
    return order[:512] + [order[i] for i in selected], 512


def worker(args):
    # Import policy/runtime modules only after selecting the immutable source.
    source_root = args.engineering.resolve() / 'frozen_src'
    sys.path.insert(0, str(source_root))
    import numpy as np
    from transformers import AutoTokenizer
    from benchmarks.lmarena_paper.cli import frozen_tokenizer_directory
    from benchmarks.lmarena_paper.contracts import content_id
    from benchmarks.lmarena_paper.freeze import sha256
    from benchmarks.lmarena_paper.jsonl import read_jsonl
    from benchmarks.lmarena_paper.runtime import FrozenSource, implementation_identity, run, usage_summary
    from benchmarks.lmarena_paper.selection import validate_registration
    from benchmarks.lmarena_paper.services import FrozenOllamaLLM
    from benchmarks.lmarena_stream.checkpoint import atomic_json
    from benchmarks.lmarena_stream.embedding import EmbeddingUsage, StableOllamaEmbedding
    reg = read(args.engineering / 'registration.json')
    validate_registration(reg)
    if implementation_identity() != reg['implementation_sha256']:
        raise ValueError('verifier branch runtime changed')
    source = FrozenSource(args.bundle)
    ordinary = source.order('calibration', 142)
    vectors = np.stack([source.vectors[source.embedding_rows[q]] for q in ordinary])
    ids, boundary = make_order(args.method, ordinary, vectors)
    if len(set(ids)) != len(ids) or not all(source.rows[q]['split'] == 'calibration' for q in ids):
        raise ValueError('branch must contain unique calibration requests only')
    def engineering_order(split, seed):
        if split != 'calibration' or seed != 142:
            raise ValueError('engineering branch cannot access test order')
        return ids
    source.order = engineering_order
    parameters = reg['config']['methods'][args.method]['parameters']
    cid = next(cid for cid, p in reg['configurations'][args.method].items() if p == parameters)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    design = {'purpose': 'biased calibration engineering only; never selection, risk or formal results',
        'query_ids': ids, 'registration_id': reg['registration_id'], 'method': args.method,
        'config_id': cid, 'parameters': parameters, 'clean_boundary': boundary,
        'selection_inputs': 'frozen calibration query vectors only; no answer, label or test-based selection'}
    if (out / 'design.json').exists() and read(out / 'design.json') != design:
        raise ValueError('branch design changed')
    atomic_json(out / 'design.json', design)
    tokenizer = AutoTokenizer.from_pretrained(frozen_tokenizer_directory(args.bundle), local_files_only=True)
    llm = FrozenOllamaLLM('http://127.0.0.1:6388', reg['config']['online_model'], seed=142,
        count_input=lambda system, prompt: len(tokenizer.apply_chat_template(
            ([{'role': 'system', 'content': system}] if system else []) + [{'role': 'user', 'content': prompt}],
            tokenize=True, add_generation_prompt=True, enable_thinking=False)))
    usage = EmbeddingUsage(out / 'embedding-usage.jsonl', 5 * 1024**3)
    encoder = StableOllamaEmbedding('http://127.0.0.1:6389', lock_path=out.parent / 'embedding-service.lock',
                                   observer=usage.observer('engineering_verifier_encoding'))
    common = dict(method=args.method, parameters=parameters, split='calibration', seed=142, llm=llm,
        answer_encoder=encoder, checkpoint_every=100, purpose='pilot', reserve=5 * 1024**3,
        calibration_budget=reg['config'].get('calibration_budget'),
        registration_id=reg['registration_id'], protocol_id=reg['protocol_id'], evaluation_reference='ai_terra')
    try:
        prefix_path = out / 'prefix-receipt.json'
        if not prefix_path.exists():
            result = run(source, out, stop_after=boundary, **common)
            if result['status'] != 'INTERRUPTED' or result['cursor'] != boundary or not result['accounting_complete']:
                raise ValueError('branch failed before clean prefix checkpoint')
            atomic_json(prefix_path, {'trace_bytes': (out / 'trace.jsonl').stat().st_size,
                'trace_sha256': sha256(out / 'trace.jsonl'), 'result': result})
        result = run(source, out, **common)
        prefix = read(prefix_path)
        with (out / 'trace.jsonl').open('rb') as handle:
            if hashlib.sha256(handle.read(prefix['trace_bytes'])).hexdigest() != prefix['trace_sha256']:
                raise ValueError('verifier branch resume changed committed prefix')
        totals, positions, roles = usage_summary(out / 'usage.jsonl')
        rows = read_jsonl(out / 'trace.jsonl')
        if result['status'] != 'COMPLETE' or not result['accounting_complete'] or totals != result['physical_llm_usage'] \
                or totals['calls'] <= 0 or totals['unknown_calls'] or len(rows) != len(ids):
            raise ValueError('actual paid verifier branch not completely reconciled')
        if args.method == 'krites' and not any(type(p) is int and p >= 512 for p in positions):
            raise ValueError('Krites needs actual feedback after the unchanged 512-request prefix')
        receipt = {'status': 'VERIFIED', 'design_sha256': sha256(out / 'design.json'),
            'run_manifest_sha256': sha256(out / 'run_manifest.json'), 'result_sha256': sha256(out / 'result.json'),
            'trace_sha256': sha256(out / 'trace.jsonl'), 'usage_sha256': sha256(out / 'usage.jsonl'),
            'physical_llm_usage': totals, 'usage_by_role': roles, 'prefix_preserved': True,
            'registration_id': reg['registration_id'], 'implementation_sha256': reg['implementation_sha256'],
            'method': args.method, 'parameters': parameters, 'formal_result': False}
        receipt['receipt_id'] = content_id(receipt)
        atomic_json(out / 'branch-receipt.json', receipt)
        print(json.dumps(receipt), flush=True)
    finally:
        usage.close()
        encoder.close()
        llm.close()


def supervise(args):
    sys.path.insert(0, str(ROOT))
    from benchmarks.lmarena_paper.freeze import sha256
    from benchmarks.lmarena_stream.checkpoint import atomic_json
    from scripts.pilot_attrsc_lmarena_paper import measured_child
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / 'supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    captured = out / Path(__file__).name
    if captured.exists() and sha256(captured) != sha256(Path(__file__)):
        raise ValueError('branch harness changed; choose a fresh prefix')
    shutil.copyfile(__file__, captured)
    atomic_json(out / 'supervisor.json', {'pid': os.getpid(), 'at_hkt': now()})
    try:
        start = time.monotonic()
        while read(args.wait_for / 'status.json').get('status') != 'LIVE_PROBES_COMPLETE':
            state = read(args.wait_for / 'status.json')
            if state.get('status') == 'INCOMPLETE' or time.monotonic() - start > 4 * 3600:
                raise RuntimeError('preceding live/GenCache stage incomplete; inspect before continuing')
            atomic_json(out / 'status.json', {'status': 'WAITING', 'stage': 'GenCache construction service window', 'at_hkt': now()})
            time.sleep(10)
        for path, expected in read(args.engineering / 'source-manifest.json')['files'].items():
            if sha256(args.engineering / 'frozen_src' / path) != expected:
                raise ValueError('frozen branch source changed')
        env = {**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
               'TOKENIZERS_PARALLELISM': 'false', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}
        receipts = {}
        for method in ('cortex', 'krites'):
            atomic_json(out / 'status.json', {'status': 'RUNNING', 'method': method,
                                             'completed_methods': len(receipts), 'at_hkt': now()})
            command = [sys.executable, str(captured), '--worker', '--engineering', str(args.engineering.resolve()),
                '--bundle', str(args.bundle.resolve()), '--method', method, '--output', str(out / method)]
            observed = measured_child(command, env, out / 'diagnostics', method)
            if observed['exit_code']:
                raise RuntimeError(method + ' branch failed; inspect saved logs and physical usage')
            receipts[method] = read(out / method / 'branch-receipt.json')
        atomic_json(out / 'receipt.json', {'status': 'VERIFIED', 'branches': receipts,
            'method_changes': False, 'at_hkt': now()})
        atomic_json(out / 'status.json', {'status': 'VERIFIER_BRANCHES_COMPLETE', 'completed_methods': 2, 'at_hkt': now()})
    except BaseException as error:
        atomic_json(out / 'status.json', {'status': 'INCOMPLETE', 'error': str(error), 'at_hkt': now()})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engineering', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--bundle', type=Path, default=ROOT / 'results/attrsc_lmarena_paper_v1/data')
    parser.add_argument('--wait-for', type=Path)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--method', choices=['cortex', 'krites'])
    args = parser.parse_args()
    if args.worker:
        worker(args)
    else:
        if not args.wait_for:
            parser.error('supervisor requires --wait-for to serialize model-service work')
        supervise(args)


if __name__ == '__main__':
    main()
