#!/usr/bin/env python3
"""Biased calibration-only construction evidence using an explicitly frozen runtime."""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--registration', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source_root.resolve()))
    import numpy as np
    from transformers import AutoTokenizer
    from benchmarks.lmarena_paper.cli import frozen_tokenizer_directory
    from benchmarks.lmarena_paper.runtime import FrozenSource, run, implementation_identity
    from benchmarks.lmarena_paper.selection import validate_registration
    from benchmarks.lmarena_paper.services import FrozenOllamaLLM
    from benchmarks.lmarena_stream.checkpoint import atomic_json
    from benchmarks.lmarena_stream.embedding import EmbeddingUsage, StableOllamaEmbedding
    reg = json.loads(args.registration.read_text())
    validate_registration(reg)
    if implementation_identity() != reg['implementation_sha256']:
        raise ValueError('branch-probe runtime differs from frozen registration')
    source = FrozenSource(args.bundle)
    order = source.order('calibration', 142)
    matrix = np.stack([source.vectors[source.embedding_rows[q]] for q in order])
    scores = matrix[:128] @ matrix.T
    families = sorted(range(min(128, len(matrix))), key=lambda i: -float(np.sort(scores[i])[-5]))[:4]
    ids = list(dict.fromkeys(order[j] for i in families for j in np.argsort(-scores[i])[:5]))
    if not all(source.rows[q]['split'] == 'calibration' for q in ids):
        raise ValueError('test query in engineering branch probe')
    def engineering_order(split, seed):
        if split != 'calibration' or seed != 142:
            raise ValueError('engineering probe is calibration only')
        return ids
    source.order = engineering_order
    cid, parameters = next((cid, p) for cid, p in reg['configurations']['gencache'].items()
                           if p['prompt_sim'] == .75 and p['min_examples'] == 2)
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / 'stress-design.json', {'kind': 'biased calibration query-family branch probe',
        'query_ids': ids, 'config_id': cid, 'registration_id': reg['registration_id'],
        'purpose': 'construction billing and failure-path engineering evidence; never used for selection or risk estimates'})
    tokenizer = AutoTokenizer.from_pretrained(frozen_tokenizer_directory(args.bundle), local_files_only=True)
    llm = FrozenOllamaLLM('http://127.0.0.1:6388', reg['config']['online_model'], seed=142,
        count_input=lambda system, prompt: len(tokenizer.apply_chat_template(
            ([{'role': 'system', 'content': system}] if system else []) + [{'role': 'user', 'content': prompt}],
            tokenize=True, add_generation_prompt=True, enable_thinking=False)))
    usage = EmbeddingUsage(args.output / 'embedding-usage.jsonl', 5 * 1024**3)
    encoder = StableOllamaEmbedding('http://127.0.0.1:6389', lock_path=args.output.parent / 'embedding-service.lock',
                                   observer=usage.observer('engineering_construction_encoding'))
    try:
        result = run(source, args.output, method='gencache', parameters=parameters, split='calibration', seed=142,
            llm=llm, answer_encoder=encoder, checkpoint_every=5, purpose='pilot',
            registration_id=reg['registration_id'], protocol_id=reg['protocol_id'], evaluation_reference='ai_terra',
            calibration_budget=reg['config'].get('calibration_budget'))
        if result['status'] != 'COMPLETE' or not result['accounting_complete'] \
                or not (result.get('diagnostics') or {}).get('codegen_calls'):
            raise RuntimeError('construction branch did not complete with measured actual codegen calls')
        print(json.dumps(result))
    finally:
        usage.close()
        encoder.close()
        llm.close()


if __name__ == '__main__':
    main()
