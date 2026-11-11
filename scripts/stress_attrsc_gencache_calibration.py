#!/usr/bin/env python3
"""Exercise rare GenCache construction using dense calibration query families.

This biased engineering order is never included in selection, headline rates or
the pilot probability audit. Source answers remain behind the MISS boundary.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.lmarena_paper.cli import frozen_tokenizer_directory
from benchmarks.lmarena_paper.runtime import FrozenSource, run
from benchmarks.lmarena_paper.services import FrozenOllamaLLM
from benchmarks.lmarena_stream.checkpoint import atomic_json
from benchmarks.lmarena_stream.embedding import EmbeddingUsage, StableOllamaEmbedding


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--registration', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    registration = json.loads(args.registration.read_text())
    source = FrozenSource(args.bundle)
    calibration = source.order('calibration', 142)
    matrix = np.stack([source.vectors[source.embedding_rows[qid]] for qid in calibration])
    anchors = matrix[:128]
    scores = anchors @ matrix.T
    # Query representations alone choose families; no answer similarities/labels.
    families = sorted(range(len(anchors)), key=lambda i: -float(np.sort(scores[i])[-5]))[:4]
    ids = list(dict.fromkeys(calibration[j] for i in families for j in np.argsort(-scores[i])[:5]))
    assert all(source.rows[qid]['split'] == 'calibration' for qid in ids)
    def engineering_order(split, seed):
        if split != 'calibration' or seed != 142:
            raise ValueError('stress is calibration only')
        return ids
    source.order = engineering_order
    candidates = registration['configurations']['gencache']
    cid, parameters = next((cid, p) for cid, p in candidates.items() if p['prompt_sim'] == .75 and p['min_examples'] == 2)
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / 'stress-design.json', {'kind': 'biased query-family branch probe; not a probability sample',
        'query_ids': ids, 'selection': 'first128 calibration anchors; four densest top5 neighborhoods; unique IDs',
        'config_id': cid, 'registration_id': registration['registration_id'], 'split': 'calibration',
        'purpose': 'construction billing/finite retry evidence only; never estimate population rates'})
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(frozen_tokenizer_directory(args.bundle), local_files_only=True)
    llm = FrozenOllamaLLM('http://127.0.0.1:6388', registration['config']['online_model'], seed=142,
        count_input=lambda system, prompt: len(tokenizer.apply_chat_template(
            ([{'role': 'system', 'content': system}] if system else []) + [{'role': 'user', 'content': prompt}],
            tokenize=True, add_generation_prompt=True, enable_thinking=False)))
    usage = EmbeddingUsage(args.output / 'embedding-usage.jsonl', 5 * 1024**3)
    encoder = StableOllamaEmbedding('http://127.0.0.1:6389', lock_path=args.output.parent / 'embedding-service.lock',
                                  observer=usage.observer('stress_answer_encoding'))
    try:
        result = run(source, args.output, method='gencache', parameters=parameters, split='calibration', seed=142,
                     llm=llm, answer_encoder=encoder, checkpoint_every=5, purpose='pilot')
        print(json.dumps(result))
    finally:
        encoder.close()
        usage.close()
        llm.close()


if __name__ == '__main__':
    main()
