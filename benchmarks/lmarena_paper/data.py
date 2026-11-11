"""Recover source context and freeze source-isolated paper-protocol inputs.

Preparation uses no pair labels, model inference, or old run decisions.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import tempfile
import unicodedata

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.clean_lmarena_qa import text_content
from .contracts import JudgeTask, JUDGE_INSTRUCTION, content_id
from .freeze import record, sha256, write_json

ROOT = Path(__file__).resolve().parents[2]
TOKENIZER = ROOT / 'cache/qwen3_5_tokenizer/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a'


def normalize(text: str) -> str:
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


class Groups:
    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, key: str) -> str:
        self.parent.setdefault(key, key)
        current = key
        while self.parent[current] != current:
            self.parent[current] = self.parent[self.parent[current]]
            current = self.parent[current]
        return current

    def union(self, a: str, b: str):
        x, y = self.find(a), self.find(b)
        if x != y:
            self.parent[max(x, y)] = min(x, y)


def source_groups(rows: list[dict]) -> list[str]:
    """Unselected exact duplicates also bridge selected source sessions."""
    groups = Groups()
    for row in rows:
        battle = 'battle:' + row['id']
        if row.get('evaluation_session_id'):
            groups.union(battle, 'session:' + row['evaluation_session_id'])
        groups.union(battle, 'query:' + content_id(normalize(row['question'])))
    return [content_id(groups.find('battle:' + row['id'])) for row in rows]


def recover(conversation: list[dict] | None, query: str, answer: str) -> dict:
    """Keep exactly the prefix before the target user message, on the chosen side."""
    base = {'context_json': '[]', 'prefix_recovered': False, 'prefix_needed': False,
            'target_user_index': None, 'target_answer_index': None}
    if not conversation:
        return {**base, 'exclusion_reason': 'unavailable_context'}
    ai = next((i for i in range(len(conversation) - 1, -1, -1)
               if conversation[i].get('role') == 'assistant'), None)
    ui = next((i for i in range(ai - 1, -1, -1) if conversation[i].get('role') == 'user'), None) \
        if ai is not None else None
    if ui is None:
        return {**base, 'exclusion_reason': 'malformed_conversation'}
    if text_content(conversation[ui]) != query or text_content(conversation[ai]) != answer:
        return {**base, 'exclusion_reason': 'source_mapping_error'}
    base.update(target_user_index=ui, target_answer_index=ai, prefix_needed=ui > 0)
    nontext = lambda msg: any(b.get('type') != 'text' for b in (msg.get('content') or []))
    if nontext(conversation[ui]):
        return {**base, 'exclusion_reason': 'unsupported_target_content'}
    if nontext(conversation[ai]):
        return {**base, 'exclusion_reason': 'unsupported_reference_content'}
    if any(nontext(m) or not text_content(m).strip() for m in conversation[:ui]):
        return {**base, 'exclusion_reason': 'unavailable_context'}
    if ai != ui + 1 or ai != len(conversation) - 1:
        return {**base, 'exclusion_reason': 'malformed_conversation'}
    expected = ['user' if i % 2 == 0 else 'assistant' for i in range(ui + 1)]
    if [m.get('role') for m in conversation[:ui + 1]] != expected:
        return {**base, 'exclusion_reason': 'malformed_conversation'}
    context = [{'role': m['role'], 'content': text_content(m)} for m in conversation[:ui]]
    return {**base, 'context_json': json.dumps(context, ensure_ascii=False, separators=(',', ':')),
            'prefix_recovered': ui > 0, 'exclusion_reason': None}


def split_groups(rows: list[dict], seed: int, fraction: float) -> dict[str, str]:
    ids = sorted({r['source_group_id'] for r in rows})
    order = np.random.Generator(np.random.PCG64(seed)).permutation(ids)
    count = int(len(ids) * fraction)
    if count == 0 or count == len(ids):
        raise ValueError('split requires nonempty calibration and test group sets')
    calibration = set(order[:count])
    return {g: 'calibration' if g in calibration else 'test' for g in ids}


def _parquet(path: Path, rows: list[dict]):
    pq.write_table(pa.Table.from_pylist(rows), path, compression='zstd')


def build(root: Path, output: Path, config_path: Path, tokenizer_dir: Path,
          embedding_dir: Path | None = None) -> dict:
    if output.exists():
        raise FileExistsError(f'will not replace frozen bundle: {output}')
    config_identity = record(config_path)
    protocol = json.loads(config_path.read_text())
    if protocol['protocol_id'] != 'attrsc_lmarena_paper_v1':
        raise ValueError('wrong protocol')
    data_dir = root / 'data/AnswerReuse-Arena'
    qa_path = root / 'data/lmarena_arena_human_preference_140k_qa/train.parquet'
    shards = sorted((root / 'data/lmarena_arena_human_preference_140k/data').glob('*.parquet'))
    if len(shards) != 7:
        raise ValueError('expected all seven raw shards')
    source_manifest = json.loads((data_dir / 'dataset_manifest.json').read_text())
    sources = [data_dir / 'dataset_manifest.json', data_dir / 'train.parquet', qa_path, *shards]
    identities = [record(p) for p in sources]
    if sha256(qa_path) != source_manifest['source_sha256'] or \
       sha256(data_dir / 'train.parquet') != source_manifest['outputs']['queries']['sha256']:
        raise ValueError('source hash differs from original dataset manifest')
    queries = pq.read_table(data_dir / 'train.parquet').to_pylist()
    if len(queries) != protocol['data']['selected_count'] or \
       len({r['id'] for r in queries}) != len(queries) or len({r['prompt'] for r in queries}) != len(queries):
        raise ValueError('selected population count or uniqueness mismatch')
    queries.sort(key=lambda r: r['id'])
    qa = pq.read_table(qa_path)
    lineage = qa.select(['id', 'evaluation_session_id', 'question']).to_pylist()
    groups = source_groups(lineage)
    canonical_indices = [int(r['source_row_id']) for r in queries]
    if any(i < 0 or i >= qa.num_rows for i in canonical_indices):
        raise ValueError('source row ID outside QA source')
    canonical = qa.take(pa.array(canonical_indices, type=pa.int64())).to_pylist()
    wanted: dict[str, list[tuple[dict, dict]]] = {}
    for query, source in zip(queries, canonical):
        if query['prompt'] != source['question'] or query['response_gpt-4.1-nano'] != source['answer']:
            raise ValueError('canonical query/answer does not match QA source')
        wanted.setdefault(source['id'], []).append((query, source))
    restored = {}
    seen_battles = set()
    raw_count = 0
    for shard in shards:
        pf = pq.ParquetFile(shard)
        offset = 0
        for batch in pf.iter_batches(batch_size=256, columns=['id', 'evaluation_session_id',
                'model_a', 'model_b', 'winner', 'conversation_a', 'conversation_b']):
            for j, raw in enumerate(batch.to_pylist()):
                raw_count += 1
                if raw['id'] in seen_battles:
                    raise ValueError('duplicate original battle ID')
                seen_battles.add(raw['id'])
                for query, source in wanted.get(raw['id'], []):
                    side = source['selected_side']
                    if side not in {'a', 'b'} or source['selected_model'] != raw[f'model_{side}'] or \
                       source['evaluation_session_id'] != raw['evaluation_session_id'] or \
                       source['winner'] != raw['winner']:
                        raise ValueError('raw battle metadata mismatch')
                    context = recover(raw[f'conversation_{side}'], query['prompt'], source['answer'])
                    if context['exclusion_reason'] == 'source_mapping_error':
                        raise ValueError(f'raw query/answer mismatch for query {query["id"]}')
                    restored[query['id']] = {**context, 'source_shard': shard.name, 'source_shard_row': offset + j}
            offset += batch.num_rows
        print(f'recovered {len(restored)}/{len(queries)} after {shard.name}', flush=True)
    if len(restored) != len(queries):
        raise ValueError('canonical raw battle missing; do not silently drop requests')
    eligibility, eligible, references = [], [], []
    for query, source in zip(queries, canonical):
        qid = query['id']
        recovery = restored[qid]
        timestamp = source.get('timestamp')
        temporal = json.dumps({'source_timestamp': timestamp.isoformat() if timestamp else None,
                               'timezone': None, 'status': 'source record time, not factual evidence'}, sort_keys=True)
        row = {'query_id': qid, 'source_row_id': query['source_row_id'], 'source_battle_id': source['id'],
               'evaluation_session_id': source['evaluation_session_id'],
               'source_group_id': groups[query['source_row_id']], 'selected_side': source['selected_side'],
               'selected_model': source['selected_model'], 'source_winner': source['winner'],
               'source_quality_label': source['quality'], 'query': query['prompt'],
               'temporal_reference': temporal, 'application_scope': protocol['data']['application_scope'],
               'original_neighbor_count': query['semantic_neighbor_count'], **recovery}
        row['eligible'] = recovery['exclusion_reason'] is None
        eligibility.append(row)
        if row['eligible']:
            eligible.append(row.copy())
            task = JudgeTask(query=row['query'], context_json=row['context_json'], temporal_reference=temporal,
                             application_scope=row['application_scope'], answer=source['answer'])
            references.append({'query_id': qid, 'answer': source['answer'], 'answer_sha256': content_id(source['answer']),
                               'reference_task_id': task.task_id, 'reference_status': 'NOT_SCORED'})
    assignments = split_groups(eligible, protocol['data']['split_seed'], protocol['data']['calibration_group_fraction'])
    for row in eligible:
        row['split'] = assignments[row['source_group_id']]
    for row in eligibility:
        row['split'] = assignments.get(row['source_group_id']) if row['eligible'] else None
    print(f'eligible {len(eligible)}, exclusions {dict(Counter(r["exclusion_reason"] for r in eligibility if not r["eligible"]))}', flush=True)
    embedding_dir = embedding_dir or root / 'results/attrsc_lmarena_six_caches/shared'
    embedding_paths = [embedding_dir / n for n in ['manifest.json', 'texts.json', 'vectors.npy']]
    embedding_files = [record(p) for p in embedding_paths]
    old_embedding = json.loads(embedding_paths[0].read_text())
    if old_embedding['embedding']['model'] != protocol['representations']['shared_query_encoder'] or \
       embedding_files[1]['sha256'] != old_embedding['texts_sha256'] or \
       embedding_files[2]['sha256'] != old_embedding['vectors_sha256']:
        raise ValueError('embedding identity differs from its original manifest')
    texts = json.loads(embedding_paths[1].read_text())
    vectors = np.load(embedding_paths[2], mmap_mode='r', allow_pickle=False)
    dim = protocol['representations']['dimensions']
    if vectors.shape != (len(texts), dim) or vectors.dtype != np.float32 or len(set(texts)) != len(texts):
        raise ValueError('embedding shape/dtype/text identity mismatch')
    for start in range(0, len(texts), 1024):
        block = vectors[start:start + 1024]
        if not np.isfinite(block).all() or not np.allclose(np.linalg.norm(block, axis=1), 1, atol=1e-5):
            raise ValueError('embedding contains invalid or unnormalized vectors')
    text_index = {t: i for i, t in enumerate(texts)}
    if any(r['query'] not in text_index for r in eligible):
        raise ValueError('an eligible query lacks a frozen embedding')
    from transformers import AutoTokenizer
    tokenizer_files = [record(p) for p in sorted(tokenizer_dir.iterdir()) if p.is_file()]
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    baseline = []
    for i, (row, reference) in enumerate(zip(eligible, references)):
        messages = json.loads(row['context_json']) + [{'role': 'user', 'content': row['query']}]
        input_tokens = len(tokenizer.apply_chat_template(messages, tokenize=True,
                            add_generation_prompt=True, enable_thinking=False))
        output_tokens = len(tokenizer.encode(reference['answer'], add_special_tokens=False))
        baseline.append({'query_id': row['query_id'], 'input_tokens': input_tokens, 'output_tokens': output_tokens,
                         'baseline_tokens': input_tokens + output_tokens,
                         'input_messages_sha256': content_id(messages), 'reference_task_id': reference['reference_task_id']})
        if i % 10000 == 0:
            print(f'tokenized {i}/{len(eligible)}', flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=output.name + '.tmp-', dir=output.parent))
    try:
        (tmp / 'orders').mkdir()
        write_json(tmp / 'protocol.json', protocol)
        (tmp / 'judge-instruction.txt').write_text(JUDGE_INSTRUCTION + '\n')
        _parquet(tmp / 'eligibility.parquet', eligibility)
        _parquet(tmp / 'eligible_requests.parquet', eligible)
        _parquet(tmp / 'reference_answers.parquet', references)
        _parquet(tmp / 'baseline_tokens.parquet', baseline)
        _parquet(tmp / 'embedding_rows.parquet', [
            {'query_id': r['query_id'], 'embedding_row': text_index[r['query']],
             'query_sha256': content_id(r['query'])} for r in eligible])
        write_json(tmp / 'embedding_manifest.json', {
            'model': old_embedding['embedding']['model'], 'dimensions': dim, 'dtype': 'float32',
            'normalization': 'L2', 'input': 'query only', 'files': embedding_files,
            'model_digest_at_original_computation': None,
            'provenance': 'Original export records model name, not weight digest. Reproduce exact numeric inputs from hashed vectors; do not infer historical weight identity from current Ollama tags.',
            'policy_visibility': 'runner serves current-query vector only; no future texts or answer vectors'})
        _parquet(tmp / 'source_membership.parquet', [
            {'source_row_id': i, 'source_battle_id': r['id'], 'evaluation_session_id': r['evaluation_session_id'],
             'normalized_query_sha256': content_id(normalize(r['question'])), 'source_group_id': groups[i]}
            for i, r in enumerate(lineage)])
        counts = Counter(r['split'] for r in eligible)
        group_sizes = Counter(r['source_group_id'] for r in eligible)
        split = {'seed': protocol['data']['split_seed'], 'algorithm': protocol['data']['group_assignment'],
                 'groups': len(assignments), 'largest_group': max(group_sizes.values()),
                 'request_counts': dict(counts), 'group_counts': dict(Counter(assignments.values())),
                 'assignments': assignments,
                 'orders': {}}
        for name, seeds in [('calibration', protocol['data']['calibration_order_seeds']),
                            ('test', protocol['data']['test_order_seeds'])]:
            ids = sorted(r['query_id'] for r in eligible if r['split'] == name)
            for seed in seeds:
                order = np.random.Generator(np.random.PCG64(seed)).permutation(ids).tolist()
                rel = f'orders/{name}_seed_{seed}.json'
                write_json(tmp / rel, {'split': name, 'seed': seed, 'algorithm': 'PCG64', 'query_ids': order})
                split['orders'][rel] = record(tmp / rel)
                split['orders'][rel].pop('path')
        write_json(tmp / 'split_manifest.json', split)
        reasons = Counter(r['exclusion_reason'] for r in eligibility if not r['eligible'])
        unavailable = reasons.get('unavailable_context', 0)
        lengths = [len(r['query']) for r in eligible]
        audit = {'selected': len(queries), 'eligible': len(eligible), 'unavailable_context_excluded': unavailable,
                 'other_excluded': len(queries) - len(eligible) - unavailable, 'exclusions': dict(reasons),
                 'reference_valid': None, 'reference_invalid': None, 'reference_unresolved': None,
                 'reference_not_scored': len(eligible), 'reference_quality_status': 'NOT_SCORED',
                 'prefix_needed': sum(r['prefix_needed'] for r in eligibility),
                 'prefix_recovered': sum(r['prefix_recovered'] for r in eligibility),
                 'selected_both_bad': sum(r['source_winner'] == 'both_bad' for r in eligibility),
                 'eligible_both_bad': sum(r['source_winner'] == 'both_bad' for r in eligible),
                 'eligible_zero_neighbor': sum(r['original_neighbor_count'] == 0 for r in eligible),
                 'selected_sessions': len({r['evaluation_session_id'] for r in eligibility}),
                 'selected_normalized_query_excess': len(queries) - len({normalize(r['prompt']) for r in queries}),
                 'eligible_query_chars_quantiles': dict(zip(['min', 'p50', 'p95', 'max'],
                     np.quantile(lengths, [0, .5, .95, 1]).tolist())),
                 'raw_battles': raw_count, 'qa_rows': qa.num_rows,
                 'split_requests': dict(counts), 'groups': len(assignments), 'largest_group': max(group_sizes.values()),
                 'grouping_limit': 'No inferred semantic families; exact normalized duplicates and observed source lineage only',
                 'all_eligible_baseline_tokens': sum(r['baseline_tokens'] for r in baseline),
                 'baseline_tokens_by_split': {s: sum(b['baseline_tokens'] for r, b in zip(eligible, baseline) if r['split'] == s)
                                              for s in counts}}
        write_json(tmp / 'input_audit.json', audit)
        for old, p in zip(identities, sources):
            if record(p) != old:
                raise ValueError(f'source changed during preparation: {p}')
        if record(config_path) != config_identity or [record(Path(x['path'])) for x in tokenizer_files] != tokenizer_files \
           or [record(p) for p in embedding_paths] != embedding_files:
            raise ValueError('protocol/tokenizer/embedding changed during preparation')
        manifest = {'schema_version': 1, 'protocol_id': protocol['protocol_id'],
                    'created_at_utc': datetime.now(timezone.utc).isoformat(),
                    'scope': 'frozen data and evaluation contract; not a completed evaluation',
                    'source_files': identities, 'tokenizer_files': tokenizer_files,
                    'embedding_files': embedding_files, 'config_file': config_identity,
                    'builder_files': [record(p) for p in sorted(Path(__file__).parent.glob('*.py'))],
                    'reference_quality_status': 'NOT_SCORED', 'selected': len(queries), 'eligible': len(eligible),
                    'files': {str(p.relative_to(tmp)): {k: v for k, v in record(p).items() if k != 'path'}
                              for p in sorted(tmp.rglob('*')) if p.is_file()}}
        write_json(tmp / 'dataset_manifest.json', manifest)
        # All payloads appear atomically; a failed preparation never publishes a partial bundle.
        tmp.rename(output)
    except BaseException:
        shutil.rmtree(tmp)
        raise
    result = verify(output)
    write_json(output / 'verification.json', result)
    return result


def verify(bundle: Path) -> dict:
    manifest = json.loads((bundle / 'dataset_manifest.json').read_text())
    if manifest['protocol_id'] != 'attrsc_lmarena_paper_v1':
        raise ValueError('wrong protocol bundle')
    for name, expected in manifest['files'].items():
        actual = record(bundle / name)
        if any(actual[k] != expected[k] for k in ['bytes', 'sha256']):
            raise ValueError(f'payload hash mismatch: {name}')
    for expected in manifest['source_files'] + manifest['tokenizer_files'] + manifest['embedding_files']:
        # Resolve the frozen path through any compatibility symlink after a rename.
        expected_record = {**expected, 'path': str(Path(expected['path']).resolve())}
        if record(Path(expected['path'])) != expected_record:
            raise ValueError(f'source/tokenizer hash mismatch: {expected["path"]}')
    protocol = json.loads((bundle / 'protocol.json').read_text())
    rows = pq.read_table(bundle / 'eligible_requests.parquet').to_pylist()
    eligibility = pq.read_table(bundle / 'eligibility.parquet').to_pylist()
    refs = pq.read_table(bundle / 'reference_answers.parquet').to_pylist()
    tokens = pq.read_table(bundle / 'baseline_tokens.parquet').to_pylist()
    embedding_rows = pq.read_table(bundle / 'embedding_rows.parquet').to_pylist()
    ids = [r['query_id'] for r in rows]
    if len(ids) != len(set(ids)) or ids != sorted(ids) or \
       len(eligibility) != manifest['selected'] or len(ids) != manifest['eligible'] or \
       [r['query_id'] for r in eligibility if r['eligible']] != ids:
        raise ValueError('eligibility population mismatch')
    if any([r['query_id'] for r in data] != ids for data in [refs, tokens, embedding_rows]):
        raise ValueError('reference/baseline population mismatch')
    membership = pq.read_table(bundle / 'source_membership.parquet').to_pylist()
    for key in ['source_battle_id', 'evaluation_session_id', 'normalized_query_sha256']:
        mapping = {}
        for member in membership:
            identity = member[key]
            if identity and mapping.setdefault(identity, member['source_group_id']) != member['source_group_id']:
                raise ValueError(f'full-source grouping missed a link: {key}')
    for row in rows:
        member = membership[row['source_row_id']]
        if any(member[k] != row[k] for k in ['source_group_id', 'source_battle_id', 'evaluation_session_id']):
            raise ValueError('selected-to-source-group mapping mismatch')
    texts = json.loads(Path(manifest['embedding_files'][1]['path']).read_text())
    for row, mapping in zip(rows, embedding_rows):
        index = mapping['embedding_row']
        if not 0 <= index < len(texts) or texts[index] != row['query'] or mapping['query_sha256'] != content_id(row['query']):
            raise ValueError('embedding row does not match the exact eligible query')
    assignments = split_groups(rows, protocol['data']['split_seed'], protocol['data']['calibration_group_fraction'])
    split = json.loads((bundle / 'split_manifest.json').read_text())
    if split['assignments'] != assignments or any(r['split'] != assignments[r['source_group_id']] for r in rows):
        raise ValueError('split differs from frozen group assignment')
    for key in ['source_group_id', 'source_battle_id', 'evaluation_session_id']:
        c = {r[key] for r in rows if r['split'] == 'calibration'}
        t = {r[key] for r in rows if r['split'] == 'test'}
        if c & t:
            raise ValueError(f'cross-split source leakage: {key}')
    normalized = {name: {normalize(r['query']) for r in rows if r['split'] == name}
                  for name in ['calibration', 'test']}
    if normalized['calibration'] & normalized['test']:
        raise ValueError('cross-split normalized duplicate')
    for name, seeds in [('calibration', protocol['data']['calibration_order_seeds']),
                        ('test', protocol['data']['test_order_seeds'])]:
        split_ids = sorted(r['query_id'] for r in rows if r['split'] == name)
        for seed in seeds:
            order = json.loads((bundle / f'orders/{name}_seed_{seed}.json').read_text())
            expected = np.random.Generator(np.random.PCG64(seed)).permutation(split_ids).tolist()
            if order['query_ids'] != expected:
                raise ValueError('order differs from frozen PCG64 permutation')
    for row, ref, token in zip(rows, refs, tokens):
        task = JudgeTask(row['query'], row['context_json'], row['temporal_reference'], row['application_scope'], ref['answer'])
        if task.task_id != ref['reference_task_id'] or task.task_id != token['reference_task_id'] or \
           ref['reference_status'] != 'NOT_SCORED' or ref['answer_sha256'] != content_id(ref['answer']):
            raise ValueError('reference identity/status mismatch')
        if token['baseline_tokens'] != token['input_tokens'] + token['output_tokens'] or token['input_tokens'] <= 0:
            raise ValueError('invalid token baseline')
        messages = json.loads(row['context_json']) + [{'role': 'user', 'content': row['query']}]
        if content_id(messages) != token['input_messages_sha256']:
            raise ValueError('token baseline context mismatch')
    return {'verified': True, 'protocol_id': manifest['protocol_id'], 'selected': len(eligibility),
            'eligible': len(ids), 'requests_by_split': dict(Counter(r['split'] for r in rows)),
            'cross_split_group_session_battle_and_normalized_duplicates': 0,
            'order_files': 6, 'reference_quality_status': 'NOT_SCORED',
            'dataset_manifest_sha256': sha256(bundle / 'dataset_manifest.json')}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'verify'])
    p.add_argument('--output', type=Path, default=ROOT / 'results/attrsc_lmarena_paper_v1/data')
    p.add_argument('--config', type=Path, default=ROOT / 'configs/attrsc_lmarena_paper_v1.json')
    p.add_argument('--tokenizer-dir', type=Path, default=TOKENIZER)
    p.add_argument('--embedding-dir', type=Path, default=ROOT / 'results/attrsc_lmarena_six_caches/shared')
    args = p.parse_args()
    result = build(ROOT, args.output, args.config, args.tokenizer_dir, args.embedding_dir) \
        if args.action == 'prepare' else verify(args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
