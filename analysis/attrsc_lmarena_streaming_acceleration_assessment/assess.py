"""Read-only assessment; writes only this analysis directory, never trial state.

Run with the formal worker's one-thread numerical-library settings. No LLM calls.
"""
import collections
import datetime
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from benchmarks.lmarena_stream.checkpoint import Codec

OUT = Path(__file__).parent
CAMPAIGN = ROOT / 'results/attrsc_lmarena_streaming_v2/p5_formal'


def member(node, key):
    return next(v for k, v in node['items'] if k == key)


def rows(path):
    if not path.exists():
        return []
    result = []
    for line in path.open('rb'):
        if line.endswith(b'\n'):
            result.append(json.loads(line))
    return result


def timing(fn, repeat=3):
    values = []
    result = None
    for _ in range(repeat):
        start = time.perf_counter()
        result = fn()
        values.append(time.perf_counter() - start)
    return statistics.median(values), result


def snapshot(job):
    directory = CAMPAIGN / 'runs' / job['id']
    name = json.loads((directory / 'checkpoints/current.json').read_text())['generation']
    generation = directory / 'checkpoints' / name
    # Open the numeric inode before a subsequent snapshot could retire it.
    codec = Codec(generation)
    try:
        raw = json.loads((generation / 'state.json').read_text())
        pol = member(raw, 'policy')
        data = {'cursor': member(member(raw, 'engine'), 'cursor'),
                'encoder': codec.decode(member(pol, 'encoder'))}
        for key in ('cache', 'db'):
            if any(k == key for k, _ in pol['items']):
                data[key] = codec.decode(member(pol, key))
        return directory, name, data
    finally:
        codec.close()


def vector_checks(current, old_text_index, old_vectors):
    samples = [(t, v) for t, v in current.items() if t in old_text_index]
    # Deterministic, distributed sample of exact texts actually seen by policy.
    indices = np.linspace(0, len(samples)-1, min(128, len(samples)), dtype=int)
    records = []
    for i in indices:
        text, actual = samples[i]
        old = old_vectors[old_text_index[text]]
        cos = float(np.dot(actual, old) / (np.linalg.norm(actual) * np.linalg.norm(old)))
        records.append({'text_sha256': hashlib.sha256(text.encode()).hexdigest(),
                        'cosine': cos, 'max_abs_delta': float(np.max(np.abs(actual-old))),
                        'bitwise_equal': bool(np.array_equal(actual, old))})
    return {'matched_texts_in_memo': len(samples), 'sampled': len(records),
            'exact_matches': sum(r['bitwise_equal'] for r in records),
            'cosine_min': min(r['cosine'] for r in records),
            'cosine_median': statistics.median(r['cosine'] for r in records),
            'max_abs_delta': max(r['max_abs_delta'] for r in records), 'records': records}


def scan_benchmark(vectors, q, name):
    # Same candidate set. Pre-normalization is on insertion, not per lookup.
    matrix = np.ascontiguousarray(np.asarray(vectors, dtype=np.float32).reshape(len(vectors), -1))
    unit = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    query = q.reshape(1, -1)
    q_unit = q / np.linalg.norm(q)
    baseline = lambda: np.array([float(cosine_similarity(query, e.reshape(1,-1))[0,0]) for e in matrix])
    optimized = lambda: unit @ q_unit
    old_time, old = timing(baseline, 2)
    fast_time, fast = timing(optimized, 20)
    return {'name': name, 'n': len(matrix), 'scalar_seconds': old_time,
            'matrix_seconds': fast_time, 'speedup': old_time/fast_time,
            'max_abs_score_delta': float(np.max(np.abs(old-fast))),
            'same_argmax': bool(np.argmax(old) == np.argmax(fast)),
            'threshold_mismatch_count': {str(t): int(np.count_nonzero((old >= t) != (fast >= t)))
                                         for t in (.7,.75,.8,.82,.84,.85,.86,.88,.9,.92,.95,.98)}}


def main():
    manifest = json.loads((CAMPAIGN / 'campaign.json').read_text())
    queue = json.loads((CAMPAIGN / 'queue.json').read_text())
    old_dir = ROOT / 'results/attrsc_lmarena_six_caches/shared'
    old_texts = json.loads((old_dir / 'texts.json').read_text())
    index = {text: i for i, text in enumerate(old_texts)}
    old_vectors = np.load(old_dir / 'vectors.npy', mmap_mode='r')
    output = {'checked_at_hong_kong': datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
              'methods': {}, 'scan_benchmarks': [], 'notes': [
                  'Read-only checkpoint and log analysis; no production changes or service calls.',
                  'Microbenchmarks run alongside live campaign on one CPU thread.',
                  'Numerical reductions differ; exact behavior needs margin/tie checks and original-score fallback.',
                  'Local extrapolations are not full-stream validation or grid-wide guarantees.']}
    gc_centers = None
    for job in manifest['jobs']:
        if job['method'] == 'mvr_cache_online' or queue['jobs'][job['id']]['status'] != 'running':
            continue
        directory, generation, state = snapshot(job)
        events = rows(directory / 'events.jsonl')
        window = events[-2000:]
        stages = {p: sum(e[p+'_seconds'] for e in window) for p in ('serving','scoring','feedback','update')}
        costs = collections.defaultdict(collections.Counter)
        for event in window:
            for cost in event['costs']:
                costs[cost['category']].update({k:v for k,v in cost.items() if k != 'category'})
        # Embedding policy cost is nested inside serving/update; private embedding
        # is nested inside scoring/feedback. Removing both gives a no-embed scenario.
        residual = stages['serving'] + stages['update'] - costs['embedding']['seconds']
        data = {'job': job['id'], 'snapshot': generation, 'cursor': state['cursor'],
                'requests': len(events), 'window_n': len(window), 'window_stage_seconds': stages,
                'window_costs': {k: dict(v) for k,v in costs.items()},
                'current_hours_per_full_run': sum(stages.values()) / len(window) * 42580 / 3600,
                'no_embedding_residual_seconds_per_query': residual / len(window),
                'no_embedding_residual_hours_per_full_run': residual / len(window) * 42580 / 3600,
                'historical_query_vector_compatibility': vector_checks(state['encoder']['cache'], index, old_vectors)}
        if job['method'] == 'gencache':
            centers = state['db']['cluster_centers']
            gc_centers = np.stack([v[0].reshape(-1) for v in centers.values()])
            data['clusters'] = len(centers)
            data['entries'] = sum(len(v) for v in state['db']['clusters'].values())
            data['codegen_calls'] = state['cache']['codegen_calls'] if 'codegen_calls' in state['cache'] else None
        output['methods'][job['method']] = data
        print(job['method'], 'snapshot', data['cursor'], 'cosine_min', data['historical_query_vector_compatibility']['cosine_min'], flush=True)
        del state
    q = np.array(old_vectors[1234])
    for n in (1000, 7000, 20000, 40000):
        bench = scan_benchmark(old_vectors[:n], q, 'cosine_scan')
        output['scan_benchmarks'].append(bench)
        print('scan', n, bench['scalar_seconds'], bench['matrix_seconds'], flush=True)
    if gc_centers is not None:
        output['scan_benchmarks'].append(scan_benchmark(gc_centers, q, 'gencache_actual_prompt_centers'))
    # GPTCache currently allocates and normalizes a complete matrix per query.
    for n in (7000, 20000, 40000):
        vectors = list(old_vectors[:n])
        old = lambda: (lambda m: (m/(np.linalg.norm(m,axis=1,keepdims=True)+1e-9)) @ q)(np.stack(vectors))
        m = np.stack(vectors); m /= np.linalg.norm(m,axis=1,keepdims=True)+1e-9
        a, av = timing(old, 3); b, bv = timing(lambda:m@q, 20)
        output['scan_benchmarks'].append({'name':'gptcache_matrix_reuse','n':n,
            'scalar_seconds':a,'matrix_seconds':b,'speedup':a/b,
            'max_abs_score_delta':float(np.max(np.abs(av-bv))),'same_argmax':bool(av.argmax()==bv.argmax())})
    (OUT / 'assessment.json').write_text(json.dumps(output,indent=2)+'\n')
    print('saved', OUT / 'assessment.json', flush=True)


if __name__ == '__main__':
    main()
