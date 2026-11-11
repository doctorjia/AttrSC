#!/usr/bin/env python3
"""Read-only statistics and offline historical-cosine supplement for five raw runs.

Only this analysis directory is written. No imports of pipeline runners, model
calls, network calls, deserialization, or modification of experiment state.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import collections
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import struct
import numpy as np
import pyarrow.parquet as pq

ROOT = Path('/root/AttrSC')
OUT = Path(__file__).resolve().parent
CAMPAIGN = ROOT/'results/attrsc_lmarena_paper_ai_audit_v2'
DATA = ROOT/'results/attrsc_lmarena_paper_v1/data'
SQLITE = ROOT/'data/lmarena_arena_human_preference_140k_qa/qdrant_qwen3_embedding_8b/collection/lmarena_qa_answers_qwen3_embedding_8b/storage.sqlite'
METHODS = ['gptcache', 'filtered_gptcache', 'cortex', 'krites', 'vcache']
spec = importlib.util.spec_from_file_location('passive_vector_parser', ROOT/'scripts/backfill_attrsc_lmarena_confusion.py')
parser = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parser)

def read_json(path):
    return json.loads(path.read_text())

def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(4*1024**2), b''):
            digest.update(block)
    return digest.hexdigest()

def json_write(name, data):
    (OUT/name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')

def csv_write(name, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (OUT/name).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)

def quantiles(values):
    x = np.asarray(values, dtype=np.float64)
    if not len(x):
        return None
    return {'n': len(x), 'sum': float(x.sum()), 'mean': float(x.mean()),
            'p50': float(np.quantile(x, .5)), 'p95': float(np.quantile(x, .95)),
            'p99': float(np.quantile(x, .99)), 'max': float(x.max())}

def event_totals(events, labels, extra_tokens=0):
    n = len(events)
    hits = [e for e in events if e['kind'] == 'hit']
    h = len(hits)
    positive = [e for e in hits if labels[e['event_id']]['cosine'] >= .8]
    gross = sum(e['baseline_tokens'] for e in hits)
    credit = sum(e['baseline_tokens'] for e in positive)
    b = sum(e['baseline_tokens'] for e in events)
    return {'N': n, 'H': h, 'misses': n-h, 'hit_rate': h/n, 'baseline_tokens_B': b,
            'gross_reused_tokens': gross, 'replay_miss_tokens': b-gross,
            'gross_savings_ratio': gross/b, 'extra_llm_tokens': extra_tokens,
            'gross_minus_extra_tokens': gross-extra_tokens,
            'gross_minus_extra_tokens_per_event': (gross-extra_tokens)/n,
            'gross_minus_online_llm_ratio': (gross-extra_tokens)/b,
            'proxy_labeled_hits': h, 'proxy_positive_hits': len(positive),
            'proxy_negative_hits': h-len(positive), 'proxy_hit_risk': (h-len(positive))/h if h else None,
            'proxy_hit_precision': len(positive)/h if h else None,
            'proxy_valid_hit_rate': len(positive)/n, 'proxy_wrong_reuse_probability': (h-len(positive))/n,
            'proxy_credit_tokens': credit, 'proxy_credit_tokens_per_event': credit/n,
            'gross_reused_tokens_per_event': gross/n, 'proxy_credit_minus_online_llm_tokens': credit-extra_tokens,
            'proxy_credit_minus_online_llm_tokens_per_event': (credit-extra_tokens)/n,
            'proxy_credit_minus_online_llm_ratio': (credit-extra_tokens)/b}

def main():
    os.nice(10)
    order = read_json(DATA/'orders/calibration_seed_142.json')['query_ids']
    references = {r['query_id']:r['answer'] for r in pq.read_table(DATA/'reference_answers.parquet').to_pylist()}
    source_ids = {r['query_id']:r['source_row_id'] for r in pq.read_table(DATA/'eligible_requests.parquet', columns=['query_id','source_row_id']).to_pylist()}
    # Reuse a previously independently parsed export after verifying its full hash.
    # Canonical answer/source-row identity is checked again against current references.
    historical_dir = ROOT/'analysis/attrsc_lmarena_seed42_confusion_20261025'
    historical_summary = read_json(historical_dir/'summary.json')
    historical_path = historical_dir/'answer_vectors.npy'
    assert sha(historical_path) == historical_summary['files_sha256'][str(historical_path)]
    historical_order_path = ROOT/'results/attrsc_lmarena_streaming_v2/shared/order_seed_42.npy'
    historical_manifest = read_json(historical_order_path.parent/'manifest.json')
    assert sha(historical_order_path) == historical_manifest['artifacts']['order_seed_42.npy']['sha256']
    assert sha(ROOT/'data/attrsc_LMArena/train.parquet') == historical_manifest['source']['files']['queries']['sha256']
    historical_order = np.load(historical_order_path, allow_pickle=False)
    historical_vectors = np.load(historical_path, mmap_mode='r', allow_pickle=False)
    assert historical_vectors.shape == (len(historical_order),4096)
    positions = {int(qid):i for i,qid in enumerate(historical_order)}
    canonical = {r['id']:r for r in pq.read_table(ROOT/'data/attrsc_LMArena/train.parquet',
        columns=['id','source_row_id','response_gpt-4.1-nano']).to_pylist()}
    vectors = {}
    for qid in order:
        assert references[qid] == canonical[qid]['response_gpt-4.1-nano']
        assert source_ids[qid] == canonical[qid]['source_row_id']
        v = historical_vectors[positions[qid]]
        assert np.isfinite(v).all() and abs(np.linalg.norm(v)-1)<1e-10
        vectors[qid] = v
    print(f'Validated historical vector export and canonical identity for {len(vectors)} references',flush=True)
    fallback_ids = None
    ledger = read_json(CAMPAIGN/'m3/formal-cost-ledger.json')
    snapshot_path = Path(ledger['snapshot'])
    snapshot = read_json(snapshot_path)
    costs = {r['method']:r for r in snapshot['records']}
    all_results = []
    flat_rows, timing_rows, split_rows, sensitivity_rows = [], [], [], []
    hit_sets, positive_sets, negative_sets = {}, {}, {}
    all_labels = []
    provenance = {'sql_database': str(SQLITE), 'historical_all_qdrant_point_bytes_sha256': historical_summary['source_point_blobs_sha256_in_order'],
        'historical_answer_vector_export':str(historical_path),
        'historical_answer_vector_export_sha256':sha(historical_path),
        'historical_vector_order_path':str(historical_order_path),
        'historical_vector_order_sha256':sha(historical_order_path),
        'selected_reference_count': len(vectors), 'payload_text_exact_match_count': len(vectors),
        'dimension': 4096, 'normalization': 'float32 stored value converted to float64 then L2',
        'proxy_rule': 'cosine >= 0.8; exact reference text equality sets cosine=1',
        'fallback_embedding_query_ids': fallback_ids,
        'warning': 'Historical stored answer vectors can differ from live online encoder outputs. This is a separate offline proxy, not formal independent validity labels or human labels.',
        'source_files': {str(p):sha(p) for p in [DATA/'reference_answers.parquet',DATA/'eligible_requests.parquet',DATA/'baseline_tokens.parquet', DATA/'orders/calibration_seed_142.json',snapshot_path,ROOT/'scripts/backfill_attrsc_lmarena_confusion.py']}}
    for method in METHODS:
        run = next((CAMPAIGN/'calibration'/method).glob('*/seed-142'))
        result = read_json(run/'result.json')
        manifest = read_json(run/'run_manifest.json')
        events = [json.loads(line) for line in (run/'trace.jsonl').open()]
        assert result['status'] == 'COMPLETE' and result['accounting_complete']
        assert len(events) == result['cursor'] == len(order) == 8542
        assert [e['query_id'] for e in events] == order
        assert len({e['event_id'] for e in events}) == len(events)
        assert sha(run/'trace.jsonl') == result['artifacts']['trace.jsonl']
        labels, seen = {}, set()
        for event in events:
            qid = event['query_id']
            if event['kind'] == 'miss':
                assert event['answer'] == references[qid]
            else:
                candidate = event['audit']['candidate']
                origin = candidate['origin_query_id']
                assert origin in seen
                assert event['answer'] == candidate['answer'] == references[origin]
                exact = references[qid] == references[origin]
                cosine = 1. if exact else float(np.clip(np.dot(vectors[qid], vectors[origin]), -1,1))
                label = {'method':method,'event_id':event['event_id'],'position':event['position'],
                         'query_id':qid,'origin_query_id':origin,'baseline_tokens':event['baseline_tokens'],
                         'cosine':cosine,'proxy_positive':cosine>=.8,'exact_text_match':exact}
                labels[event['event_id']] = label
                all_labels.append(label)
            seen.add(qid)
        measured = costs[method]
        extra = sum(result['physical_llm_usage'].get(k,0) for k in ['input_tokens','output_tokens'])
        metrics = event_totals(events, labels, extra)
        assert metrics['H'] == measured['decisions']['hit']
        assert metrics['baseline_tokens_B'] == measured['replay_baseline_tokens_B']
        assert metrics['gross_reused_tokens'] == measured['gross_reused_tokens_before_validity']
        category_costs = collections.defaultdict(collections.Counter)
        for event in events:
            for cost in event['costs']:
                for key in ['calls','input_tokens','output_tokens','seconds','gpu_seconds','optimizer_steps']:
                    category_costs[cost['category']][key] += cost.get(key,0)
        latency = {}
        for scope in ['all','hit','miss']:
            selected = events if scope == 'all' else [e for e in events if e['kind']==scope]
            latency[scope] = {}
            for field in ['lookup_seconds','update_seconds','online_seconds','audit_hash_seconds']:
                stats = quantiles([e[field] for e in selected])
                latency[scope][field] = stats
                timing_rows.append({'method':method,'event_scope':scope,'field':field,**stats})
        for first, last, name in [(0,4271,'first_half'),(4271,8542,'second_half'),(0,512,'prefix_512'),(512,8542,'after_prefix_512')]:
            selected = events[first:last]
            local_extra = sum(c.get('input_tokens',0)+c.get('output_tokens',0) for e in selected for c in e['costs'] if c['category']!='embedding')
            split_rows.append({'method':method,'segment':name,'start_position':first,'end_position_exclusive':last,
                               **event_totals(selected,labels,local_extra)})
        for threshold in [.75,.8,.85,.9]:
            positives = [r for r in labels.values() if r['cosine']>=threshold]
            credit = sum(r['baseline_tokens'] for r in positives)
            sensitivity_rows.append({'method':method,'offline_cosine_threshold':threshold,'H':metrics['H'],
                'proxy_positive_hits':len(positives),'proxy_negative_hits':metrics['H']-len(positives),
                'proxy_hit_risk':1-len(positives)/metrics['H'],'proxy_credit_tokens':credit,
                'proxy_credit_minus_online_llm_tokens_per_event':(credit-extra)/8542})
        online_feedback = collections.Counter(str(e['online_feedback']['equivalent']) if e['online_feedback'] else 'absent' for e in events)
        online_verdict = collections.Counter(str(e['online_verdict']) for e in events)
        audit_reasons = collections.Counter(e['audit'].get('reason') for e in events)
        report = {'method':method,'run_directory':str(run),'config_id':run.parent.name,'seed':manifest['seed'],
            'parameters':manifest['parameters'],'run_binding':result['binding'],'metrics':metrics,
            'proxy_exact_text_positive_hits':sum(r['exact_text_match'] for r in labels.values()),
            'proxy_cosine_summary':quantiles([r['cosine'] for r in labels.values()]),
            'online_verdict':dict(online_verdict),'online_feedback':dict(online_feedback),'audit_reasons':dict(audit_reasons),
            'diagnostics':result['diagnostics'],'physical_llm_usage':result['physical_llm_usage'],
            'physical_embedding_usage':measured['physical_embedding_usage'],'event_costs_by_category':dict(category_costs),
            'latency_seconds':latency,'wall_seconds':measured['wall_seconds_runner_including_setup_and_export'],
            'sampled_peaks':measured['sampled_peaks'],'storage':measured['storage'],
            'admissions':sum(e['report']['admissions'] for e in events),
            'final_answer_bytes':events[-1]['report']['memory']['answer_bytes'],
            'synthetic_anchors':sum(e['report']['synthetic_anchors'] for e in events),
            'formal_validity_labels':None,'human_labels':None,
            'source_files':{str(run/name):sha(run/name) for name in ['trace.jsonl','result.json','run_manifest.json']}}
        all_results.append(report)
        flat_rows.append({'method':method,'config_id':run.parent.name,'seed':manifest['seed'],
            'parameters_json':json.dumps(manifest['parameters'],sort_keys=True),**metrics,
            'llm_calls':result['physical_llm_usage']['calls'],
            'llm_input_tokens':result['physical_llm_usage'].get('input_tokens',0),
            'llm_output_tokens':result['physical_llm_usage'].get('output_tokens',0),
            'embedding_calls':measured['physical_embedding_usage']['calls'],
            'embedding_input_tokens':measured['physical_embedding_usage']['input_tokens'],
            'online_mean_ms':1000*latency['all']['online_seconds']['mean'],
            'online_p50_ms':1000*latency['all']['online_seconds']['p50'],
            'online_p95_ms':1000*latency['all']['online_seconds']['p95'],
            'lookup_mean_ms':1000*latency['all']['lookup_seconds']['mean'],
            'wall_hours':report['wall_seconds']/3600,'final_entries':result['diagnostics']['entries'],
            'runner_peak_rss_gib':measured['sampled_peaks']['runner_rss_bytes']/1024**3,
            'service_peak_rss_gib':measured['sampled_peaks']['service_rss_bytes']/1024**3,
            'gpu_peak_mib':measured['sampled_peaks']['gpu_used_mib'],
            'archive_mib':measured['storage']['archive_bytes']/1024**2,
            'formal_validity_labels':'','human_labels':''})
        hit_sets[method] = {r['query_id'] for r in labels.values()}
        positive_sets[method] = {r['query_id'] for r in labels.values() if r['proxy_positive']}
        negative_sets[method] = hit_sets[method]-positive_sets[method]
        print(method, json.dumps(metrics), flush=True)
    pairs = []
    for i, left in enumerate(METHODS):
        for right in METHODS[i+1:]:
            both = hit_sets[left]&hit_sets[right]
            pairs.append({'method_a':left,'method_b':right,'both_hit':len(both),
                          'only_a_hit':len(hit_sets[left]-hit_sets[right]),'only_b_hit':len(hit_sets[right]-hit_sets[left]),
                          'both_miss':8542-len(hit_sets[left]|hit_sets[right]),
                          'both_hit_a_proxy_negative_b_positive':len(negative_sets[left]&positive_sets[right]),
                          'both_hit_a_proxy_positive_b_negative':len(positive_sets[left]&negative_sets[right])})
    json_write('summary.json',{'scope':'completed raw calibration trajectories; descriptive offline proxy supplement',
        'token_balance_scope':'online LLM input/output only; excludes offline audit, shared preparation, and embedding tokens; not formal S_valid',
        'formal_human_confusion_cells':None,'provenance':provenance,'records':all_results,
        'notes':['One seed and one parameter configuration per method; not final operating points, test results, or seed averages.',
                 'Historical answer-cosine >=0.8 is proxy only, not response validity for query or human correctness.',
                 'Proxy LLM-only balance = (sum baseline tokens at proxy-positive HITs - measured online LLM input/output tokens) / N; this is not formal S_valid and excludes shared preparation and independent offline audit.',
                 'Embedding tokens are separate resource usage; no currency conversion is available.',
                 'Latency excludes true MISS answer generation due to replay; online_seconds does not include audit state hashing or checkpoints.',
                 'Sampled GPU and service peaks can include service contention/loaded models; they are not attributed per-method GPU computation.',
                 'Online timing includes lookup, optional post-MISS answer encoding, and updates. Do not sum nested timing fields.',
                 'Absent formal audit labels remain null, not zero.']})
    csv_write('method_metrics.csv', flat_rows)
    csv_write('timing_statistics.csv', timing_rows)
    csv_write('segment_metrics.csv', split_rows)
    csv_write('proxy_threshold_sensitivity.csv', sensitivity_rows)
    csv_write('pairwise_decisions.csv', pairs)
    csv_write('hit_proxy_labels.csv', all_labels)
    print('Wrote analysis only to',OUT,flush=True)

if __name__ == '__main__':
    main()
