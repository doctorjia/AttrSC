#!/usr/bin/env python3
"""Read-only, independently recomputed historical-cosine diagnostics.

This does not run policies, label validity, or change the calibration campaign.
All paired differences below compare different evolved cache trajectories.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

ROOT = Path('/root/AttrSC')
OUT = Path(__file__).resolve().parent
OLD = ROOT / 'analysis/table_iv_fill_20261108/calibration'
DATA = ROOT / 'results/attrsc_lmarena_paper_v1/data'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()


def write_csv(name, rows):
    with (OUT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def main():
    prior = json.loads((OLD / 'summary.json').read_text())
    p = prior['provenance']
    for path, expected in p['source_files'].items():
        assert digest(path) == expected, path
    for path, expected in [(p['historical_answer_vector_export'], p['historical_answer_vector_export_sha256']),
                           (p['historical_vector_order_path'], p['historical_vector_order_sha256'])]:
        assert digest(path) == expected, path
    vec = np.load(p['historical_answer_vector_export'], mmap_mode='r', allow_pickle=False)
    ids = np.load(p['historical_vector_order_path'], allow_pickle=False)
    where = {int(q): i for i, q in enumerate(ids)}
    refs = {r['query_id']: r['answer'] for r in pq.read_table(DATA / 'reference_answers.parquet').to_pylist()}
    canonical = {r['id']:r['response_gpt-4.1-nano'] for r in pq.read_table(ROOT/'data/attrsc_LMArena/train.parquet', columns=['id','response_gpt-4.1-nano']).to_pylist()}
    query_order = json.loads((DATA/'orders/calibration_seed_142.json').read_text())['query_ids']
    for q in query_order:
        assert refs[q] == canonical[q]
        assert np.isfinite(vec[where[q]]).all()
        assert abs(np.linalg.norm(vec[where[q]]) - 1) < 1e-10
    traces, labels, rows, sensitivity = {}, {}, [], []
    for record in prior['records']:
        method = record['method']
        for path, expected in record['source_files'].items():
            assert digest(path) == expected, path
        events = [json.loads(line) for line in (Path(record['run_directory'])/'trace.jsonl').open()]
        assert [e['query_id'] for e in events] == query_order
        n = len(events)
        b = sum(e['baseline_tokens'] for e in events)
        extra = record['physical_llm_usage'].get('input_tokens', 0) + record['physical_llm_usage'].get('output_tokens', 0)
        cosines = {}
        seen = set()
        for e in events:
            q = e['query_id']
            if e['kind'] == 'hit':
                origin = e['audit']['candidate']['origin_query_id']
                assert origin in seen
                assert e['answer'] == refs[origin]
                equal = refs[q] == e['answer']
                cosines[e['position']] = 1.0 if equal else float(np.clip(np.dot(vec[where[q]], vec[where[origin]]), -1, 1))
            else:
                assert e['answer'] == refs[q]
            seen.add(q)
        pos = [e for e in events if e['kind']=='hit' and cosines[e['position']] >= .8]
        h = len(cosines)
        credit = sum(e['baseline_tokens'] for e in pos)
        gross = sum(e['baseline_tokens'] for e in events if e['kind']=='hit')
        assert credit == record['metrics']['proxy_credit_tokens']
        assert len(pos) == record['metrics']['proxy_positive_hits']
        rows.append(dict(method=method, N=n, H=h, proxy_positive=len(pos), proxy_negative=h-len(pos),
            proxy_negative_pct=(h-len(pos))/h*100, proxy_positive_hit_pct=len(pos)/n*100,
            proxy_wrong_reuse_pct=(h-len(pos))/n*100,
            proxy_credit_tokens=credit, proxy_credit_tokens_per_request=credit/n,
            proxy_credit_pct_B=credit/b*100,
            proxy_credit_minus_online_llm_pct_B=(credit-extra)/b*100,
            exact_reference_text_hits=sum(e['kind']=='hit' and e['answer']==refs[e['query_id']] for e in events),
            positive_mean_b=credit/len(pos), negative_mean_b=(gross-credit)/(h-len(pos)),
            answer_cosine_p50=float(np.quantile(list(cosines.values()),.5)),
            answer_cosine_p05=float(np.quantile(list(cosines.values()),.05)),
            answer_cosine_p95=float(np.quantile(list(cosines.values()),.95))))
        for threshold in (.75,.8,.85,.9):
            selected = [e for e in events if e['kind']=='hit' and cosines[e['position']]>=threshold]
            c = sum(e['baseline_tokens'] for e in selected)
            sensitivity.append(dict(method=method, answer_cosine_threshold=threshold,
                proxy_positive=len(selected), proxy_negative=h-len(selected),
                proxy_negative_pct=(h-len(selected))/h*100,proxy_credit_tokens=c,
                proxy_credit_tokens_per_request=c/n))
        traces[method] = events
        labels[method] = {e['position']: ('miss' if e['kind']=='miss' else 'proxy_positive' if cosines[e['position']]>=.8 else 'proxy_negative') for e in events}
    transitions = []
    displaced = []
    base = traces['gptcache']
    for method, events in traces.items():
        if method == 'gptcache':
            continue
        totals = {}
        old_displaced = []
        for a,b in zip(base, events):
            assert a['query_id']==b['query_id'] and a['position']==b['position']
            assert a['baseline_tokens']==b['baseline_tokens']
            key = labels['gptcache'][a['position']], labels[method][b['position']]
            row = totals.setdefault(key,dict(method_a='gptcache',method_b=method,
                state_a=key[0],state_b=key[1],events=0,tokens=0,same_served_answer=0))
            row['events'] += 1
            row['tokens'] += a['baseline_tokens']
            row['same_served_answer'] += a['answer_sha256']==b['answer_sha256']
            if a['kind']=='hit' and (b['kind']=='miss' or a['answer_sha256']!=b['answer_sha256']):
                old_displaced.append((a,b,key))
        transitions.extend(totals.values())
        c = lambda state: sum(a['baseline_tokens'] for a,b,k in old_displaced if k[0]==state)
        n = lambda state: sum(k[0]==state for a,b,k in old_displaced)
        delta = sum(b['baseline_tokens']*((labels[method][b['position']]=='proxy_positive')-(labels['gptcache'][a['position']]=='proxy_positive')) for a,b in zip(base,events))
        displaced.append(dict(comparison=f'gptcache -> {method}',
            displaced_proxy_negative_count=n('proxy_negative'),displaced_proxy_negative_tokens=c('proxy_negative'),
            displaced_proxy_positive_count=n('proxy_positive'),displaced_proxy_positive_tokens=c('proxy_positive'),
            delta_proxy_credit_tokens=delta,delta_proxy_credit_pct_B=delta/sum(e['baseline_tokens'] for e in base)*100,
            fixed_cache_state=False,independent_validity_labels=False))
    write_csv('proxy_metrics.csv',rows)
    write_csv('proxy_sensitivity.csv',sensitivity)
    write_csv('proxy_transitions.csv',transitions)
    write_csv('cross_trajectory_displaced_proxy.csv',displaced)
    (OUT/'proxy_diagnostics.json').write_text(json.dumps(dict(
        definition='Historical stored answer cosine >= 0.8; not independent answer validity.',
        notes=['All differences compare independently evolved calibration caches, not fixed snapshots.',
               'Exact reference-text equality is also not independent correctness.',
               'This analysis verifies existing historical-vector provenance and recomputes actual-hit dot products.'],
        source_files={str(OLD/'summary.json'):digest(OLD/'summary.json'),**p['source_files']},
        metrics=rows,sensitivity=sensitivity,transitions=transitions,displaced_proxy=displaced),indent=2)+'\n')
    print(json.dumps({'metrics':rows,'cross_trajectory_displaced_proxy':displaced},indent=2))


if __name__=='__main__':
    main()
