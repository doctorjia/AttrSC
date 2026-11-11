#!/usr/bin/env python3
"""Reproducible, read-only descriptive audit of the five completed seed-142 runs.

Writes only these three analysis artifacts alongside this script. No model calls,
network access, runner imports, or writes to experiment state. All rates describe
one observed calibration order; none are population estimates or validity labels.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import collections
import csv
import hashlib
import itertools
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow.parquet as pq

ROOT = Path('/root/AttrSC')
OUT = Path(__file__).resolve().parent
CAMPAIGN = ROOT / 'results/attrsc_lmarena_paper_ai_audit_v2'
DATA = ROOT / 'results/attrsc_lmarena_paper_v1/data'
METHODS = ['gptcache', 'filtered_gptcache', 'cortex', 'krites', 'vcache']


def read_json(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def content_id(value):
    # Experiment contracts hash canonical JSON, including string quotes/escapes.
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


def describe(values):
    x = np.asarray(values, dtype=np.float64)
    if not len(x):
        return None
    assert np.isfinite(x).all()
    result = {'n': len(x), 'sum': float(x.sum()), 'mean': float(x.mean()),
              'std_population': float(x.std()), 'min': float(x.min()), 'max': float(x.max())}
    result.update({f'p{int(q*100):02}': float(np.quantile(x, q))
                   for q in (.01, .05, .25, .5, .75, .9, .95, .99)})
    return result


def csv_write(name, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (OUT / name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def hit(e):
    return e['kind'] == 'hit'


def origin(e):
    candidate = e['audit'].get('candidate')
    return candidate.get('origin_query_id') if candidate else None


def normalize_query(text):
    return ' '.join(text.casefold().split())


def field_completeness(events):
    """Missing and explicit null values kept distinct, including sparse audit keys."""
    scopes = {'event': events, 'audit': [e['audit'] for e in events],
              'report': [e['report'] for e in events],
              'memory': [e['report']['memory'] for e in events]}
    result = {}
    for scope, values in scopes.items():
        result[scope] = {}
        for field in sorted(set().union(*(set(v) for v in values))):
            result[scope][field] = {
                'present': sum(field in v for v in values),
                'missing': sum(field not in v for v in values),
                'null': sum(field in v and v[field] is None for v in values),
            }
    return result


def aggregate(events, references, source):
    n = len(events)
    hits = [e for e in events if hit(e)]
    b = sum(e['baseline_tokens'] for e in events)
    gross = sum(e['baseline_tokens'] for e in hits)
    return {'requests': n, 'hits': len(hits), 'misses': n-len(hits),
            'hit_rate': len(hits)/n if n else None,
            'baseline_tokens': b, 'gross_reused_tokens_before_validity': gross,
            'gross_reuse_ratio': gross/b if b else None,
            'admissions': sum(e['report']['admissions'] for e in events),
            'misses_without_admission': sum(not hit(e) and e['report']['admissions']==0 for e in events),
            'hit_answer_same_as_own_reference': sum(e['answer_sha256']==references[e['query_id']]['answer_sha256'] for e in hits),
            'hit_query_exact_same_as_origin_query': sum(e['request']['query']==source[origin(e)]['query'] for e in hits),
            'hit_query_normalized_same_as_origin_query': sum(normalize_query(e['request']['query'])==normalize_query(source[origin(e)]['query']) for e in hits),
            'hit_origin_same_source_group': sum(e['source_group_id']==source[origin(e)]['source_group_id'] for e in hits)}


def longest_streak(events, wanted):
    return max((sum(1 for _ in group) for kind, group in itertools.groupby(events, lambda e:e['kind'])
                if kind==wanted), default=0)


def main():
    os.nice(10)
    queue_path = CAMPAIGN / 'm3/calibration-queue-active7-v1.json'
    snapshot_path = CAMPAIGN / 'm3/cost-snapshots/20261108T115702.json'
    order_path = DATA / 'orders/calibration_seed_142.json'
    source_path = DATA / 'eligible_requests.parquet'
    references_path = DATA / 'reference_answers.parquet'
    queue, snapshot = read_json(queue_path), read_json(snapshot_path)
    order = read_json(order_path)['query_ids']
    assert len(order)==len(set(order))==8542
    source = {r['query_id']:r for r in pq.read_table(source_path).to_pylist()}
    references = {r['query_id']:r for r in pq.read_table(references_path).to_pylist()}
    jobs = {m:next(j for j in queue['jobs'] if j['method']==m) for m in METHODS}
    ledger = {r['method']:r for r in snapshot['records']}
    all_events, records, segment_rows, pairs = {}, [], [], []
    provenance = {str(p):sha(p) for p in [queue_path,snapshot_path,order_path,source_path,references_path]}
    group_seen, text_seen = set(), set()
    previous_group, previous_query = {}, {}
    for qid in order:
        s = source[qid]
        normalized = normalize_query(s['query'])
        previous_group[qid] = s['source_group_id'] in group_seen
        previous_query[qid] = normalized in text_seen
        group_seen.add(s['source_group_id'])
        text_seen.add(normalized)
    for method in METHODS:
        run = Path(jobs[method]['output'])
        result = read_json(run/'result.json')
        manifest = read_json(run/'run_manifest.json')
        trace_path = run/'trace.jsonl'
        trace_sha = sha(trace_path)
        assert trace_sha==result['artifacts']['trace.jsonl']==ledger[method]['artifacts']['trace_sha256']
        assert sha(run/'result.json')==ledger[method]['artifacts']['result_sha256']
        assert sha(run/'answers.parquet')==result['artifacts']['answers.parquet']
        assert result['status']=='COMPLETE' and result['accounting_complete']
        assert result['cursor']==result['expected_requests']==manifest['expected_requests']==len(order)
        assert manifest['order_sha256']==jobs[method]['order_sha256']
        assert manifest['order_sha256']==content_id(order)
        assert manifest['binding']==result['binding']==ledger[method]['run_binding']
        assert manifest['parameters']==jobs[method]['parameters']
        assert manifest['seed']==142 and manifest['split']=='calibration'
        events = [json.loads(line) for line in trace_path.open()]
        assert len(events)==len(order)
        assert len({e['event_id'] for e in events})==len(events)
        assert [e['position'] for e in events]==list(range(len(order)))
        assert [e['query_id'] for e in events]==order
        source_origin = ledger[method]['execution_origin']
        carry = ledger[method].get('carried_forward_from')
        if carry:
            old = Path(carry['path'])
            assert old.stat().st_size==carry['bytes'] and sha(old)==carry['sha256']
            assert read_json(old)['receipt_id']==carry['receipt_id']
            provenance[str(old)] = sha(old)
        for p in [trace_path,run/'run_manifest.json',run/'result.json']:
            provenance[str(p)] = sha(p)
        seen = set()
        cumulative_admissions = 0
        for e in events:
            qid = e['query_id']
            assert e['event_id']==f"{result['binding']}:{e['position']}"
            for key in ['source_group_id','source_battle_id','evaluation_session_id']:
                assert e[key]==source[qid][key]
            assert e['request']['query']==source[qid]['query']
            assert e['reference_task_id']==references[qid]['reference_task_id']
            assert content_id(e['answer'])==e['answer_sha256']
            assert e['kind'] in ('hit','miss')
            if hit(e):
                assert e['served_kind']=='verbatim_cache'
                assert origin(e) in seen
                assert e['answer']==e['audit']['candidate']['answer']==references[origin(e)]['answer']
            else:
                assert e['served_kind']=='replay_reference'
                assert e['answer_sha256']==references[qid]['answer_sha256']
            cumulative_admissions += e['report']['admissions']
            assert e['report']['memory']['entries']==cumulative_admissions
            seen.add(qid)
        assert cumulative_admissions==result['diagnostics']['entries']
        metrics = aggregate(events,references,source)
        assert metrics['hits']==ledger[method]['decisions']['hit']
        assert metrics['misses']==ledger[method]['decisions']['miss']
        assert metrics['baseline_tokens']==ledger[method]['replay_baseline_tokens_B']
        assert metrics['gross_reused_tokens_before_validity']==ledger[method]['gross_reused_tokens_before_validity']
        hits = [e for e in events if hit(e)]
        valid_scores = [e for e in events if e['audit'].get('score') is not None and not (e['position']==0 and e['audit']['score']==-1)]
        score_stats = {scope:describe([e['audit']['score'] for e in valid_scores if scope=='all' or e['kind']==scope]) for scope in ['all','hit','miss']}
        candidate_counts = collections.Counter(origin(e) for e in hits)
        feedback = [e['online_feedback'] for e in events if e['online_feedback'] is not None]
        record = {'method':method, 'config_id':jobs[method]['config_id'], 'parameters':manifest['parameters'],
            'run_directory':str(run), 'run_binding':result['binding'], 'execution_origin':source_origin,
            'carry_forward_source':carry, 'metrics':metrics, 'final_entries':result['diagnostics']['entries'],
            'final_answer_bytes_reported':events[-1]['report']['memory']['answer_bytes'],
            'admissions_equal_final_entries_every_prefix':True,
            'synthetic_anchors_created':sum(e['report']['synthetic_anchors'] for e in events),
            'served_kind_counts':dict(collections.Counter(e['served_kind'] for e in events)),
            'audit_reason_counts':dict(collections.Counter(e['audit']['reason'] for e in events)),
            'online_verdict_counts':dict(collections.Counter(str(e['online_verdict']) for e in events)),
            'online_feedback_equivalent_counts':dict(collections.Counter(str(f['equivalent']) for f in feedback)),
            'online_feedback_answer_cosine':describe([f['cosine'] for f in feedback]),
            'online_feedback_is_independent_validity_label':False,
            'unique_hit_origin_queries':len(candidate_counts),
            'max_hits_from_one_origin_query':max(candidate_counts.values(),default=0),
            'reused_origin_hit_count_distribution':describe(list(candidate_counts.values())),
            'first_hit_position_zero_based':hits[0]['position'] if hits else None,
            'longest_hit_streak':longest_streak(events,'hit'), 'longest_miss_streak':longest_streak(events,'miss'),
            'query_similarity':score_stats,
            'score_null_count':sum(e['audit'].get('score') is None for e in events),
            'score_empty_sentinel_excluded':sum(e['position']==0 and e['audit'].get('score')==-1 for e in events),
            'candidate_identity_available_events':sum(origin(e) is not None for e in events),
            'field_completeness':field_completeness(events), 'diagnostics':result['diagnostics']}
        if method=='filtered_gptcache':
            gates = [e['audit'] for e in events]
            total = sum(a['total_entries'] for a in gates)
            kept = sum(a['tier1_candidates'] for a in gates)
            assert all(a['total_entries']==a['tier1_candidates']+a['rejected_entries'] for a in gates)
            record['gate_observed_on_own_trajectory']={
                'candidate_event_exposures_before':total, 'candidate_event_exposures_after':kept,
                'rejected_candidate_event_exposures':total-kept,
                'weighted_rejection_fraction':(total-kept)/total,
                'events_with_any_rejected_candidate':sum(a['rejected_entries']>0 for a in gates),
                'events_with_no_candidate_after_gate':sum(a['tier1_candidates']==0 for a in gates),
                'nonempty_events_with_no_candidate_after_gate':sum(a['total_entries']>0 and a['tier1_candidates']==0 for a in gates),
                'per_event_rejection_fraction':describe([a['rejected_entries']/a['total_entries'] for a in gates if a['total_entries']]),
                'candidate_counts_before':describe([a['total_entries'] for a in gates]),
                'candidate_counts_after':describe([a['tier1_candidates'] for a in gates]),
                'not_a_common_snapshot_ablation':True}
        record['hit_origin_distance_positions'] = describe([e['position']-order.index(origin(e)) for e in hits])
        records.append(record)
        all_events[method]=events
        masks = []
        n = len(events)
        quartile_sizes = [len(part) for part in np.array_split(np.arange(n), 4)]
        quartile_edges = np.concatenate(([0], np.cumsum(quartile_sizes))).tolist()
        for i in range(4):
            start,end = quartile_edges[i],quartile_edges[i+1]
            masks.append(('order_quartile',f'Q{i+1}',lambda e,s=start,t=end:s<=e['position']<t))
        for name,start,end in [('first_half',0,n//2),('second_half',n//2,n),('prefix_512',0,512),('after_prefix_512',512,n)]:
            masks.append(('order_period',name,lambda e,s=start,t=end:s<=e['position']<t))
        for v in [False,True]:
            masks.extend([
                ('prefix_needed',str(v),lambda e,v=v:source[e['query_id']]['prefix_needed']==v),
                ('context_nonempty',str(v),lambda e,v=v:bool(json.loads(e['request']['context_json']))==v),
                ('previous_source_group',str(v),lambda e,v=v:previous_group[e['query_id']]==v),
                ('previous_normalized_query',str(v),lambda e,v=v:previous_query[e['query_id']]==v)])
        for v in sorted({source[q]['source_winner'] for q in order}):
            masks.append(('source_winner',v,lambda e,v=v:source[e['query_id']]['source_winner']==v))
        for name,lo,hi in [('zero',0,1),('1_to_5',1,6),('6_to_20',6,21),('21_plus',21,10**12)]:
            masks.append(('original_neighbor_count',name,lambda e,l=lo,h=hi:l<=source[e['query_id']]['original_neighbor_count']<h))
        for name,lo,hi in [('1_to_32',0,33),('33_to_128',33,129),('129_to_512',129,513),('513_to_2048',513,2049),('2049_plus',2049,10**12)]:
            masks.append(('query_chars',name,lambda e,l=lo,h=hi:l<=len(e['request']['query'])<h))
        for family,name,predicate in masks:
            selected=[e for e in events if predicate(e)]
            row = {'method':method,'segment_family':family,'segment':name,
                   **aggregate(selected,references,source)}
            if family in ('order_quartile','order_period') and selected:
                row.update(start_position_zero_based=selected[0]['position'],
                           end_position_exclusive=selected[-1]['position']+1)
            segment_rows.append(row)
        for name,lo,hi in [('under_0.5',-2,.5),('0.5_to_0.7',.5,.7),('0.7_to_0.8',.7,.8),('0.8_to_0.82',.8,.82),('0.82_to_0.9',.82,.9),('0.9_to_0.95',.9,.95),('0.95_plus',.95,2)]:
            selected=[e for e in valid_scores if lo<=e['audit']['score']<hi]
            segment_rows.append({'method':method,'segment_family':'own_candidate_cosine','segment':name,
                                 **aggregate(selected,references,source)})
        print(method,json.dumps(metrics),flush=True)
    for left,right in itertools.combinations(METHODS,2):
        a,b = all_events[left],all_events[right]
        assert [(e['position'],e['query_id'],e['source_group_id'],e['source_battle_id'],e['evaluation_session_id']) for e in a]==[(e['position'],e['query_id'],e['source_group_id'],e['source_battle_id'],e['evaluation_session_id']) for e in b]
        zipped = list(zip(a,b))
        both = [(x,y) for x,y in zipped if hit(x) and hit(y)]
        candidates = [(x,y) for x,y in zipped if origin(x) is not None and origin(y) is not None]
        first_decision = next(((x,y) for x,y in zipped if hit(x)!=hit(y)),None)
        first_answer = next(((x,y) for x,y in zipped if x['answer_sha256']!=y['answer_sha256']),None)
        union = sum(hit(x) or hit(y) for x,y in zipped)
        pair = {'method_a':left,'method_b':right,'requests':len(a),'both_hit':len(both),
                'only_a_hit':sum(hit(x) and not hit(y) for x,y in zipped),
                'only_b_hit':sum(not hit(x) and hit(y) for x,y in zipped),
                'both_miss':sum(not hit(x) and not hit(y) for x,y in zipped),
                'hit_jaccard':len(both)/union if union else None,
                'same_decision_rate':sum(hit(x)==hit(y) for x,y in zipped)/len(a),
                'same_served_answer_all':sum(x['answer_sha256']==y['answer_sha256'] for x,y in zipped),
                'both_hit_same_answer':sum(x['answer_sha256']==y['answer_sha256'] for x,y in both),
                'both_hit_different_answer':sum(x['answer_sha256']!=y['answer_sha256'] for x,y in both),
                'both_hit_same_origin_query':sum(origin(x)==origin(y) for x,y in both),
                'both_candidate_identity_available':len(candidates),
                'both_candidate_identity_available_same_origin':sum(origin(x)==origin(y) for x,y in candidates),
                'both_candidate_identity_available_different_origin':sum(origin(x)!=origin(y) for x,y in candidates),
                'first_decision_divergence_position_zero_based':first_decision[0]['position'] if first_decision else None,
                'first_decision_divergence_query_id':first_decision[0]['query_id'] if first_decision else None,
                'first_answer_divergence_position_zero_based':first_answer[0]['position'] if first_answer else None,
                'first_answer_divergence_query_id':first_answer[0]['query_id'] if first_answer else None,
                'event_ids_equal_across_methods':False,
                'comparison_scope':'same requests/order; independent endogenous cache states; not same-snapshot ablation'}
        pairs.append(pair)
    payload={'created_at_hkt':datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat(),
        'scope':'Five complete raw calibration trajectories, one parameter setting each, seed 142; descriptive only',
        'event_alignment':{'within_run_event_id_unique':True,'event_id_format':'method-specific run_binding:position',
            'cross_method_join_keys':['position','query_id'],'cross_method_verified_extra_keys':['source_group_id','source_battle_id','evaluation_session_id'],
            'cross_method_identical_request_order':True,'requests_per_method':len(order),
            'same_event_id_across_methods':False},
        'dataset_fields_absent':['hard_negative','anchor_request_type'],
        'unavailable_metrics':{'hard_negative_request_statistics':None,'anchor_request_statistics':None,'independent_answer_validity':None,'same_snapshot_candidate_displacement':None},
        'definitions':{
            'hit_rate':'H/N; no quality correction',
            'gross_reused_tokens_before_validity':'sum baseline_tokens over HIT events; replay counterfactual token quantity, not measured calls avoided or valid savings',
            'query_similarity':'audit.score; exclude null and Krites first empty-cache -1 sentinel; Krites scores follow its staged candidate procedure, not one common candidate set',
            'query_normalization':'casefold then whitespace collapse; descriptive only, not semantic equivalence',
            'same_reference_answer':'exact canonical-JSON SHA-256 equality of served answer and own replay reference; not independent correctness',
            'source_winner':'source arena metadata; not cache-answer correctness label',
            'quartiles':'np.array_split into four sequential blocks; N=8542 yields zero-based half-open intervals [0,2136), [2136,4272), [4272,6407), [6407,8542); sizes 2136,2136,2135,2135',
            'halves':'Independent equal halves [0,4271), [4271,8542), each 4271 events; half boundaries do not coincide with quartile boundary 4272',
            'candidate_event_exposures':'one cache candidate counted once per lookup where available; repeated across events, not unique cache entries',
            'candidate_comparison':'only rows where both audit.candidate.origin_query_id exist; Krites does not expose candidate identity on MISS',
            'synthetic_anchors_created':'vCache training anchors in report; not request type or extra independent requests'},
        'validation':{'all_result_complete':True,'all_accounting_complete':True,'trace_and_answers_hashes_match_result':True,
            'result_and_trace_hashes_match_immutable_cost_snapshot':True,'carry_forward_receipt_original_hashes_match':True,
            'all_answers_match_recorded_sha256':True,'all_misses_equal_own_reference':True,'all_hit_origin_queries_earlier_in_order':True,
            'all_hits_equal_recorded_origin_reference':True,'all_event_counts_and_gross_tokens_reconcile_cost_snapshot':True},
        'provenance_sha256':provenance,'records':records,'pairwise':pairs,
        'notes':['Only analysis files written; no experiments or evaluation calls.',
            'Online Cortex verdicts and vCache answer-cosine feedback are algorithm internals, not independent validity labels.',
            'No seed variation, confidence intervals, final operating points, or test-set estimates inferred.',
            'Cross-trajectory hit/candidate/answer differences cannot identify isolated causal gate effects.']}
    (OUT/'trajectory_stats.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    csv_write('trajectory_segments.csv',segment_rows)
    csv_write('pairwise_hits.csv',pairs)
    print('Wrote',len(records),'methods,',len(segment_rows),'segments,',len(pairs),'pairs.',flush=True)


if __name__=='__main__':
    main()
