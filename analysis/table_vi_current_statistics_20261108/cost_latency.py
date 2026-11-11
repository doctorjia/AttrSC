#!/usr/bin/env python3
"""Recompute costs/timings for five completed active-scope calibration runs.

Read-only inputs; no runner imports, model calls, network, or checkpoint loading.
Writes only cost_latency*.json/csv beside this script. Missing measurements stay
None (empty CSV cells). All cost and latency scopes are explicit in the output.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import collections
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow.parquet as pq

ROOT = Path('/root/AttrSC')
OUT = Path(__file__).resolve().parent
CAMPAIGN = ROOT / 'results/attrsc_lmarena_paper_ai_audit_v2'
DATA = ROOT / 'results/attrsc_lmarena_paper_v1/data'
METHODS = ('gptcache', 'filtered_gptcache', 'cortex', 'krites', 'vcache')
EXPECTED_CONFIGS = ('0bf4fa632ca2', '0bf4fa632ca2', '0bf4fa632ca2', '03c8ee0eb762', '064d6c97cdcc')


def read(path):
    return json.loads(Path(path).read_text())


def lines(path):
    path = Path(path)
    return [json.loads(line) for line in path.open() if line.strip()] if path.exists() else []


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()


def content_id(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':')).encode()).hexdigest()


def identity(doc, key):
    assert content_id({k: v for k, v in doc.items() if k != key}) == doc[key]


def check_record(ref):
    path = Path(ref['path'])
    assert path.stat().st_size == ref['bytes'] and sha(path) == ref['sha256']


def stats(values):
    x = np.array([v for v in values if v is not None], dtype=float)
    assert np.isfinite(x).all()
    n = len(values)
    base = {'observations': len(x), 'expected': n, 'missing': n-len(x),
            'missing_rate': (n-len(x))/n if n else None}
    return {**base, **({k: None for k in ('sum', 'mean', 'std', 'min', 'p25', 'p50', 'p75', 'p90', 'p95', 'p99', 'max')}
                      if not len(x) else {'sum': float(x.sum()), 'mean': float(x.mean()),
                      'std': float(x.std(ddof=1)) if len(x)>1 else None, 'min': float(x.min()),
                      **{f'p{p}': float(np.quantile(x, p/100)) for p in (25, 50, 75, 90, 95, 99)},
                      'max': float(x.max())})}


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    os.nice(10)
    queue_path = CAMPAIGN / 'm3/calibration-queue-active7-v1.json'
    queue = read(queue_path)
    identity(queue, 'queue_id')
    order_path = DATA / 'orders/calibration_seed_142.json'
    order = read(order_path)['query_ids']
    assert len(order) == 8542 and len(set(order)) == 8542
    baseline_path = DATA / 'baseline_tokens.parquet'
    tokens = {r['query_id']: r for r in pq.read_table(baseline_path).to_pylist()}
    B_in = sum(tokens[q]['input_tokens'] for q in order)
    B_out = sum(tokens[q]['output_tokens'] for q in order)
    B = B_in + B_out
    assert B == 9490544
    sources = {str(p): sha(p) for p in (queue_path, order_path, baseline_path, DATA/'protocol.json')}
    rows, detailed, timing_rows, category_rows, missing_rows, verifier_rows = [], [], [], [], [], []
    for method, config in zip(METHODS, EXPECTED_CONFIGS):
        matches = [j for j in queue['jobs'] if j['method']==method and j['config_id']==config and j['seed']==142]
        assert len(matches)==1
        job = matches[0]
        run = Path(job['output'])
        jid = content_id(job)
        receipt_path = CAMPAIGN / 'm3/controller_active7_v1/job-receipts' / f'{jid}.json'
        receipt = read(receipt_path)
        identity(receipt, 'receipt_id')
        assert receipt['queue_id']==queue['queue_id'] and receipt['scope_id']==queue['scope_id']
        assert receipt['status']=='COMPLETE_RAW_TRAJECTORY' and receipt['job_id']==jid
        for ref in (receipt['result']['manifest'], receipt['result']['result'], receipt['measurement_receipt']):
            check_record(ref)
        if receipt.get('carried_forward_from'):
            check_record(receipt['carried_forward_from'])
            original = read(receipt['carried_forward_from']['path'])
            identity(original, 'receipt_id')
            assert original['receipt_id']==receipt['carried_forward_from']['receipt_id']
        result = read(run/'result.json')
        manifest = read(run/'run_manifest.json')
        measured = read(receipt['measurement_receipt']['path'])
        assert measured['exit_code']==0 and result['status']=='COMPLETE' and result['accounting_complete']
        assert not result['unmeasured_interruption'] and not result['failed_work'] and not result['setup_costs']
        assert manifest['binding']==result['binding']==receipt['result']['binding']
        assert manifest['order_sha256']==job['order_sha256']==content_id(order)
        assert manifest['method']==method and manifest['parameters']==job['parameters']
        for name, expected_sha in result['artifacts'].items():
            assert sha(run/name)==expected_sha
        es = lines(run/'trace.jsonl')
        resource_events = lines(run/'resources.jsonl')
        assert len(es)==result['cursor']==result['expected_requests']==8542
        assert [e['query_id'] for e in es]==order
        assert [e['position'] for e in es]==list(range(8542))
        assert [e['event_id'] for e in es]==[f"{result['binding']}:{i}" for i in range(8542)]
        assert [e['event_id'] for e in resource_events]==[e['event_id'] for e in es]
        assert all(e['baseline_tokens']==tokens[e['query_id']]['baseline_tokens'] for e in es)
        assert all(e['served_kind']=='replay_reference' for e in es if e['kind']=='miss')
        hits = [e for e in es if e['kind']=='hit']
        misses = [e for e in es if e['kind']=='miss']
        assert len(hits)+len(misses)==8542
        gross = sum(e['baseline_tokens'] for e in hits)
        gen_in = sum(tokens[e['query_id']]['input_tokens'] for e in misses)
        gen_out = sum(tokens[e['query_id']]['output_tokens'] for e in misses)
        gen = gen_in+gen_out
        assert gen+gross==B

        usage = lines(run/'usage.jsonl')
        starts = {u['call_id']:u for u in usage if u['kind']=='start'}
        receipts = {u['call_id']:u for u in usage if u['kind']=='receipt'}
        ends = {u['call_id']:u for u in usage if u['kind']=='end'}
        assert len(usage)==3*len(receipts) and set(starts)==set(receipts)==set(ends)
        assert all(u['status']=='returned' for u in ends.values())
        assert all(0<=u['position']<8542 and u['role']=='online_verifier' for u in receipts.values())
        aux_in = sum(u['input_tokens'] for u in receipts.values())
        aux_out = sum(u['output_tokens'] for u in receipts.values())
        aux = aux_in+aux_out
        physical = {'calls':len(receipts), 'input_tokens':aux_in, 'output_tokens':aux_out, 'unknown_calls':0}
        assert all(physical[k]==result['physical_llm_usage'].get(k,0) for k in physical)
        assert all(physical[k]==receipt['result']['llm_usage'].get(k,0) for k in physical)
        verifier_groups={}
        paid_positions={u['position'] for u in receipts.values()}
        for verdict in ('valid','invalid','unresolved'):
            selected=[u for u in receipts.values() if es[u['position']]['online_verdict']==verdict]
            verdict_events=[e for e in es if e['online_verdict']==verdict]
            verifier_groups[verdict]={'verdict_events':len(verdict_events),'calls':len(selected),
                'input_tokens':sum(u['input_tokens'] for u in selected),
                'output_tokens':sum(u['output_tokens'] for u in selected),
                'total_tokens':sum(u['input_tokens']+u['output_tokens'] for u in selected),
                'receipt_seconds':sum(u['seconds'] for u in selected),
                'no_call_positions':[e['position'] for e in verdict_events if e['position'] not in paid_positions]}
        if method=='cortex':
            assert verifier_groups['unresolved']['calls']==0
            assert verifier_groups['unresolved']['no_call_positions']==[5562,7600,7926]
        for verdict, group in verifier_groups.items():
            verifier_rows.append({'method':method,'online_verdict':verdict,
                **{k:v for k,v in group.items() if k!='no_call_positions'},
                'no_call_events':len(group['no_call_positions'])})
        emb = lines(run/'embedding-usage.jsonl')
        assert all(u['success'] and u['http_status']==200 and u['input_tokens'] is not None for u in emb)
        emb_calls=sum(u['calls'] for u in emb)
        emb_tokens=sum(u['input_tokens'] for u in emb)
        assert emb_calls==receipt['result']['embedding_usage']['calls']
        assert emb_tokens==receipt['result']['embedding_usage']['input_tokens']
        if emb:
            assert all(u['role']=='online_answer_encoding' for u in emb)
            assert emb_calls==2*sum(e['online_feedback'] is not None for e in es)
        categories = collections.defaultdict(collections.Counter)
        for e in es:
            for c in e['costs']:
                for k in ('calls','input_tokens','output_tokens','seconds','gpu_seconds','optimizer_steps'):
                    if c.get(k) is not None:
                        categories[c['category']][k]+=c[k]
        assert sum(c['input_tokens']+c['output_tokens'] for cat,c in categories.items() if cat!='embedding')==aux
        for cat, values in categories.items():
            category_rows.append({'method':method,'category':cat,**dict(values),
                'note':'event counters; embedding calls include cached query-vector access; physical embedding tokens are in separate receipts'})
        timing={}
        for group, events in [('all',es),('hit',hits),('miss',misses)]:
            timing[group]={}
            for field in ('lookup_seconds','update_seconds','online_seconds','audit_hash_seconds'):
                st=stats([e.get(field) for e in events])
                assert st['missing']==0
                timing[group][field]=st
                timing_rows.append({'method':method,'scope':group,'field':field,**st})
            timing[group]['baseline_tokens']=stats([e['baseline_tokens'] for e in events])
        latency=timing['all']['online_seconds']
        hash_time=timing['all']['audit_hash_seconds']['sum']
        wall=measured['wall_seconds']
        pointer=read(run/'checkpoint-archive.json')
        archive_receipt=read(pointer['receipt'])
        identity(archive_receipt,'receipt_id')
        assert pointer['receipt_id']==receipt['checkpoint_archive']['receipt_id']==archive_receipt['receipt_id']
        archive=Path(pointer['archive'])
        assert archive.stat().st_size==receipt['checkpoint_archive']['archive_bytes']
        assert sha(archive)==archive_receipt['archive_sha256']==receipt['checkpoint_archive']['archive_sha256']
        samples_path=Path(receipt['measurement_receipt']['path'].replace('-receipt.json','-resources.jsonl'))
        samples=lines(samples_path)
        sample_statistics={k:stats([s.get(k) for s in samples]) for k in
            ('runner_rss_bytes','service_rss_bytes','gpu_used_mib','gpu_util_percent','available_ram_bytes','free_disk_bytes')}
        sample_times=[datetime.fromisoformat(s['at_hkt']).timestamp() for s in samples]
        sample_gaps=stats([b-a for a,b in zip(sample_times,sample_times[1:])])
        for k,v in measured['sampled_peaks'].items():
            assert max(s.get(k,0) or 0 for s in samples)==v
        memory=es[-1]['report']['memory']
        event_peak=max(e['report']['memory']['peak_rss_bytes'] for e in es)
        # Every unknown cell below is deliberately null, not an unmeasured zero.
        row={'method':method,'config_id':config,'seed':142,'N':8542,'H':len(hits),'misses':len(misses),
             'hit_rate_pct':100*len(hits)/8542,
             'baseline_counterfactual_input_tokens':B_in,'baseline_counterfactual_output_tokens':B_out,
             'baseline_counterfactual_total_tokens':B,'baseline_tokens_per_request':B/8542,
             'replay_backend_input_tokens':gen_in,'replay_backend_output_tokens':gen_out,'replay_backend_total_tokens':gen,
             'gross_reused_input_tokens':B_in-gen_in,'gross_reused_output_tokens':B_out-gen_out,
             'gross_reused_tokens':gross,'gross_reused_tokens_per_request':gross/8542,
             'gross_savings_pct':100*gross/B,'actual_backend_generation_calls':0,
             'actual_backend_generation_tokens':0,'actual_online_aux_llm_calls':len(receipts),
             'actual_online_aux_input_tokens':aux_in,'actual_online_aux_output_tokens':aux_out,
             'actual_online_aux_total_tokens':aux,'aux_llm_tokens_per_request':aux/8542,
             'aux_llm_call_rate_pct':100*len(receipts)/8542,
             'replay_plus_aux_llm_total_tokens':gen+aux,'replay_plus_aux_llm_tokens_per_request':(gen+aux)/8542,
             'replay_plus_aux_llm_cost_ratio':(gen+aux)/B,
             'gross_minus_aux_llm_tokens':gross-aux,'gross_minus_aux_llm_tokens_per_request':(gross-aux)/8542,
             'gross_minus_aux_llm_savings_pct':100*(gross-aux)/B,
             'logical_backend_plus_aux_calls':len(misses)+len(receipts),
             'logical_call_savings_pct':100*(len(hits)-len(receipts))/8542,
             'online_physical_embedding_calls':emb_calls,'online_physical_embedding_input_tokens':emb_tokens,
             'online_embedding_tokens_per_request':emb_tokens/8542,
             'cached_query_vector_accesses':8542,
             'formal_valid_token_credit':None,'formal_S_valid':None,
             'complete_end_to_end_cost_tokens':None,'currency_cost':None,'currency_savings':None,
             'baseline_measured_latency_ms':None,'end_to_end_mean_ms':None,'latency_speedup':None,
             'online_overhead_sum_seconds':latency['sum'],'online_overhead_mean_ms':latency['mean']*1000,
             **{f'online_overhead_{q}_ms':latency[q]*1000 for q in ('p50','p90','p95','p99','max')},
             'hit_online_mean_ms':timing['hit']['online_seconds']['mean']*1000,
             'hit_online_p50_ms':timing['hit']['online_seconds']['p50']*1000,
             'hit_online_p95_ms':timing['hit']['online_seconds']['p95']*1000,
             'hit_online_p99_ms':timing['hit']['online_seconds']['p99']*1000,
             'miss_online_mean_ms':timing['miss']['online_seconds']['mean']*1000,
             'miss_online_p50_ms':timing['miss']['online_seconds']['p50']*1000,
             'miss_online_p95_ms':timing['miss']['online_seconds']['p95']*1000,
             'miss_online_p99_ms':timing['miss']['online_seconds']['p99']*1000,
             'lookup_mean_ms':timing['all']['lookup_seconds']['mean']*1000,
             'update_mean_ms':timing['all']['update_seconds']['mean']*1000,
             'audit_hash_sum_seconds':hash_time,'audit_hash_wall_share_pct':100*hash_time/wall,
             'runner_wall_seconds':wall,'runner_wall_hours':wall/3600,
             'runner_wall_per_request_ms':1000*wall/8542,
             'wall_less_online_less_hash_seconds':wall-latency['sum']-hash_time,
             'runner_sampled_peak_rss_gib':measured['sampled_peaks']['runner_rss_bytes']/1024**3,
             'runner_event_recorded_peak_rss_gib':event_peak/1024**3,
             'shared_service_sampled_peak_rss_gib':measured['sampled_peaks']['service_rss_bytes']/1024**3,
             'whole_device_sampled_peak_vram_mib':measured['sampled_peaks']['gpu_used_mib'],
             'whole_device_sampled_mean_gpu_util_pct':sample_statistics['gpu_util_percent']['mean'],
             'whole_device_sampled_p95_gpu_util_pct':sample_statistics['gpu_util_percent']['p95'],
             'resource_sample_count':len(samples),'resource_sample_gap_max_seconds':sample_gaps['max'],
             'method_attributed_gpu_seconds':None,'method_attributed_peak_vram':None,
             'final_entries':memory['entries'],'final_answer_bytes':memory['answer_bytes'],
             'answer_bytes_per_final_entry':memory['answer_bytes']/memory['entries'],
             'cache_embedding_bytes':memory['embedding_bytes'],'cache_index_bytes':memory['index_bytes'],
             'training_calls':categories['training']['calls'],'optimizer_steps':categories['training']['optimizer_steps'],
             'training_seconds':categories['training']['seconds'],
             'archive_mib':archive.stat().st_size/1024**2,
             'uncompressed_at_archive_mib':archive_receipt['uncompressed_bytes']/1024**2,
             'archive_size_ratio':archive.stat().st_size/archive_receipt['uncompressed_bytes'],
             'preserved_checkpoint_mib':receipt['checkpoint_archive']['checkpoint_bytes_in_archive']/1024**2,
             'committed_event_timing_missing_rate':0.0,
             'online_llm_unknown_usage_calls':0,'online_embedding_unknown_usage_calls':0,
             'measured_backend_latency_missing_rate':1.0,
             'currency_cost_missing_rate':1.0}
        rows.append(row)
        local_sources=[receipt_path,run/'result.json',run/'run_manifest.json',run/'trace.jsonl',run/'resources.jsonl',
                       run/'embedding-usage.jsonl',Path(receipt['measurement_receipt']['path']),samples_path,Path(pointer['receipt'])]
        if (run/'usage.jsonl').exists():local_sources.append(run/'usage.jsonl')
        for p in local_sources:sources[str(p)]=sha(p)
        missing={k:{'missing':sum(e['report']['memory'].get(k) is None for e in es),'N':len(es)}
                 for k in ('embedding_bytes','index_bytes','replay_bytes','model_bytes','peak_rss_bytes','peak_vram_bytes')}
        for k,v in missing.items():
            missing_rows.append({'method':method,'field':k,**v,'missing_rate':v['missing']/v['N']})
        detailed.append({'method':method,'run_directory':str(run),'binding':result['binding'],
                         'parameters':manifest['parameters'],'execution_origin':receipt['execution_origin'],
                         'row':row,'timing_seconds':timing,'event_costs_by_category':dict(categories),
                         'online_verifier_by_verdict':verifier_groups,
                         'online_verifier_receipt_seconds':stats([u['seconds'] for u in receipts.values()]),
                         'online_answer_embedding_receipt_seconds':stats([u['seconds'] for u in emb]),
                         'online_answer_embedding_service_seconds':sum(u['service_total_ns'] for u in emb)/1e9,
                         'resource_sample_count':len(samples),'resource_sample_statistics':sample_statistics,
                         'resource_sample_gap_seconds':sample_gaps,'resource_sample_missingness':missing,
                         'diagnostics':result['diagnostics']})
        print(method, 'gross=',gross,'aux=',aux,'embedding=',emb_tokens,'online_ms=',round(row['online_overhead_mean_ms'],3),flush=True)
    payload={'created_at_hkt':datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat(),
             'scope':'Five complete committed raw calibration trajectories; one config, seed 142; active7 completion receipts',
             'queue_id':queue['queue_id'],'scope_id':queue['scope_id'],'baseline':{
                 'requests':8542,'input_tokens':B_in,'output_tokens':B_out,'total_tokens':B,
                 'protocol':read(DATA/'protocol.json')['baseline']},
             'notes':[
                 'Baseline and replay backend tokens are counterfactual frozen Qwen-tokenizer workload estimates, not paid generation receipts. Every MISS replayed a canonical answer; actual backend calls/tokens are zero in this execution only.',
                 'replay_plus_aux_llm_total_tokens is backend replay estimate + actually measured online verifier tokens. It excludes shared preparation, query embedding, answer embedding, training compute, and independent offline audit; it is not complete end-to-end cost.',
                 'Gross saving ignores answer validity. gross_minus_aux_llm is descriptive LLM-token balance, not formal S_valid; validation-dependent credit remains null.',
                 'Physical answer embedding tokens use a distinct encoder. Keep separate from generation tokens; no unsupported exchange rate or dollar conversion is applied.',
                 'All five methods access frozen query vectors online. Zero physical query encoding does not mean query encoding is free in production. Shared precomputation cost is outside these traces.',
                 'online_seconds is runner policy overhead including lookup, optional paid verifier, post-MISS feedback encoding, and update. It excludes real backend answer generation, query encoding, pre-state audit hashing, checkpointing and setup/export. It is not end-to-end request latency.',
                 'lookup/update/online timing endpoints overlap and differ. Do not add their sums. wall_less_online_less_hash is only a residual, not an isolated measured operation.',
                 'Per-event peak RSS and periodic sampled runner RSS are distinct observations; the latter can miss short peaks. Shared-service RSS and whole-device VRAM include other loaded services and contention; zero GPU cost fields in event records are placeholders, not measured GPU-seconds.',
                 'Method-attributed GPU utilization/energy, precise cache embedding/index bytes, real no-cache latency, speedup, billing currency and formal valid savings are unavailable and left null. Sampled whole-device GPU utilization is descriptive and not a method-specific computational cost.',
                 'Krites grey_zone_width=0 produced no live verifier calls in this configuration; its zero does not characterize all Krites settings.',
                 'Cortex has 2115 online verdict events but 2112 actual verifier calls: 942 valid, 1170 invalid, and 3 unresolved preflight context-overflow skips with no request/start/receipt (positions 5562, 7600, 7926). These are online operational decisions, not independent correctness labels.',
                 'All reported usage reconciles with completed active-scope receipts. No partial trajectory, historical replay, failed work, engineering probe, or uncommitted retry is included.',
                 'Percentiles use numpy linear interpolation; these summarize one observed trajectory and do not estimate between-seed uncertainty.'
             ],'records':detailed,'source_sha256':sources,'analysis_script_sha256':sha(Path(__file__)),
             'network_or_model_calls_by_analysis':0}
    (OUT/'cost_latency.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    write_csv(OUT/'cost_latency.csv',rows)
    write_csv(OUT/'cost_latency_timing.csv',timing_rows)
    write_csv(OUT/'cost_latency_categories.csv',category_rows)
    write_csv(OUT/'cost_latency_missingness.csv',missing_rows)
    write_csv(OUT/'cost_latency_verifier.csv',verifier_rows)


if __name__=='__main__':
    main()
