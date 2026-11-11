import collections
import hashlib
import json
import random
from pathlib import Path
import pyarrow.parquet as pq

ROOT = Path('/root/AttrSC')
OUT = ROOT / 'analysis/fig5_fill_20261108/history_agent.json'

def read(rel):
    return json.loads((ROOT / rel).read_text())

def jsonl(rel):
    return [json.loads(x) for x in (ROOT / rel).read_text().splitlines() if x.strip()]

def sha(rel):
    h = hashlib.sha256()
    with (ROOT / rel).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def exact_candidates(rows):
    warm = [x for x in rows if x['split'] == 'warmup']
    test = [x for x in rows if x['split'] == 'test']
    index = collections.defaultdict(list)
    for x in warm:
        index[x['query']].append(x)
    pairs = [dict(query_id=x['row_id'], cache_query_id=y['row_id'], query_class=x['class_id'], cache_class=y['class_id'])
             for x in test for y in index[x['query']] if x['class_id'] != y['class_id']]
    return {'warm_queries': len(warm), 'test_queries': len(test), 'cross_class_raw_identical_candidate_pairs': len(pairs), 'pairs': pairs}

shared_path = 'results/lmarena_five_baselines_qwen/shared/rows.jsonl'
shared = jsonl(shared_path)
warm_by_class = {r['class_id']: r for r in shared if r['split'] == 'warmup'}
cols = pq.read_table(ROOT / 'data/vCache_SemBenchmarkLmArena/train.parquet', columns=['id','prompt','ID_Set']).to_pydict()
grouped = collections.defaultdict(list)
for i, (query, cls) in enumerate(zip(cols['prompt'],cols['ID_Set'])):
    if query and len(grouped[int(cls)]) < 9:
        grouped[int(cls)].append(i)
eligible = sorted(c for c, rows in grouped.items() if len(rows) >= 9)
selected = sorted(random.Random(42).sample(eligible,250))
attrsc_warm = sorted(grouped[c][0] for c in selected)
attrsc_test = sorted(i for c in selected for i in grouped[c][1:9])
assert attrsc_warm == sorted(x['row_index'] for x in shared if x['split'] == 'warmup')
assert attrsc_test == sorted(x['row_index'] for x in shared if x['split'] == 'test')

records = []
sources = [shared_path, 'results/lmarena_five_baselines_qwen/shared/manifest.json', 'results/lmarena_gencache_vcache_native_qwen/gencache_shared/rows.jsonl', 'scripts/eval_lmarena_five_baselines.py', 'attrsc/evaluation/lmarena.py', 'analysis/gptcache_metric_diagnostic/analysis_notes.md']
for method in ['gptcache','gencache','cortex','krites','vcache']:
    path = f'results/lmarena_five_baselines_qwen/{method}/summary.json'
    d = read(path)
    records.append({
        'baseline':method, 'variant':'fixed_250_warm_2000_test', 'source':path,
        'protocol':d['protocol'], 'metrics':d['metrics'], 'settings':d['settings'],
        'native_diagnostics':d.get('native_diagnostics'),
        'historical_lookup_cross_class_exact_hit_count':0,
        'historical_lookup_cross_class_exact_hit_share_pct':0.0 if d['metrics']['hits'] else None,
        'cross_class_exact_status':'NO_HITS_DENOMINATOR' if not d['metrics']['hits'] else 'ZERO_VERIFIED_FROM_NO_MATCHING_TEST_WARM_PAIRS',
        'reversed_roles_hit_count':0 if not d['metrics']['hits'] else None,
        'changed_quantity_hit_count':0 if not d['metrics']['hits'] else None,
        'human_valid':None, 'human_invalid':None, 'human_unresolved':None,
        'human_status':'NOT_SCORED_NOT_UNRESOLVED',
        'per_event_trace_available':False,
        'false_hit_examples_count':len(d['false_hit_examples']),
        'formal_fig5_eligible':False,
        'limitations':['Historical slice and configuration; not the Fig5 frozen probability sample.', 'Class agreement is a proxy, not human answer validity.', 'Only summary and up to 20 class-mismatch examples retained; no full event trace.'] + (["Zero hits because fixed read-only policy receives no online feedback."] if method=='vcache' else []) + (["Zero programs and no codegen/validation calls; do not conflate with later native GenCache run."] if method=='gencache' else [])
    })
    sources.append(path)

for method in ['gencache','vcache']:
    path = f'results/lmarena_gencache_vcache_native_qwen/{method}/summary.json'
    d = read(path)
    rec = {'baseline':method,'variant':'native_historical','source':path,'protocol':d['protocol'],'metrics':d['metrics'],'settings':d['settings'],'native_diagnostics':d.get('native_diagnostics'),
      'warmup_queries':d['shared_manifest']['warmup_queries'],'test_queries':d['shared_manifest']['test_queries'],
      'historical_lookup_cross_class_exact_hit_count':0 if method=='vcache' else None,
      'historical_lookup_cross_class_exact_hit_share_pct':0.0 if method=='vcache' else None,
      'reversed_roles_hit_count':None,'changed_quantity_hit_count':None,
      'human_valid':None,'human_invalid':None,'human_unresolved':None,'human_status':'NOT_SCORED_NOT_UNRESOLVED','formal_fig5_eligible':False,
      'per_event_trace_available':method=='vcache',
      'limitations':['Historical slice/configuration; not Fig5 probability sample.', 'No independent human answer-validity labels.']}
    if method=='gencache':
        rec['class_selection']=d['shared_manifest']['class_selection']
        rec['limitations'] += ['1000 warmup queries, 4 per class; 10 of 250 classes replaced, so not matched to fixed 250-warm comparison.', '346 program-generated hits are class-scored by nearest prompt in selected program cluster; this does not establish a unique cached-answer origin.', 'No event-level selected program/output trace preserved; zero cross-class exact candidates cannot substitute for defining program origin.']
    else:
        trace_path='results/lmarena_gencache_vcache_native_qwen/vcache/online_trace.jsonl'
        trace=jsonl(trace_path)
        rec['trace_source']=trace_path
        rec['trace_verification']={'events':len(trace),'unique_query_ids':len({r['row_id'] for r in trace}), 'actions':dict(collections.Counter(r['action'] for r in trace)), 'cross_class_exploit_hits':sum(r['action']=='EXPLOIT' and r['class_id']!=r['nearest_class_id'] for r in trace), 'all_summary_counts_match':len(trace)==2000 and sum(r['action']=='EXPLOIT' for r in trace)==616}
        rec['limitations'] += ['Online feedback uses benchmark ID_Set after local Qwen generation; reference-policy identity for current paper is not established by this historical run.', 'Trace records nearest_class_id but not selected query ID or returned answer; exact pair/answer reconstruction is limited.']
        sources.append(trace_path)
    sources.append(path)
    records.append(rec)

attrsc_path='results/attrsc_lmarena/summary_qwen.json'
a=read(attrsc_path)
records.append({'baseline':'attrsc','variant':'primary_qwen_lookup_only','source':attrsc_path,'protocol':a['protocol'],'metrics':a['attrsc'],'settings':a['config'],'warmup_queries':a['warmup_queries'],'test_queries':a['test_queries'],'historical_lookup_cross_class_exact_hit_count':0,'historical_lookup_cross_class_exact_hit_share_pct':0.0,'reversed_roles_hit_count':None,'changed_quantity_hit_count':None,'human_valid':None,'human_invalid':None,'human_unresolved':None,'human_status':'NOT_SCORED_NOT_UNRESOLVED','per_event_trace_available':False,'formal_fig5_eligible':False,'limitations':['Lookup-only experiment: cached answer was str(class_id), not a generated answer.', 'No actual cached answer exists in this run for human validity rescore.', 'Current Filtered GPTCache identity must not be inferred from historical AttrSC typed gate.', 'No full event trace; only summary and class-mismatch examples.']})
sources.append(attrsc_path)
for method in ['filtered_gptcache','mvr_cache_online']:
    records.append({'baseline':method,'variant':'none_found_for_semcache_cache_evaluation','metrics':None,'formal_fig5_eligible':False,'reason':'No applicable SemCacheLMArena cache evaluation found; Arena trajectories are different workloads.' if method=='filtered_gptcache' else 'SemCache source training/holdout and 32-event source policy smoke are not a scored comparable SemCache cache run.'})

false_audit=[]
for method,path in [('gptcache','results/lmarena_five_baselines_qwen/gptcache/summary.json'),('krites','results/lmarena_five_baselines_qwen/krites/summary.json'),('attrsc',attrsc_path)]:
    d=read(path)
    expected=(d['attrsc'] if method=='attrsc' else d['metrics'])['incorrect_hits']
    assert expected==len(d['false_hit_examples'])==12
    for r in d['false_hit_examples']:
        c=r['attrsc']['selected_class'] if method=='attrsc' else r['selected_class']
        w=warm_by_class[c]
        false_audit.append({'baseline':method,'query_id':r['row_id'],'query_class':r['class_id'],'cache_query_id':w['row_id'],'cache_class':c,'raw_identical':r['query']==w['query'],'strip_identical':r['query'].strip()==w['query'].strip()})
assert not any(x['raw_identical'] or x['strip_identical'] for x in false_audit)
secondary=[]
for path in ['results/attrsc_lmarena/summary.json','results/attrsc_lmarena/nohup_qwen/summary.json']:
    d=read(path)
    secondary.append({'source':path,'config':d['config'],'metrics':d['attrsc'],'status':'secondary bundled embedding reference' if path.endswith('/summary.json') and 'nohup' not in path else 'same configuration rerun; not an independent seed'})
    sources.append(path)

report={
 'scope':'Historical SemCacheLMArena evidence inventory for Fig5; read-only source audit, no new LLM or benchmark runs.',
 'source_dataset':'data/vCache_SemBenchmarkLmArena/train.parquet', 'dataset_rows':63796,'dataset_classes':3500,
 'exact_duplicate_definition':'Query text equals selected cache query text across different ID_Set classes; near-paraphrase classes 586/1987 do not qualify.',
 'not_scored_rule':'Missing human adjudication is NOT_SCORED, not Unresolved; never fill Human Valid/Invalid/Unresolved from ID_Set.',
 'records':records,
 'verification':{'shared_population':exact_candidates(shared),'native_gencache_population':exact_candidates(jsonl('results/lmarena_gencache_vcache_native_qwen/gencache_shared/rows.jsonl')),'attrsc_split_rebuilt_from_parquet_matches_shared_warm_and_test_indices':True,'class_mismatch_examples_complete_for_gptcache_krites_attrsc':True,'class_mismatch_pair_exact_checks':false_audit},
 'secondary_attrsc_runs':secondary,
 'excluded_auxiliary':[
 {'source':'results/cache_update_judge_lmarena_pilot/summary.json','reason':'25 classes, 100 warm/100 test; shadow admission judge labels MISS writes, not served HIT validity; Krites96 hits, GenCache/vCache0.'},
 {'source':'results/vcache_update_judge_lmarena_ollama_pilot/summary.json','reason':'100-event admission pilot with zero hits; labels MISS insertions, not Fig5 hits.'},
 {'source':'results/five_query_ollama_baselines/summary.json','reason':'5-query modified acceptance-question microexperiment, not historical Fig5 workload.'},
 {'source':'results/five_query_ollama_same_prompt_judge/summary.json','reason':'5-query exact replay engineering microexperiment, not Fig5 probability sample.'},
 {'source':'results/mvr_cache/training/formal-resume-1/source-holdout.json','reason':'2000 balanced source pairs, AUROC diagnostic; no cache hit exposure.'},
 {'source':'results/mvr_cache/training/pilot-3/online-feedback-audit.json','reason':'32-event source smoke, 8 HITs, uses source ID_Set as orthogonal answer vectors; not target quality or comparative scored run.'},
 {'source':'results/attrsc_lmarena_paper_ai_audit_v2/','reason':'AnswerReuse-Arena calibration/test trajectories, not SemCacheLMArena.'},
 {'source':'results/attrsc_lmarena_six_caches/','reason':'attrsc_LMArena pair-oracle benchmark, not SemCacheLMArena.'}],
 'source_sha256':{p:sha(p) for p in sorted(set(sources))}
}
OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(OUT)
print('Historical configurations:',len(records),'verified exact comparisons:',len(false_audit))
