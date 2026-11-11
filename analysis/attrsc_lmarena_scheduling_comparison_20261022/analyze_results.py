"""Check equality of paid work as well as request outcomes before ranking modes."""
import collections
import hashlib
import json
from pathlib import Path
import statistics

p=Path(__file__).parent
measurements=json.loads((p/'measurements.json').read_text())
plan=json.loads((p/'plan.json').read_text())
work=[]
states=[]
def member(tagged,key):
    return next(v for k,v in tagged['items'] if k==key)

def strip_entry_clock_fields(node, excluded=()):
    if isinstance(node,list):
        return [strip_entry_clock_fields(v) for v in node]
    if not isinstance(node,dict):
        return node
    if node.get('@')=='dataclass' and node.get('class')=='attrsc.cache.entry.CacheEntry':
        return {**node,'fields':strip_entry_clock_fields(node['fields'],('created_at','last_hit_at'))}
    if node.get('@') in ('dict','ordered','counter','defaultdict'):
        result={k:strip_entry_clock_fields(v) for k,v in node.items() if k!='items'}
        keys={k for k,v in node['items'] if isinstance(k,str)}
        ignored=set(excluded)
        if {'embedding_id','observations','gamma','t_hat','last_accessed','created_at'}<=keys:
            ignored.update(('created_at','last_accessed'))
        result['items']=[[k,strip_entry_clock_fields(v)] for k,v in node['items']
                         if not (isinstance(k,str) and k in ignored)]
        return result
    return {k:strip_entry_clock_fields(v) for k,v in node.items()}

for r in measurements:
    by_method={}
    state_by_method={}
    for method,values in r['methods'].items():
        d=Path(r['directory'])/'runs'/next(j for j in json.loads((p/'frozen/campaign.json').read_text())['jobs']
            if j['method']==method and j['reference'] and j['seed']==42)['id']
        physical=collections.defaultdict(collections.Counter)
        for line in (d/'embedding-usage.jsonl').open():
            row=json.loads(line)
            physical[row['role']].update(calls=1,input_tokens=row.get('input_tokens') or 0,failures=int(not row['success']))
        by_method[method]={'cost_work':{category:{key:int(cost.get(key,0)) for key in
            ('calls','input_tokens','output_tokens','optimizer_steps')} for category,cost in values['costs'].items()},
            'physical_embedding_work':{k:dict(v) for k,v in physical.items()}}
        generation=d/'checkpoints'/json.loads((d/'checkpoints/current.json').read_text())['generation']
        manifest=json.loads((generation/'manifest.json').read_text())
        policy=member(json.loads((generation/'state.json').read_text()),'policy')
        normalized=strip_entry_clock_fields(policy)
        state_by_method[method]={'numeric_arrays_sha256':manifest['files']['arrays.bin']['sha256'],
            'policy_metadata_sha256_excluding_entry_wall_clock_fields':hashlib.sha256(
                json.dumps(normalized,sort_keys=True,separators=(',',':')).encode()).hexdigest()}
    work.append(by_method)
    states.append(state_by_method)
reference=work[0]
differences=[]
for i,by_method in enumerate(work):
    for method,values in by_method.items():
        if values!=reference[method]:
            differences.append({'round':i+1,'method':method,'baseline':reference[method],'observed':values})
out={'same_paid_work_in_all_rounds':not differences,'differences':differences,'work_by_round':work}
out['same_final_policy_state_excluding_entry_wall_clock_fields']=all(s==states[0] for s in states)
out['final_policy_state_digests']=states
out['ignored_policy_clock_fields']={'created_at':'New entry creation wall time.',
    'last_hit_at':'AttrSC access wall time; fixed cosine lookup and unlimited capacity do not use recency.',
    'last_accessed':'vCache wall time; NoEvictionPolicy ignores it and the Bayesian gate uses observations/model parameters.'}
integrity=json.loads((p/'integrity.json').read_text())
out['same_semantic_trace_in_all_rounds']=all(m['same_semantic_trace'] for r in integrity['probe_trace_comparisons'] for m in r['methods'].values())
mode_values=collections.defaultdict(list)
profiling_costs=collections.defaultdict(collections.Counter)
for r in measurements:
    mode_values[r['mode']].append(r['workload_makespan_seconds'])
    for method in r['methods'].values():
        for category,cost in method['costs'].items():
            profiling_costs[category].update(cost)
out['profiling_costs_separate_from_formal_trials']={k:dict(v) for k,v in profiling_costs.items()}
out['profiling_cost_note']='Only the new 32-request windows are aggregated. Per-call wall seconds overlap across workers and are not GPU device-hours. Physical evaluator embeddings are listed separately in work_by_round.'
out['makespan_seconds']={m:{'values':vs,'mean':statistics.mean(vs),'range':[min(vs),max(vs)]} for m,vs in mode_values.items()}
out['measured_fastest']=min(mode_values,key=lambda m:statistics.mean(mode_values[m]))
out['fair_comparison_passed']=out['same_paid_work_in_all_rounds'] and out['same_semantic_trace_in_all_rounds']
out['fair_comparison_passed'] &= out['same_final_policy_state_excluding_entry_wall_clock_fields']
out['recommended_mode_for_measured_window']=out['measured_fastest'] if out['fair_comparison_passed'] else None
expected=json.loads((p/'before-campaign.json').read_text())['service_models']
model_checks=[]
for f in sorted((p/'rounds').glob('*/services-*.json')):
    state=json.loads(f.read_text())
    for role,port in [('generation','6388'),('embedding','6389')]:
        model_checks.append({'file':str(f),'role':role,
            'matches_formal_digest':any(m['digest']==expected[role]['digest'] for m in state[port]['models'])})
out['all_service_model_digests_match_formal']=all(c['matches_formal_digest'] for c in model_checks)
out['model_digest_checks']=len(model_checks)
out['fair_comparison_passed'] &= out['all_service_model_digests_match_formal']
if not out['fair_comparison_passed']:
    out['recommended_mode_for_measured_window']=None
(p/'paid-work-validation.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k not in ('work_by_round','differences')},indent=2))
if differences:
    print('Work differences:',len(differences))
