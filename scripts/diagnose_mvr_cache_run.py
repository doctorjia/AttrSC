#!/usr/bin/env python
"""Read-only, CPU-only reconstruction of frozen MVR evaluation traces.

Writes separate diagnostic artifacts, never edits the measured run or checkpoint.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baseline.mvr_cache.common import write_json, sha256


def metrics(c):
    tp, fp, tn, fn = (c[k] for k in ('tp','fp','tn','fn'))
    return dict(c) | dict(hit_rate=(tp+fp)/(tp+fp+tn+fn), precision=tp/(tp+fp),
                          recall=tp/(tp+fn), fpr=fp/(fp+tn))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=ROOT/'results/attrsc_lmarena_track_b_decontaminated_v1/mvr_cache')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.out.exists(): raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    shared=args.run.parent/'shared'
    ids=np.load(shared/'query_ids.npy'); vectors=np.load(shared/'answer_vectors.npy',mmap_mode='r')
    pos={int(q):i for i,q in enumerate(ids)}
    reports=[]; all_rows=[]
    for seed in (42,43,44):
        records=[json.loads(x) for x in (args.run/f'seed_{seed}/trace.jsonl').read_text().splitlines()]
        obs={}; feedback=0; confusion=Counter(dict.fromkeys(('tp','fp','tn','fn'),0)); cold=Counter(); buckets=defaultdict(Counter)
        mismatch=[]; enriched=[]
        for r in records:
            q=r['query_id']; c=r['candidate_id']; score=r['maxsim_score']; hit=r['hit']
            positive=False
            if c is not None:
                assert c in obs
                cosine=float(np.dot(vectors[pos[q]],vectors[pos[c]]))
                assert abs(cosine-r['candidate_answer_cosine'])<1e-5
                positive=cosine>=.8
                history=obs[c]
                prior_n=len(history)
                prior_pos=sum(y for _,y in history)
                assert r['feedback_calls']==int(not hit)
                assert r['inserted']==(not hit and not positive)
                if hit: assert r['returned_id']==c and r['returned_correct']==positive
                reason='cold_lt_4_real_feedback' if prior_n<6 else 'eligible_ge_4_real_feedback'
                cold[reason]+=1
                cold[reason+'_hits']+=hit
                cold[reason+'_candidate_positive']+=positive
                if prior_n<6: assert not hit
                enriched.append(dict(seed=seed,event=r['event'],query_id=q,candidate_id=c,
                    hit=hit,positive=positive,score=score,prior_observations=prior_n,
                    prior_real_positives=prior_pos-1,available=r['reusable_answer_available']))
                if not hit:history.append((round(score,3),int(positive)));feedback+=1
                key=f'{int(min(score,.999999)*20)/20:.2f}-{(int(min(score,.999999)*20)+1)/20:.2f}'
                for bucket in [buckets[key],buckets[f'event_block_{(r["event"]-1)//5000}']]:
                    bucket['events']+=1;bucket['candidate_positive']+=positive;bucket['hits']+=hit;bucket['correct_hits']+=hit and positive
                if not hit and positive and not r['reusable_answer_available']:mismatch.append(r['event'])
            else:
                assert r['event']==1 and not hit and r['inserted'] and r['feedback_calls']==0
            confusion[('tp' if positive else 'fp') if hit else ('fn' if positive else 'tn')]+=1
            if r['inserted']:obs[q]=[(0.,0),(1.,1)]
            assert len(obs)==r['cache_size']
        old=json.loads((args.run/f'seed_{seed}/summary.json').read_text())
        assert dict(confusion)==old['actual_candidate_confusion']
        report=dict(seed=seed,events=len(records),native_candidate_metrics=metrics(confusion),
            published_common_graph_metrics={k:old[k] for k in ['tp','fp','tn','fn','hit_rate','precision','recall_tpr','fpr']},
            candidate_positive_rate=(confusion['tp']+confusion['fn'])/(len(records)-1),
            cold_start=dict(cold),final_cache_size=len(obs),feedback=feedback,
            feedback_positive=sum(y for h in obs.values() for _,y in h[2:]),
            per_entry_real_feedback_histogram=dict(Counter(len(h)-2 for h in obs.values())),
            score_and_time_buckets=dict(buckets),
            positive_actual_candidate_miss_without_graph_neighbor=len(mismatch),
            insert_and_feedback_reconstruction_passed=True)
        reports.append(report);all_rows.extend(enriched)
        print(json.dumps({k:v for k,v in report.items() if k not in ['score_and_time_buckets','per_entry_real_feedback_histogram']},ensure_ascii=False),flush=True)
    import pyarrow as pa
    import pyarrow.parquet as pq
    pq.write_table(pa.Table.from_pylist(all_rows),args.out/'reconstructed_events.parquet')
    from sklearn.metrics import roc_auc_score,average_precision_score
    labels=np.array([r['positive'] for r in all_rows]);scores=np.array([r['score'] for r in all_rows]);hits=np.array([r['hit'] for r in all_rows]);eligible=np.array([r['prior_observations']>=6 for r in all_rows])
    result=dict(run=str(args.run),trace_sha256={str(s):sha256(args.run/f'seed_{s}/trace.jsonl') for s in (42,43,44)},
        seeds=reports,all_candidate_score_auroc=roc_auc_score(labels,scores),all_candidate_score_ap=average_precision_score(labels,scores),
        eligible_events=int(eligible.sum()),eligible_positive_rate=float(labels[eligible].mean()),
        eligible_hit_rate=float(hits[eligible].mean()),
        score_quantiles={name:np.quantile(scores[mask],[0,.1,.5,.9,1]).tolist() for name,mask in [('all',np.ones(len(scores),bool)),('positive',labels),('negative',~labels),('hits',hits),('false_hits',hits&~labels)]},
        native_candidate_mean={k:float(np.mean([r['native_candidate_metrics'][k] for r in reports])) for k in ['hit_rate','precision','recall','fpr']},
        limitations=['Candidate and cache trajectory are fixed; score/candidate changes require a fresh run.','Graph availability is restricted to supplied positive edges, not exhaustive answer-cosine equivalence.','No GPU computation or model training used.'])
    write_json(args.out/'trace_diagnosis.json',result)
    print('GLOBAL',json.dumps({k:v for k,v in result.items() if k not in ['seeds','trace_sha256','run']},ensure_ascii=False))


if __name__=='__main__':main()
