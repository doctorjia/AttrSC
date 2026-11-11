#!/usr/bin/env python
"""CPU probe of the actual cached-score branch versus the training score.

Uses fixed diagnostic strata from measured seed 42. This is not a new experiment
and does not modify the checkpoint, thresholds, masks, or existing results.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from baseline.mvr_cache.common import bootstrap,write_json
bootstrap()
import torch
import pyarrow.parquet as pq
from baseline.mvr_cache.runtime import TrainedMaxSimSplitter
from vcache.vcache_core.splitter.embedding_model import EmbeddingModel
from vcache.vcache_policy.strategies.verified_splitter import VerifiedSplitterDecisionPolicy


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    torch.set_num_threads(4)
    run=ROOT/'results/attrsc_lmarena_track_b_decontaminated_v1/mvr_cache'
    records=[json.loads(x) for x in (run/'seed_42/trace.jsonl').read_text().splitlines()]
    rows={int(r['id']):r for r in pq.read_table(ROOT/'data/AnswerReuse-Arena/train.parquet',columns=['id','prompt','response_gpt-4.1-nano']).to_pylist()}
    selected={}
    for hit in (False,True):
        for correct in (False,True):
            group=[r for r in records if r['candidate_id'] is not None and r['hit']==hit and (r['candidate_answer_cosine']>=.8)==correct]
            ranked=sorted(group,key=lambda r:r['maxsim_score'])
            for i in [0,len(ranked)//4,len(ranked)//2,3*len(ranked)//4,len(ranked)-1]:
                selected[ranked[i]['event']]=ranked[i]
    embedding=EmbeddingModel(device='cpu')
    splitter=TrainedMaxSimSplitter(ROOT/'results/mvr_cache/training/formal-resume-1/splitter.ckpt',embedding,'cpu')
    encoded={};tensors={}
    for q in sorted({r[k] for r in selected.values() for k in ['query_id','candidate_id']}):
        encoded[q]=splitter.encode_text(rows[q]['prompt'])
        tensors[q]=splitter.split_text_return_maxsim_tensor_from_encoded(encoded[q])
    probe=[]
    for r in selected.values():
        q,c=r['query_id'],r['candidate_id'];qe=encoded[q];ce=encoded[c]
        meta=SimpleNamespace(embedding_id=c,prompt=rows[c]['prompt'],cached_maxsim_tensor=tensors[c])
        native=VerifiedSplitterDecisionPolicy(splitter=splitter,device='cpu',candidate_selection='multivector_top_k',candidate_k=10,use_cached_candidate_segments=True,mix_fullcos=True)
        native.cache=SimpleNamespace(get_metadata=lambda **kw:meta)
        native._mv_index=SimpleNamespace(query_candidate_parents=lambda **kw:[c])
        _,actual=native._select_nn_by_maxsim_with_query(rows[q]['prompt'],qe,qe['pooled_knn'].tolist())
        native.mix_fullcos=False
        _,flag_false=native._select_nn_by_maxsim_with_query(rows[q]['prompt'],qe,qe['pooled_knn'].tolist())
        maxsim=native._maxsim_from_tensors(tensors[q],tensors[c]);fullcos=native._cos01(qe['pooled_no_cls'],ce['pooled_no_cls'])
        mixed=.5*(maxsim+fullcos)
        assert actual==flag_false==maxsim
        assert abs(actual-r['maxsim_score'])<2e-5
        probe.append(dict(event=r['event'],query_id=q,candidate_id=c,hit=r['hit'],correct=r['candidate_answer_cosine']>=.8,
            recorded_score=r['maxsim_score'],native_cached_score=actual,native_cached_mix_flag_false_score=flag_false,
            fullcos=fullcos,training_mixed_score=mixed,difference_from_training=actual-mixed,
            query_vectors=len(tensors[q]),candidate_vectors=len(tensors[c]),
            identical_bge_token_ids=torch.equal(qe['input_ids'],ce['input_ids'])))
    false_hits=[r for r in records if r['hit'] and not r['returned_correct']]
    all_false_hits=[]
    for seed in (42,43,44):
        for line in (run/f'seed_{seed}/trace.jsonl').open():
            row=json.loads(line)
            if row['hit'] and not row['returned_correct']:
                all_false_hits.append(row)
    token_ids={}
    for q in {r[k] for r in all_false_hits for k in ['query_id','candidate_id']}:
        token_ids[q]=embedding.tokenizer(rows[q]['prompt'],truncation=True,max_length=512)['input_ids']
    collisions=[r for r in false_hits if token_ids[r['query_id']]==token_ids[r['candidate_id']]]
    examples=[]
    for r in sorted(false_hits,key=lambda r:r['maxsim_score'],reverse=True)[:8]:
        examples.append(dict(event=r['event'],score=r['maxsim_score'],answer_cosine=r['candidate_answer_cosine'],
            query_id=r['query_id'],candidate_id=r['candidate_id'],
            query=rows[r['query_id']]['prompt'],candidate=rows[r['candidate_id']]['prompt'],
            query_answer=rows[r['query_id']]['response_gpt-4.1-nano'],candidate_answer=rows[r['candidate_id']]['response_gpt-4.1-nano'],
            identical_bge_token_ids=token_ids[r['query_id']]==token_ids[r['candidate_id']]))
    write_json(args.out,dict(cpu_only=True,cases=len(probe),probe=probe,
        max_native_trace_score_error=max(abs(r['recorded_score']-r['native_cached_score']) for r in probe),
        mean_absolute_training_runtime_gap=float(np.mean([abs(r['difference_from_training']) for r in probe])),
        max_absolute_training_runtime_gap=max(abs(r['difference_from_training']) for r in probe),
        mix_flag_ignored_in_all_cached_cases=True,
        seed42_false_hits=len(false_hits),seed42_false_hits_identical_bge_inputs=len(collisions),examples=examples,
        all_seed_false_hits=len(all_false_hits),
        all_seed_false_hits_identical_bge_inputs=sum(token_ids[r['query_id']]==token_ids[r['candidate_id']] for r in all_false_hits),
        limitation='Twenty outcome/score-stratified cases demonstrate the branch discrepancy; they do not estimate a corrected full-run performance.'))
    print(json.dumps({k:v for k,v in json.loads(args.out.read_text()).items() if k not in ['probe','examples']}),flush=True)


if __name__=='__main__':main()
