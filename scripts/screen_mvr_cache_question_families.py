#!/usr/bin/env python
"""Exhaustive target-to-exposed-family screening with two independent frozen encoders."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baseline.mvr_cache.common import sha256, write_json
from scripts.audit_mvr_cache_data_overlap import normalized
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoModel, AutoTokenizer


def nearest(target, source, source_rows):
    """Every target is compared to EVERY member of every exposed source group."""
    source = torch.as_tensor(source, device="cuda:0")
    maxima, positions = [], []
    with torch.inference_mode():
        for start in range(0, len(target), 256):
            scores = torch.as_tensor(target[start:start+256], device="cuda:0") @ source.T
            values, indices = scores.max(dim=1)
            maxima.extend(values.cpu().tolist())
            positions.extend(indices.cpu().tolist())
    return np.asarray(maxima,dtype=np.float32),np.asarray(positions,dtype=np.int64)


def encode_mpnet(texts, out):
    cache = Path.home()/".cache/huggingface/hub/models--sentence-transformers--all-mpnet-base-v2"
    snapshot = cache/"snapshots"/(cache/"refs/main").read_text().strip()
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModel.from_pretrained(snapshot, local_files_only=True).eval().requires_grad_(False).to("cuda:0")
    chunks,owners,weights = [],[],[]
    special = tokenizer.num_special_tokens_to_add(pair=False)
    width=384-special
    for i,text in enumerate(texts):
        ids = tokenizer.encode(normalized(text),add_special_tokens=False,truncation=False)
        for start in range(0,max(1,len(ids)),width-64):
            piece=ids[start:start+width]
            chunks.append(tokenizer.build_inputs_with_special_tokens(piece))
            owners.append(i);weights.append(max(1,len(piece)))
            if start+width>=len(ids):break
    order=sorted(range(len(chunks)),key=lambda i:len(chunks[i]))
    vectors=np.zeros((len(texts),768),dtype=np.float32)
    total=np.zeros(len(texts),dtype=np.float32)
    with torch.inference_mode():
        for start in range(0,len(order),64):
            selected=order[start:start+64]
            batch=tokenizer.pad({"input_ids":[chunks[i] for i in selected]},padding=True,return_tensors="pt").to("cuda:0")
            hidden=model(**batch).last_hidden_state
            mask=batch['attention_mask'].unsqueeze(-1)
            pooled=((hidden*mask).sum(1)/mask.sum(1).clamp_min(1)).cpu().numpy()
            for j,index in enumerate(selected):
                vectors[owners[index]]+=pooled[j]*weights[index]
                total[owners[index]]+=weights[index]
            if start%2048==0:print(f"MPNET chunks={start}/{len(order)}",flush=True)
    vectors/=total[:,None]
    vectors/=np.linalg.norm(vectors,axis=1,keepdims=True).clip(1e-12)
    np.save(out/'mpnet_vectors.npy',vectors,allow_pickle=False)
    del model
    return vectors,{"model":"sentence-transformers/all-mpnet-base-v2","snapshot":snapshot.name,
        "weights_sha256":sha256(snapshot/'model.safetensors'),"precision":"FP32",
        "pooling":"masked token mean; full-text overlapping 384-token windows; token-weighted mean of window vectors; L2 normalization",
        "texts":len(texts),"chunks":len(chunks),"full_text_covered":True}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();out=args.out.resolve()
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    source=pq.read_table(ROOT/'data/vCache_SemBenchmarkLmArena/train.parquet',columns=['id','prompt','ID_Set']).to_pylist()
    target=pq.read_table(ROOT/'data/AnswerReuse-Arena/train.parquet',columns=['id','prompt','semantic_neighbor_count']).to_pylist()
    groups={};actual={}
    for split in ('train','val'):
        for row in pq.read_table(ROOT/f'data/mvr_cache_training/{split}.parquet').to_pylist():
            groups[row['ID_Set']]=split;actual[row['id']]=split
    selected=np.asarray([i for i,r in enumerate(source) if r['ID_Set'] in groups],dtype=np.int64)
    family=[source[i] for i in selected]
    ledger_path=ROOT/'results/mvr_cache/training/budget.json'
    ledger=json.loads(ledger_path.read_text());cap=900;charge_path=str(out)
    assert ledger['authorized_seconds']-sum(x['charged_seconds'] for x in ledger['charged_attempts'])>cap
    ledger['charged_attempts'].append({'path':charge_path,'charged_seconds':cap,'reason':'Provisional capped full family decontamination screening'})
    write_json(ledger_path,ledger);started=time.monotonic()
    timer=threading.Timer(cap-15,lambda:os._exit(124));timer.daemon=True;timer.start()
    try:
        torch.set_num_threads(4)
        old=ROOT/'results/mvr_cache/fairness-audit-20261019/semantic'
        vectors=np.load(old/'vectors.npy',mmap_mode='r',allow_pickle=False)
        assert vectors.shape[0]==len(source)+len(target)
        mini_score,mini_pos=nearest(vectors[:len(target)],vectors[len(target)+selected],family)
        write_json(out/'minilm-exhaustive.json',{'target_count':len(target),'exposed_source_group_count':len(groups),'source_family_member_count':len(family),
            'candidate_threshold':0.70,'candidate_targets_all':int((mini_score>=.70).sum()),'candidate_targets_track_b':int(sum(s>=.7 and t['semantic_neighbor_count']>0 for s,t in zip(mini_score,target)))})
        print('MINILM_EXHAUSTIVE',json.loads((out/'minilm-exhaustive.json').read_text()),flush=True)
        full,identity=encode_mpnet([r['prompt'] for r in target+family],out)
        mp_score,mp_pos=nearest(full[:len(target)],full[len(target):],family)
        records=[]
        for i,t in enumerate(target):
            for model,score,pos in (('minilm',mini_score[i],mini_pos[i]),('mpnet',mp_score[i],mp_pos[i])):
                r=family[int(pos)]
                records.append({'target_id':t['id'],'target_in_track_b':t['semantic_neighbor_count']>0,
                    'model':model,'score':float(score),'source_id':r['id'],'source_group':r['ID_Set'],
                    'family_split':groups[r['ID_Set']],'directly_used':r['id'] in actual,
                    'source_text':r['prompt'],'target_text':t['prompt']})
        pq.write_table(pa.Table.from_pylist(records),out/'all_target_nearest.parquet')
        risk=[r for r in records if r['score']>=.70]
        risk.sort(key=lambda x:x['score'],reverse=True)
        pq.write_table(pa.Table.from_pylist(risk),out/'review_candidates.parquet')
        write_json(out/'manifest.json',{'created_unix':time.time(),'minilm_identity':json.loads((old/'semantic_summary.json').read_text())['identity'],
            'mpnet_identity':identity,'source_family_member_count':len(family),'source_group_count':len(groups),'actual_exposure_prompts':len(actual),
            'screening':'Every target compared to every original source member in train/val groups; no top-k target coverage gap',
            'review_or_quarantine_threshold':.70,'candidate_targets_all':len({r['target_id'] for r in risk}),
            'candidate_targets_track_b':len({r['target_id'] for r in risk if r['target_in_track_b']}),
            'target_answers_or_equivalence_labels_used':False,'mpnet_full_text':True,'minilm_prefix_tokens':256,
            'files':{p.name:sha256(p) for p in sorted(out.iterdir()) if p.is_file()},'gpu_seconds':time.monotonic()-started})
        print('COMPLETE',json.loads((out/'manifest.json').read_text())['candidate_targets_track_b'],flush=True)
    finally:
        timer.cancel();ledger=json.loads(ledger_path.read_text())
        next(x for x in ledger['charged_attempts'] if x['path']==charge_path).update(charged_seconds=time.monotonic()-started,reason='Frozen MiniLM exhaustive and full-text MPNet question-family screening')
        write_json(ledger_path,ledger)


if __name__=='__main__':main()
