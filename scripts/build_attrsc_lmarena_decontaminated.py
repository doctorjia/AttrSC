#!/usr/bin/env python
"""Freeze prompt-only family exclusions, then materialize a common Track-B subset."""
from __future__ import annotations
import argparse
from collections import defaultdict,Counter
import copy
import hashlib
import json
from pathlib import Path
import re
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from baseline.mvr_cache.common import sha256,write_json
from baseline.mvr_cache.question_families import question_families,FAMILY_DESCRIPTIONS
from scripts.audit_mvr_cache_data_overlap import normalized,punctuation_free
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def lexical_candidates(target,source):
    """Full-text rare 8-word shingles catch shared passages beyond encoder windows."""
    inverted=defaultdict(set)
    def shingles(text):
        words=re.findall(r'\w+',normalized(text))
        for i in range(max(0,len(words)-7)):
            gram=' '.join(words[i:i+8])
            if len(gram)>=45:yield gram
    for row in source:
        for gram in set(shingles(row['prompt'])):
            inverted[gram].add(row['ID_Set'])
    inverted={g:s for g,s in inverted.items() if len(s)<=3}
    result={}
    for row in target:
        counts=Counter()
        for gram in set(shingles(row['prompt'])):
            counts.update(inverted.get(gram,()))
        matches={str(g):n for g,n in counts.items() if n>=2}
        if matches:result[row['id']]=matches
    return result


def filtered_csr(ids,pairs):
    selected=set(map(int,ids));neighbors=defaultdict(set);positives=0
    for p in pairs:
        if p['is_equivalent']:
            a,b=int(p['query_id_1']),int(p['query_id_2'])
            assert a in selected and b in selected
            neighbors[a].add(b);neighbors[b].add(a);positives+=1
    offsets=[0];indices=[]
    for qid in ids:
        indices.extend(sorted(neighbors[int(qid)]));offsets.append(len(indices))
    return np.asarray(offsets,dtype=np.int64),np.asarray(indices,dtype=np.int64),positives


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--screening',type=Path,default=ROOT/'results/mvr_cache/decontamination-v1-screening')
    p.add_argument('--out',type=Path,default=ROOT/'data/AnswerReuse-Arena_decontaminated_v1')
    p.add_argument('--shared-out',type=Path,default=ROOT/'results/attrsc_lmarena_track_b_decontaminated_v1/shared')
    args=p.parse_args();out=args.out.resolve();shared=args.shared_out.resolve()
    if out.exists() or shared.exists():raise FileExistsError('Fresh dataset and shared directories required')
    source_manifest_path=ROOT/'data/mvr_cache_training/manifest.json'
    source_manifest=json.loads(source_manifest_path.read_text())
    checkpoint_gate=json.loads((ROOT/'results/mvr_cache/training/formal-resume-1/gate.json').read_text())
    assert sha256(source_manifest_path)==checkpoint_gate['data_manifest_sha256']
    for name,digest in source_manifest['files'].items():
        assert sha256(source_manifest_path.parent/name)==digest,name
    assert sha256(ROOT/'data/vCache_SemBenchmarkLmArena/train.parquet')==source_manifest['source_sha256']
    screen=json.loads((args.screening/'manifest.json').read_text())
    for name,digest in screen['files'].items():
        assert sha256(args.screening/name)==digest,name
    original=ROOT/'data/AnswerReuse-Arena'
    target=pq.read_table(original/'train.parquet',columns=['id','prompt','semantic_neighbor_count']).to_pylist()
    source=pq.read_table(ROOT/'data/vCache_SemBenchmarkLmArena/train.parquet',columns=['id','prompt','ID_Set']).to_pylist()
    actual=[];exposed_groups={}
    for split in ('train','val'):
        for row in pq.read_table(ROOT/f'data/mvr_cache_training/{split}.parquet').to_pylist():
            actual.append(dict(row,split=split));exposed_groups[row['ID_Set']]=split
    family_members=[r for r in source if r['ID_Set'] in exposed_groups]
    active=defaultdict(list)
    for r in actual:
        for family in question_families(r['prompt']):
            active[family].append({'source_id':r['id'],'source_group':r['ID_Set'],'split':r['split'],'prompt':r['prompt']})
    exact={punctuation_free(r['prompt']) for r in actual}
    records=pq.read_table(args.screening/'all_target_nearest.parquet').to_pylist()
    by_target=defaultdict(list)
    for r in records:
        if r['score']>=.70:by_target[r['target_id']].append({k:r[k] for k in ('model','score','source_id','source_group','family_split','directly_used')})
    lexical=lexical_candidates(target,family_members)
    prior=[json.loads(l) for l in (ROOT/'results/mvr_cache/fairness-audit-20261019/reviewed_examples.jsonl').read_text().splitlines()]
    prior_same={r['target_id'] for r in prior if r['review_label']=='same_underlying_question'}
    membership=[];excluded=set()
    for r in target:
        families=sorted(question_families(r['prompt']) & active.keys())
        reasons=[]
        if families:reasons.append('exposed_core_question_family' if len(r['prompt'])<=1500 else 'quarantine_long_prompt_with_exposed_family_content')
        if r['id'] in prior_same:reasons.append('previously_reviewed_same_core_question')
        if punctuation_free(r['prompt']) in exact:reasons.append('exact_actual_exposure')
        if r['id'] in by_target:reasons.append('quarantine_unresolved_semantic_candidate')
        if r['id'] in lexical:reasons.append('quarantine_rare_shared_full_text_passages')
        if reasons:excluded.add(r['id'])
        membership.append({'query_id':r['id'],'original_track_b':r['semantic_neighbor_count']>0,'excluded':bool(reasons),'families':families,'reasons':reasons,
            'semantic_evidence':json.dumps(by_target.get(r['id'],[])),'lexical_evidence':json.dumps(lexical.get(r['id'],{}))})
    parent=ROOT/'results/attrsc_lmarena_track_b_global/shared'
    parent_manifest=json.loads((parent/'manifest.json').read_text())
    original_ids=np.load(parent/'query_ids.npy',allow_pickle=False)
    selected=np.asarray([int(i) for i in original_ids if int(i) not in excluded],dtype=np.int64)
    assert len(selected)>0 and not(set(map(int,selected)) & prior_same)
    # From here the frozen mask cannot be changed based on labels or metrics.
    out.mkdir(parents=True);shared.mkdir(parents=True)
    np.save(out/'included_query_ids.npy',selected,allow_pickle=False)
    np.save(out/'excluded_query_ids.npy',np.asarray(sorted(set(map(int,original_ids)) & excluded),dtype=np.int64),allow_pickle=False)
    write_json(out/'family_registry.json',{'family_descriptions':FAMILY_DESCRIPTIONS,'active_exposed_families':dict(active),
        'rule_code_sha256':sha256(ROOT/'baseline/mvr_cache/question_families.py'),
        'definition':'Same core question, entities and relevant quantities; presentation changes allowed. Unresolved semantic, shared-passage and long-prompt cases are quarantined rather than labeled equivalent.',
        'covered_source_splits':['train','val'],'answers_or_target_labels_used':False})
    write_json(out/'selection_freeze.json',{'created_unix':time.time(),'included_ids_sha256':sha256(out/'included_query_ids.npy'),'excluded_ids_sha256':sha256(out/'excluded_query_ids.npy'),
        'target_labels_or_model_results_used':False,'semantic_threshold_fixed':.70,'semantic_threshold_is_not_equivalence_label':True,
        'mask_policy':'Exclude entire recognized exposed core-question families and quarantine every unresolved candidate from either exhaustive frozen encoder or rare full-text shingle screen',
        'retained_zero_degree_policy':'Keep every surviving original Track-B query even if filtering removes all its pair neighbors'})
    pq.write_table(pa.Table.from_pylist(membership),out/'query_membership.parquet')
    selected_set=set(map(int,selected))
    queries=pq.read_table(original/'train.parquet').filter(pa.array([r['id'] in selected_set for r in target]))
    pq.write_table(queries,out/'train.parquet')
    # Pair labels enter only after the prompt-only membership has been frozen.
    pair_table=pq.read_table(original/'semantic_pairs.parquet')
    pair_rows=pair_table.to_pylist()
    pair_mask=[p['query_id_1'] in selected_set and p['query_id_2'] in selected_set for p in pair_rows]
    pairs=pair_table.filter(pa.array(pair_mask));pq.write_table(pairs,out/'semantic_pairs.parquet')
    indptr,indices,positive=filtered_csr(selected,pairs.to_pylist())
    positions={int(i):p for p,i in enumerate(original_ids)};take=np.asarray([positions[int(i)] for i in selected])
    for name in ('query_vectors.npy','answer_vectors.npy','generation_token_counts.npy'):
        np.save(shared/name,np.load(parent/name,mmap_mode='r',allow_pickle=False)[take],allow_pickle=False)
    for name,value in (('query_ids.npy',selected),('equivalent_indptr.npy',indptr),('equivalent_indices.npy',indices)):
        np.save(shared/name,value,allow_pickle=False)
    for seed in (42,43,44):
        order=np.load(parent/f'order_seed_{seed}.npy',allow_pickle=False)
        filtered=np.asarray([i for i in order if int(i) in selected_set],dtype=np.int64)
        assert len(filtered)==len(selected) and set(map(int,filtered))==selected_set
        np.save(shared/f'order_seed_{seed}.npy',filtered,allow_pickle=False)
    for name,item in parent_manifest['files'].items():assert sha256(parent/name)==item['sha256'],name
    audit=json.loads((ROOT/'results/mvr_cache/fairness-audit-20261019/overlap_summary.json').read_text())
    assert sha256(original/'train.parquet')==audit['hashes']['target']
    assert sha256(ROOT/'data/mvr_cache_training/manifest.json')==audit['hashes']['split_manifest']
    counts={'original_track_b_queries':len(original_ids),'retained_queries':len(selected),'excluded_original_track_b_queries':len(original_ids)-len(selected),
        'remaining_semantic_pairs':len(pairs),'remaining_equivalent_pairs':positive,'remaining_non_equivalent_pairs':len(pairs)-positive,
        'retained_queries_with_zero_pair_neighbors':len(selected_set-set(pairs['query_id_1'].to_pylist())-set(pairs['query_id_2'].to_pylist())),
        'all_target_queries_matching_rules_or_quarantine':len(excluded),'exposure_source_groups':len(exposed_groups),'exposure_family_members':len(family_members),
        'previously_confirmed_track_b_queries_removed':len(prior_same & set(map(int,original_ids)))}
    manifests=copy.deepcopy(parent_manifest)
    manifests.update(created_at_unix=time.time(),benchmark='AnswerReuse-Arena-track-b-decontaminated-v1',
        parent_shared_manifest_sha256=sha256(parent/'manifest.json'),subset_dataset=str(out),subset_query_sha256=sha256(out/'train.parquet'),
        subset_pair_sha256=sha256(out/'semantic_pairs.parquet'),selection_freeze_sha256=sha256(out/'selection_freeze.json'),
        protocol='Survivors of original Track-B population after frozen question-family exclusion and uncertainty quarantine; original IDs; filtered original permutations; fresh cache per seed; no within-round reset',
        selection=counts|{'all_query_count':len(target),'semantic_pair_endpoint_query_count':len(selected),
            'semantic_pair_count':len(pairs),'equivalent_pair_count':positive,'seeds':[42,43,44]},
        files={p.name:{'sha256':sha256(p),'bytes':p.stat().st_size} for p in sorted(shared.iterdir()) if p.is_file()})
    write_json(shared/'manifest.json',manifests)
    write_json(out/'dataset_manifest.json',{'created_unix':time.time(),'name':'AnswerReuse-Arena_decontaminated_v1','counts':counts,
        'source_checkpoint_sha256':json.loads((ROOT/'results/mvr_cache/training/formal-resume-1/gate.json').read_text())['checkpoint_sha256'],
        'screening_manifest_sha256':sha256(args.screening/'manifest.json'),'source_split_manifest_sha256':audit['hashes']['split_manifest'],
        'source_files_unchanged':True,'original_query_ids_preserved':True,'shared_dir':str(shared),'shared_manifest_sha256':sha256(shared/'manifest.json'),
        'baseline_comparison_requirement':'Every compared system must rerun on these exact shared IDs, orders, vectors, token counts and induced graph; old full-set results are not comparable',
        'limitations':['Question families are content-adjudicated, not proven original seed-row lineage','Unresolved near matches are excluded without asserting equivalence','This is a versioned conservative audited subset, not a proof against every possible paraphrase or encoder pretraining overlap'],
        'files':{p.name:sha256(p) for p in sorted(out.iterdir()) if p.is_file()}})
    print(json.dumps(counts,indent=2),flush=True)


if __name__=='__main__':main()
