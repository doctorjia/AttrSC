"""Read-only benchmark audit. Run from repo root; outputs aggregates, never edits source data."""
from pathlib import Path
import hashlib, json, unicodedata
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'analysis/attrsc_lmarena_benchmark_audit'
QPATH = ROOT / 'data/attrsc_LMArena/train.parquet'
PPATH = ROOT / 'data/attrsc_LMArena/semantic_pairs.parquet'
SPATH = ROOT / 'data/lmarena_arena_human_preference_140k_qa/train.parquet'
q = pd.read_parquet(QPATH)
p = pd.read_parquet(PPATH)
s = pd.read_parquet(SPATH)
m = s.iloc[q.source_row_id.to_numpy()].reset_index(drop=True)

def counts(v):
    return {str(k): int(n) for k,n in v.value_counts(dropna=False).items()}
def quant(v):
    v = pd.Series(v)
    return {'mean':float(v.mean()), **{str(k):float(x) for k,x in v.quantile([0,.25,.5,.75,.9,.95,.99,1]).items()}}
def norm(x):
    return ' '.join(unicodedata.normalize('NFKC',x).casefold().split())
def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for c in iter(lambda:f.read(8*1024*1024), b''):h.update(c)
    return h.hexdigest()
def metadata_profile(df):
    turns = df.conv_metadata.map(lambda x:(x or {}).get('turns'))
    return {'rows':len(df), 'languages':counts(df.language), 'language_count_nonnull':int(df.language.nunique()),
      'is_code':counts(df.is_code), 'quality':counts(df.quality), 'winner':counts(df.winner),
      'models':counts(df.selected_model), 'model_count':int(df.selected_model.nunique()),
      'turns':counts(turns), 'multiturn_rows_turns_gt_1':int((turns>1).sum()),
      'timestamp_min':str(df.timestamp.min()),'timestamp_max':str(df.timestamp.max()),
      'timestamp_missing':int(df.timestamp.isna().sum()), 'question_chars':quant(df.question.str.len()),
      'answer_chars':quant(df.answer.str.len())}
source_unique = s.drop_duplicates('question',keep='first')
left=p.query_id_1.to_numpy();right=p.query_id_2.to_numpy();eq=p.is_equivalent.to_numpy()
N=len(q)
degree=np.bincount(np.r_[left,right],minlength=N)
eqdegree=np.bincount(np.r_[left[eq],right[eq]],minlength=N)
graph=coo_matrix((np.ones(len(p)),(left,right)),shape=(N,N)).tocsr()
n_components, components=connected_components(graph,directed=False)
comp_sizes=np.bincount(components)
edge_counts=np.bincount(components[left],minlength=n_components)
normalized=q.prompt.map(norm)
check={
 'query_id_unique':bool(q.id.is_unique),'pair_id_unique':bool(p.pair_id.is_unique),
 'query_ids_contiguous':bool(np.array_equal(q.id,np.arange(N))),
 'prompt_exact_unique':bool(q.prompt.is_unique),'pair_keys_unique':not bool(p.duplicated(['query_id_1','query_id_2']).any()),
 'pair_ordered_and_valid':bool(((left>=0)&(left<right)&(right<N)).all()),
 'all_query_sim_gt_08':bool((p.query_sim>.8).all()),
 'all_labels_match_answer_threshold':bool(np.array_equal(eq,p.answer_sim>=.8)),
 'degree_columns_match':bool(np.array_equal(degree,q.semantic_neighbor_count) and np.array_equal(eqdegree,q.equivalent_neighbor_count)),
 'canonical_prompt_matches':bool(np.array_equal(q.prompt,m.question)),
 'canonical_answer_matches':bool(np.array_equal(q['response_gpt-4.1-nano'],m.answer)),
 'pair_source_ids_match':bool(np.array_equal(q.source_row_id.to_numpy()[left],p.source_row_id_1) and np.array_equal(q.source_row_id.to_numpy()[right],p.source_row_id_2)),
 'empty_prompts':int(q.prompt.str.strip().eq('').sum()),'empty_answers':int(q['response_gpt-4.1-nano'].str.strip().eq('').sum()),
 'query_nulls':{k:int(v) for k,v in q.isna().sum().items()},'pair_nulls':{k:int(v) for k,v in p.isna().sum().items()}}
manifest=json.loads((QPATH.parent/'dataset_manifest.json').read_text())
check['sha256']={str(x.relative_to(ROOT)):digest(x) for x in [QPATH,PPATH,SPATH]}
check['hashes_match_manifest']=bool(check['sha256'][str(QPATH.relative_to(ROOT))]==manifest['outputs']['queries']['sha256'] and check['sha256'][str(PPATH.relative_to(ROOT))]==manifest['outputs']['semantic_pairs']['sha256'] and check['sha256'][str(SPATH.relative_to(ROOT))]==manifest['source_sha256'])
variants=s.groupby('question',sort=False).agg(rows=('answer','size'),answer_variants=('answer','nunique'),has_good=('quality',lambda x:bool((x=='good').any())))
selected_variants=variants.reindex(q.prompt)
bad=m.quality.eq('bad').to_numpy()
cat={}
for group, key in [('creative_writing_v0.1','creative_writing'),('math_v0.1','math'),('if_v0.1','if')]:
    cat[key]=counts(m.category_tag.map(lambda x:((x or {}).get(group) or {}).get(key)))
for key in ['complexity','creativity','domain_knowledge','problem_solving','real_world','specificity','technical_accuracy']:
    cat[key]=counts(m.category_tag.map(lambda x:((x or {}).get('criteria_v0.1') or {}).get(key)))
bins=pd.cut(p.query_sim,[.8,.85,.9,.95,1.00001],right=False)
band=p.assign(band=bins).groupby('band',observed=False).agg(pairs=('pair_id','size'),positive=('is_equivalent','sum'),mean_answer_sim=('answer_sim','mean'))
band['positive_rate']=band.positive/band.pairs
band.index=band.index.astype(str)
band.to_csv(OUT/'similarity_bands.csv')
lang=pd.concat([source_unique.language.value_counts(normalize=True).rename('source_unique_share'),m.language.value_counts(normalize=True).rename('benchmark_share')],axis=1).fillna(0)
lang['difference_pp']=100*(lang.benchmark_share-lang.source_unique_share)
lang.to_csv(OUT/'language_distribution.csv')
model=m.selected_model.value_counts().rename_axis('model').to_frame('queries')
model.to_csv(OUT/'answer_models.csv')
is_normalized_duplicate_pair=normalized.to_numpy()[left]==normalized.to_numpy()[right]
active=degree>0
r={'audit_date':'2026-10-21','unit_notes':{'source':'QA rows; both_bad creates two rows','source_unique':'exact question, first QA row','benchmark':'unique prompt, one canonical answer','labels':'embedding threshold proxy, not human verified'},
 'counts':{'queries':N,'pairs':len(p),'positive_pairs':int(eq.sum()),'negative_pairs':int((~eq).sum()),'positive_rate':float(eq.mean()),
 'source_qa_rows':len(s),'source_unique_queries':len(source_unique),'selected_share_of_unique_source':N/len(source_unique),
 'active_queries':int(active.sum()),'isolated_queries':int((~active).sum()),'queries_with_positive_neighbor':int((eqdegree>0).sum()),
 'queries_with_only_negative_neighbors':int(((degree>0)&(eqdegree==0)).sum()),
 'normalized_unique_prompts':int(normalized.nunique()),'normalized_duplicate_excess_rows':int(normalized.duplicated().sum()),
 'normalized_duplicate_pairs':int(is_normalized_duplicate_pair.sum()),'normalized_duplicate_pairs_labeled_negative':int((is_normalized_duplicate_pair&~eq).sum()),
 'source_prompts_with_multiple_answers':int((variants.answer_variants>1).sum()),
 'selected_prompts_with_multiple_source_answers':int((selected_variants.answer_variants>1).sum()),
 'canonical_bad_but_good_variant_exists':int((bad&selected_variants.has_good.to_numpy()).sum()),
 'pairs_touching_bad_canonical_answer':int((bad[left]|bad[right]).sum()),
 'positive_pairs_touching_bad_canonical_answer':int(((bad[left]|bad[right])&eq).sum()),
 'answer_threshold_within_001':int((abs(p.answer_sim-.8)<.01).sum()),
 'answer_threshold_within_002':int((abs(p.answer_sim-.8)<.02).sum())},
 'checks':check,'query_degree':quant(degree),'active_query_degree':quant(degree[active]),'query_sim':quant(p.query_sim),'answer_sim':quant(p.answer_sim),
 'graph':{'components_all':int(n_components),'components_active':int((comp_sizes>1).sum()),'largest_components':sorted(comp_sizes.tolist(),reverse=True)[:10],
 'largest_component_pairs':int(edge_counts[np.argmax(comp_sizes)]),
 'top_1pct_query_incident_edge_share':float(np.isin(left,np.argsort(degree)[-int(np.ceil(.01*N)):]).__or__(np.isin(right,np.argsort(degree)[-int(np.ceil(.01*N)):])).mean())},
 'metadata':{'source_qa':metadata_profile(s),'source_unique':metadata_profile(source_unique),'benchmark':metadata_profile(m),'active_benchmark':metadata_profile(m[active]),'isolated_benchmark':metadata_profile(m[~active])},
 'source_category_flags_on_benchmark':cat,'language_total_variation_distance_vs_source_unique':float(.5*abs(lang.benchmark_share-lang.source_unique_share).sum()),
 'similarity_bands':band.reset_index().to_dict(orient='records'),
 'positive_counts_by_answer_threshold':{str(t):int((p.answer_sim>=t).sum()) for t in [.7,.75,.78,.79,.8,.81,.82,.85,.9]}}
(OUT/'audit_results.json').write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n')
# Persist query-ID-only diagnostic examples for manual review; avoid redistributing raw user text.
case_cols=['pair_id','query_id_1','query_id_2','query_sim','answer_sim','is_equivalent']
p.loc[is_normalized_duplicate_pair&~eq,case_cols].sort_values('query_sim',ascending=False).head(30).to_csv(OUT/'normalized_duplicate_negative_examples.csv',index=False)
print(json.dumps({k:r[k] for k in ['counts','checks','query_degree','graph','similarity_bands','positive_counts_by_answer_threshold']},ensure_ascii=False,indent=2))
