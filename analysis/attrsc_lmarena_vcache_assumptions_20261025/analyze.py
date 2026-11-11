"""Reproducible, offline audit of the vCache assumptions on AttrSC_LMArena.

No LLM calls or experimental state changes. Pair-label fits are diagnostics for
the supplied answer-cosine proxy, not tests against independently judged truth.
"""
from pathlib import Path
import hashlib
import json
import warnings

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import fisher_exact
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
DATA = ROOT / 'data/attrsc_LMArena'
RNG_SEED = 20261025


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def sigmoid_fit(s, y, restricted=True):
    # z=(s-.9)/.1, logit=a+b*z. Eq.9 imposes b>0 and -b<=a<=9b.
    # This parameterization gives a convex logistic objective with linear constraints.
    z = (s - .9) * 10
    def fun(v):
        logits = v[0] + v[1] * z
        error = expit(logits) - y
        return np.mean(np.logaddexp(0, logits) - y * logits), np.array([error.mean(), np.mean(error*z)])
    constraints = ({'type': 'ineq', 'fun': lambda v: np.array([v[0]+v[1], 9*v[1]-v[0]]),
                    'jac': lambda v: np.array([[1., 1.], [-1., 9.]])},) if restricted else ()
    bounds = [(None, None), (1e-8, None)] if restricted else [(None, None), (None, None)]
    fit = minimize(fun, np.array([-1., 2.]), jac=True, method='SLSQP',
                   bounds=bounds, constraints=constraints, options={'maxiter': 300, 'ftol': 1e-10})
    if not fit.success:
        raise RuntimeError(f'Fit failed: {fit.message}')
    return fit.x


def prediction(v, s):
    return expit(v[0] + v[1]*(s-.9)*10)


def loss(y, p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-8, 1-1e-8)
    return {'brier': float(np.mean((y-p)**2)),
            'log_loss': float(np.mean(-y*np.log(p)-(1-y)*np.log1p(-p)))}


def bins(frame, score='query_sim', label='is_equivalent', cuts=None):
    cuts = cuts or [.8, .85, .9, .95, .98, 1.00001]
    g = frame.groupby(pd.cut(frame[score], cuts, right=False), observed=True)
    r = g.agg(n=(label, 'size'), positives=(label, 'sum'), rate=(label, 'mean'), mean_similarity=(score, 'mean')).reset_index()
    r[r.columns[0]] = r.iloc[:, 0].astype(str)
    return r


def main():
    q = pd.read_parquet(DATA / 'train.parquet')
    p = pd.read_parquet(DATA / 'semantic_pairs.parquet')
    assert q.id.tolist() == list(range(len(q)))
    assert q.prompt.is_unique and not q.isna().any().any()
    assert not p.isna().any().any() and not p.duplicated(['query_id_1', 'query_id_2']).any()
    assert ((p.query_id_1 < p.query_id_2) & (p.query_sim > .8)).all()
    assert (p.is_equivalent == (p.answer_sim >= .8)).all()
    degree = np.bincount(np.r_[p.query_id_1, p.query_id_2], minlength=len(q))
    assert np.array_equal(degree, q.semantic_neighbor_count)
    source_path = ROOT / 'data/lmarena_arena_human_preference_140k_qa/train.parquet'
    source = pq.read_table(source_path, columns=['evaluation_session_id', 'language', 'timestamp', 'quality']).to_pandas()
    meta = source.iloc[q.source_row_id.to_numpy()].reset_index(drop=True)
    sessions = meta.evaluation_session_id.value_counts()
    monthly = meta.assign(month=meta.timestamp.dt.to_period('M').astype(str),
                          english=meta.language.eq('en'), bad_answer=meta.quality.eq('bad')).groupby('month').agg(
        n=('language','size'), english_fraction=('english','mean'), bad_answer_fraction=('bad_answer','mean'))
    monthly.to_csv(OUT/'source_monthly_composition.csv')
    same_session = meta.evaluation_session_id.iloc[p.query_id_1].to_numpy() == meta.evaluation_session_id.iloc[p.query_id_2].to_numpy()
    summary = {
        'scope': 'Full data/attrsc_LMArena; static graph and full streaming-v2 random orders. Historical Track-B traces are separately labeled supplemental diagnostics.',
        'query_sha256': sha(DATA/'train.parquet'), 'pairs_sha256': sha(DATA/'semantic_pairs.parquet'),
        'counts': {'queries': len(q), 'pairs': len(p), 'positive_pairs': int(p.is_equivalent.sum()),
                   'negative_pairs': int((~p.is_equivalent).sum()), 'queries_with_neighbors': int((degree>0).sum()),
                   'zero_neighbor_queries': int((degree==0).sum()), 'degree_median_active': float(np.median(degree[degree>0])),
                   'degree_max': int(degree.max())},
        'source_clusters': {'sessions': len(sessions), 'multi_query_sessions': int((sessions>1).sum()),
                            'queries_in_multi_query_sessions': int(sessions[sessions>1].sum()),
                            'pairs_within_same_session': int(same_session.sum()),
                            'same_session_fraction_random_query_pairs': float(np.sum(sessions*(sessions-1))/(len(q)*(len(q)-1))),
                            'canonical_answer_quality_bad': int((meta.quality=='bad').sum())},
        'source_timestamp_range': [str(meta.timestamp.min()), str(meta.timestamp.max())],
        'source_monthly_composition': monthly.reset_index().to_dict('records'),
        'cross_validation_protocol': 'Three folds of source sessions, seed 20261025. Global test pairs have both endpoints in the held-out fold; training pairs have neither endpoint in it. Crossing edges are omitted for that fold. Per-entry models split peers by source session; entries remain fixed, and each eligible entry is fit separately.',
        'limitations': [
            'A random permutation has identical marginal distributions but dependent draws conditional on the frozen finite corpus.',
            'Shared sessions and pair endpoints are dependence risks; semantic similarity by itself does not establish non-independence.',
            'The semantic graph is selected at query cosine > .8, and pair-uniform sampling overweights high-degree queries.',
            'Correctness is the canonical-answer cosine >= .8 proxy, not human or independent LLM judgment.',
            'Static per-entry graph neighborhoods differ from nearest-neighbor routing in a growing online cache.',
            'Local Fisher tests assume independent Bernoulli outcomes within an entry; shared source sessions may violate this. Holm controls multiplicity across entries, not within-entry dependence.',
            'Cross-validation estimates descriptive prediction error under the finite benchmark; no IID confidence interval or theorem verification is claimed.',
            'Historical traces use 30,983 graph endpoints and are not the current 42,580-query streaming-v2 population.'
        ]}
    bins(p).to_csv(OUT/'pair_similarity_bins.csv', index=False)
    # Per-query features, independent of cache state, for permutation diagnostics.
    features = pd.DataFrame({'english': (meta.language=='en').astype(float),
                             'bad_answer': (meta.quality=='bad').astype(float),
                             'log_prompt_length': np.log1p(q.prompt.str.len()),
                             'log_degree': np.log1p(degree)})
    std = features.std(ddof=0).to_numpy()
    features = features.to_numpy()
    def drift(order):
        parts = np.array_split(features[order], 10)
        means = np.array([x.mean(axis=0) for x in parts])
        return float(np.max((means.max(axis=0)-means.min(axis=0))/std)), means
    rng = np.random.default_rng(RNG_SEED)
    null = np.array([drift(rng.permutation(len(q)))[0] for _ in range(999)])
    order_rows, drift_rows = [], []
    for seed in (42, 43, 44):
        path = ROOT/f'results/attrsc_lmarena_streaming_v2/shared/order_seed_{seed}.npy'
        order = np.load(path, allow_pickle=False)
        assert np.array_equal(np.sort(order), q.id.to_numpy())
        assert np.array_equal(order, np.random.default_rng(seed).permutation(q.id.to_numpy()))
        stat, means = drift(order)
        order_rows.append({'seed': seed, 'n': len(order), 'unique': len(np.unique(order)), 'sha256': sha(path),
                           'max_standardized_decile_range': stat, 'permutation_p_999': float((1+(null>=stat).sum())/1000),
                           'lag1_correlations': [float(np.corrcoef(features[order[:-1],j], features[order[1:],j])[0,1]) for j in range(4)]})
        for i, row in enumerate(means):
            drift_rows.append(dict(seed=seed, decile=i+1, **dict(zip(['english','bad_answer','log_prompt_length','log_degree'],row))))
    summary['order_diagnostics'] = order_rows
    pd.DataFrame(drift_rows).to_csv(OUT/'order_deciles.csv', index=False)
    # Keep sessions disjoint in validation. In each local model the anchor is
    # fixed by definition; peer observations from the same session stay together.
    split_rng = np.random.default_rng(RNG_SEED)
    session_fold = dict(zip(sorted(meta.evaluation_session_id.unique()),
                            split_rng.integers(0,3,meta.evaluation_session_id.nunique())))
    query_folds = meta.evaluation_session_id.map(session_fold).to_numpy()
    p['fold1'] = query_folds[p.query_id_1]
    p['fold2'] = query_folds[p.query_id_2]
    directed = pd.concat([p.rename(columns={'query_id_1':'anchor','query_id_2':'peer'}),
                          p.rename(columns={'query_id_2':'anchor','query_id_1':'peer'})], ignore_index=True)
    directed['fold'] = query_folds[directed.peer.to_numpy()]
    global_rows = []
    for fold in range(3):
        train = p[(p.fold1!=fold)&(p.fold2!=fold)]
        test = p[(p.fold1==fold)&(p.fold2==fold)]
        for name in ['eq9', 'unrestricted_logistic', 'isotonic', 'constant']:
            s, y = train.query_sim.to_numpy(), train.is_equivalent.to_numpy(float)
            x, yt = test.query_sim.to_numpy(), test.is_equivalent.to_numpy(float)
            if name in ('eq9','unrestricted_logistic'):
                pred = prediction(sigmoid_fit(s,y,restricted=name=='eq9'), x)
            elif name=='isotonic':
                pred = IsotonicRegression(out_of_bounds='clip').fit(s,y).predict(x)
            else: pred = np.full(len(x), (y.sum()+.5)/(len(y)+1))
            global_rows.append(dict(fold=fold, model=name, n=len(x), train_n=len(train), **loss(yt,pred)))
    pd.DataFrame(global_rows).to_csv(OUT/'global_cross_validation.csv', index=False)
    fullfit = sigmoid_fit(p.query_sim.to_numpy(),p.is_equivalent.to_numpy(float))
    summary['global_fit'] = {'t': float(.9-fullfit[0]/(10*fullfit[1])), 'gamma': float(10*fullfit[1]),
                             'auc': float(roc_auc_score(p.is_equivalent,p.query_sim))}
    entries, cv, quartile_rows = [], [], []
    for anchor,g in directed.groupby('anchor', sort=True):
        if len(g)<40: continue
        g=g.sort_values('query_sim')
        s,y=g.query_sim.to_numpy(),g.is_equivalent.to_numpy(float)
        quartiles=np.array_split(np.arange(len(g)),4)
        low,high=y[quartiles[0]],y[quartiles[-1]]
        _,pv=fisher_exact([[low.sum(),len(low)-low.sum()],[high.sum(),len(high)-high.sum()]],alternative='greater')
        entries.append(dict(anchor=int(anchor), n=len(g), positives=int(y.sum()), low_n=len(low), low_positive=int(low.sum()),
                            high_n=len(high), high_positive=int(high.sum()), low_rate=low.mean(), high_rate=high.mean(),
                            reversal_p=float(pv), any_label_inversion=bool((np.maximum.accumulate(y) > y).any())))
        for i,idx in enumerate(quartiles):
            quartile_rows.append(dict(anchor=int(anchor),quartile=i+1,n=len(idx),positives=int(y[idx].sum()),
                                      rate=y[idx].mean(),min_similarity=s[idx].min(),max_similarity=s[idx].max()))
        for fold in range(3):
            tr=g.fold.to_numpy()!=fold; te=~tr
            if not te.any() or tr.sum()<2: continue
            for name in ['eq9','unrestricted_logistic','isotonic','constant']:
                if name in ('eq9','unrestricted_logistic'):
                    pred=prediction(sigmoid_fit(s[tr],y[tr],restricted=name=='eq9'),s[te])
                elif name=='isotonic':
                    pred=IsotonicRegression(out_of_bounds='clip').fit(s[tr],y[tr]).predict(s[te])
                else: pred=np.full(te.sum(),(y[tr].sum()+.5)/(tr.sum()+1))
                # Match clipping across models to avoid infinite losses for small training sets.
                eps=.5/(tr.sum()+1);pred=np.clip(pred,eps,1-eps)
                cv.append(dict(anchor=int(anchor),fold=fold,model=name,n=int(te.sum()),**loss(y[te],pred)))
    e=pd.DataFrame(entries).sort_values('reversal_p')
    e['holm_p']=np.minimum(1,np.maximum.accumulate(e.reversal_p.to_numpy()*np.arange(len(e),0,-1)))
    e.to_csv(OUT/'per_entry_diagnostics.csv', index=False)
    pd.DataFrame(quartile_rows).to_csv(OUT/'per_entry_quartiles.csv',index=False)
    c=pd.DataFrame(cv);c.to_csv(OUT/'per_entry_cross_validation.csv',index=False)
    summary['per_entry']={'eligible_n_ge_40':len(e),'mixed_label_entries':int(((e.positives>0)&(e.positives<e.n)).sum()),
                          'high_quartile_below_low':int((e.high_rate<e.low_rate).sum()),
                          'holm_reversal_below_005_under_bernoulli_null':int((e.holm_p<.05).sum()),
                          'cv_micro':{m:{k:float(np.average(g[k],weights=g.n)) for k in ['brier','log_loss']} for m,g in c.groupby('model')},
                          'top_reversals':e.head(8).to_dict('records')}
    print('Static graph and orders complete',flush=True)
    traces=[]
    for seed in (42,43,44):
        t=pd.read_json(ROOT/f'results/attrsc_lmarena_track_b_global/vcache/seed_{seed}/trace.jsonl',lines=True)
        v=t.dropna(subset=['candidate_query_id'])
        st=v.groupby('candidate_query_id').candidate_label.agg(['size','sum'])
        bins(v,'candidate_query_similarity','candidate_label',[0,.6,.7,.8,.85,.9,.95,.98,1.00001]).to_csv(OUT/f'historical_trace_{seed}_bins.csv',index=False)
        rows=[]
        for anchor,g in v.groupby('candidate_query_id'):
            if len(g)<20: continue
            sg=g.sort_values('candidate_query_similarity'); y=sg.candidate_label.to_numpy(int);idx=np.array_split(np.arange(len(g)),2)
            lo,hi=y[idx[0]],y[idx[1]]
            _,pv=fisher_exact([[lo.sum(),len(lo)-lo.sum()],[hi.sum(),len(hi)-hi.sum()]],alternative='greater')
            rows.append(dict(anchor=int(anchor),n=len(g),positive=int(y.sum()),low_rate=lo.mean(),high_rate=hi.mean(),p=pv))
        f=pd.DataFrame(rows).sort_values('p');f['holm_p']=np.minimum(1,np.maximum.accumulate(f.p.to_numpy()*np.arange(len(f),0,-1)))
        f.to_csv(OUT/f'historical_trace_{seed}_entries.csv',index=False)
        traces.append(dict(seed=seed,requests=len(t),candidate_entries=len(st),median_observations=float(st['size'].median()),
                           entries_ge_20=int((st['size']>=20).sum()),entries_ge_40=int((st['size']>=40).sum()),
                           significant_half_reversals=int((f.holm_p<.05).sum()),
                           cold_start_requests=int((t.adaptation_phase=='cold_start').sum())))
    summary['historical_track_b_trace_diagnostics']=traces
    current=ROOT/'results/attrsc_lmarena_streaming_v2/p5_formal/runs/vcache/7c71ce334690/seed_42'
    result=json.loads((current/'result.json').read_text())
    summary['current_full_stream_result']={k:result['summary'][k] for k in ['requests','hits','wrong_hits','correct_hits']}
    summary['current_full_stream_result']['delta']=result['parameters']['delta']
    summary['current_full_stream_result']['wrong_per_request']=result['summary']['wrong_hits']/result['summary']['requests']
    summary['current_full_stream_result']['caveat']='Aggregate observed error below delta does not verify the per-request theorem or its assumptions.'
    (OUT/'results.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    warnings.filterwarnings('ignore',category=RuntimeWarning,module='scipy.optimize')
    main()
