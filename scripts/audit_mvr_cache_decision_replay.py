#!/usr/bin/env python
"""Replay native Bayesian decisions on frozen traces, without GPU or cache edits."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
import warnings
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from baseline.mvr_cache.common import bootstrap,write_json
bootstrap()
from scipy.stats import norm
from vcache.vcache_policy.strategies.verified import _Algorithm,_Action
from vcache.vcache_core.cache.embedding_store.embedding_metadata_storage.embedding_metadata_obj import EmbeddingMetadataObj


class RecordedAlgorithm(_Algorithm):
    def __init__(self):
        super().__init__(delta=.02)
        self.z=norm.ppf(1-self.epsilon_grid)
        self.last_tau=None
        self.last_failed=False
        self.validation_count=0

    def _get_t_primes(self, t_hat, var_t):
        value=np.clip(t_hat+self.z*np.sqrt(var_t),0.,1.)
        if self.validation_count<100:
            native=super()._get_t_primes(t_hat,var_t)
            assert np.allclose(value,native,rtol=0,atol=1e-14)
            self.validation_count+=1
        return value

    def _estimate_parameters(self,*args,**kwargs):
        result=super()._estimate_parameters(*args,**kwargs)
        self.last_failed=result[0]==-1
        return result

    def _get_tau(self,*args,**kwargs):
        self.last_tau=super()._get_tau(*args,**kwargs)
        return self.last_tau


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    run=ROOT/'results/attrsc_lmarena_track_b_decontaminated_v1/mvr_cache'
    reports=[]; diagnostics=[]
    warnings.filterwarnings('ignore',category=FutureWarning)
    for seed in (42,43,44):
        algorithm=RecordedAlgorithm();random.seed(seed);metadata={};counts=Counter();mismatches=[];taus=[];positive=[]
        for line in (run/f'seed_{seed}/trace.jsonl').open():
            r=json.loads(line);c=r['candidate_id'];q=r['query_id']
            if c is not None:
                meta=metadata[c];n=len(meta.observations)
                algorithm.last_tau=None;algorithm.last_failed=False
                action=algorithm.select_action(similarity_score=r['maxsim_score'],metadata=meta)
                if (action==_Action.EXPLOIT)!=r['hit']:mismatches.append(r['event'])
                y=r['candidate_answer_cosine']>=.8
                if algorithm.last_failed:counts['fit_failed']+=1
                if algorithm.last_tau is not None:
                    tau=algorithm.last_tau;taus.append(tau);positive.append(y)
                    counts['eligible']+=1;counts['eligible_hits']+=r['hit'];counts['eligible_fp']+=r['hit'] and not y
                    diagnostics.append(dict(seed=seed,event=r['event'],candidate_id=c,positive=y,hit=r['hit'],tau=tau,
                        observations=n,real_positive=sum(v for _,v in meta.observations)-1,
                        t_hat=meta.t_hat,gamma=meta.gamma,var_t=meta.var_t,score=r['maxsim_score']))
                if not r['hit']:
                    algorithm.add_observation_to_metadata(similarity_score=r['maxsim_score'],is_correct=y,metadata=meta)
            if r['inserted']:metadata[q]=EmbeddingMetadataObj(embedding_id=q,response='',id_set=q)
        # Native comparison is uniform(0,1) <= tau: out-of-range tau saturates
        # the action probability even though the native raw tau is not clipped.
        taus=np.array(taus);positive=np.array(positive);prob=1-np.clip(taus,0,1)
        report=dict(seed=seed,decision_mismatches=mismatches,counts=dict(counts),
            tau_quantiles=np.quantile(taus,[0,.1,.5,.9,1]).tolist(),
            expected_hits=float(prob.sum()),expected_false_hits=float(prob[~positive].sum()),
            expected_precision=float(prob[positive].sum()/prob.sum()),
            nonpositive_tau=int((taus<=0).sum()),
            vectorized_quantile_parity_cases=algorithm.validation_count)
        reports.append(report);print(json.dumps(report),flush=True)
    import pyarrow as pa
    import pyarrow.parquet as pq
    pq.write_table(pa.Table.from_pylist(diagnostics),args.out.with_suffix('.parquet'))
    assert not any(r['decision_mismatches'] for r in reports)
    write_json(args.out,dict(passed=True,seeds=reports,
        method='Native select_action, native logistic fit/update and seeded Python RNG; only norm.ppf vectorized with parity checks. All recorded candidates/scores held fixed.',
        limitations='Does not establish counterfactual candidate recall or score rankings; no new GPU experiment.'))


if __name__=='__main__':main()
