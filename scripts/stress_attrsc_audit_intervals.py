#!/usr/bin/env python3
"""Synthetic stress checks for an UNREGISTERED audit inference proposal.

No formal frame, experiment labels, model calls or policy state are used. This
is diagnostic evidence about a candidate inference procedure, never acceptance.
"""
import argparse
from datetime import datetime
import itertools
import json
import os
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.lmarena_paper.contracts import content_id
from benchmarks.lmarena_paper.freeze import sha256
from benchmarks.lmarena_stream.checkpoint import atomic_json


def exact_joint_check():
    # Two methods share tasks, with different signed event contributions. The
    # exact joint covariance must retain shared task exposure, including signs.
    qwen = np.array([0., 1., 0.])
    terra = np.array([1., 0., 1.])
    p1, p2 = np.array([.2,.4,.3]), np.array([.1,.2,0.])
    pi = 1-(1-p1)*(1-p2)
    exposure = np.array([[3.,2.,1.],[-1.,2.,4.]])
    outcomes, probabilities = [], []
    for bits in itertools.product((0,1), repeat=3):
        selected = np.array(bits)
        probabilities.append(np.prod(np.where(selected,pi,1-pi)))
        outcomes.append(exposure @ (qwen+selected/pi*(terra-qwen)))
    outcomes, probabilities = np.array(outcomes), np.array(probabilities)
    mean = probabilities @ outcomes
    covariance = ((outcomes-mean).T*probabilities) @ (outcomes-mean)
    analytic = (exposure*((1-pi)/pi*(terra-qwen)**2)) @ exposure.T
    assert np.allclose(mean,exposure@terra) and np.allclose(covariance,analytic)
    return {'expected_totals':mean.tolist(),'true_totals':(exposure@terra).tolist(),
        'enumerated_joint_covariance':covariance.tolist(),'analytic_joint_covariance':analytic.tolist(),
        'status':'EXACT_ENUMERATION_AGREES'}


SCENARIOS = (
    {'name':'dense_domain','hit_fraction':1.,'invalid_rate':.10,'unresolved_rate':0.,'census':False,'unequal':False},
    {'name':'rare_errors_dense_domain','hit_fraction':1.,'invalid_rate':.02,'unresolved_rate':0.,'census':False,'unequal':False},
    {'name':'sparse_hit_partial_audit','hit_fraction':.02,'invalid_rate':.02,'unresolved_rate':0.,'census':False,'unequal':False},
    {'name':'sparse_hit_census','hit_fraction':.02,'invalid_rate':.02,'unresolved_rate':0.,'census':True,'unequal':False},
    {'name':'unequal_clusters_task_reuse','hit_fraction':.30,'invalid_rate':.02,'unresolved_rate':0.,'census':False,'unequal':True},
    {'name':'unresolved_conservative_sparse','hit_fraction':.02,'invalid_rate':.02,'unresolved_rate':.03,'census':False,'unequal':False},
)


def simulate(spec, rng, populations, groups, replicates):
    records = []
    target = spec['invalid_rate']+spec['unresolved_rate']
    for _ in range(populations):
        sizes = np.minimum(rng.geometric(.18,groups),60) if spec['unequal'] else np.full(groups,6)
        shape = (groups,int(sizes.max()))
        present = np.arange(shape[1])[None,:] < sizes[:,None]
        hit = (rng.random(shape)<spec['hit_fraction']) & present
        # Reuse retains every exposure while each unique task has one audit draw.
        multiplicity = rng.integers(1,4,shape)
        if spec['unequal']:
            multiplicity *= np.minimum(rng.geometric(.25,(groups,1)),30)
        weight = multiplicity*hit
        theta = rng.beta(target*10,(1-target)*10,(groups,1))
        terra_bad = rng.random(shape)<theta
        qwen_bad = np.where(terra_bad,rng.random(shape)<.4,rng.random(shape)<.005)
        p1 = np.ones(shape) if spec['census'] else np.where(qwen_bad,.55,.18)
        p2 = np.ones(shape) if spec['census'] else np.where(hit,.22,.05)
        pi = 1-(1-p1)*(1-p2)
        sampled = (rng.random(shape)<p1) | (rng.random(shape)<p2)
        residual = terra_bad.astype(float)-qwen_bad.astype(float)
        denominator = weight.sum(axis=1)
        augmented = (weight*(qwen_bad+sampled/pi*residual)).sum(axis=1)
        true_groups = (weight*terra_bad).sum(axis=1)
        if spec['census']:
            assert np.array_equal(augmented,true_groups)
        if not denominator.sum():
            records.append({'zero_hit':True})
            continue
        counts = rng.multinomial(groups,np.full(groups,1/groups),size=replicates)
        bootstrap_denominator = counts@denominator
        defined = bootstrap_denominator>0
        bootstrap = (counts[defined]@augmented)/bootstrap_denominator[defined]
        low, high = np.quantile(bootstrap,[.025,.975])
        point = augmented.sum()/denominator.sum()
        # Preserve out-of-range estimates and undefined replicates. No clipping
        # or zero filling to improve the diagnostic's apparent coverage.
        physical = 0<=point<=1
        frame_rate = true_groups.sum()/denominator.sum()
        records.append({'zero_hit':False,'estimate':float(point),
            'finite_frame_rate':float(frame_rate),
            'H':int(denominator.sum()),'hit_source_groups':int(np.count_nonzero(denominator)),
            'interval':[float(low),float(high)],'covered':bool(low<=target<=high),
            'finite_frame_covered':bool(low<=frame_rate<=high),
            'all_groups_have_zero_augmented_error':bool(np.all(augmented==0)),
            'zero_width_zero_upper':bool(low==high==0),
            'out_of_range_estimate':not physical,
            'undefined_replicates':int((~defined).sum()),
            'would_false_pass_risk_01':bool(physical and defined.all() and high<=.01 and target>.01),
            'would_false_pass_finite_frame_risk_01':bool(physical and defined.all() and high<=.01 and frame_rate>.01)})
    valid = [row for row in records if not row['zero_hit']]
    return {'specification':spec,'synthetic_superpopulation_risk_target':target,
        'populations':populations,'nonzero_hit_populations':len(valid),
        'source_groups_per_population':groups,'joint_cluster_replicates':replicates,
        'coverage_95':float(np.mean([row['covered'] for row in valid])) if valid else None,
        'finite_frame_coverage_95':float(np.mean([row['finite_frame_covered'] for row in valid])) if valid else None,
        'coverage_monte_carlo_SE':float(np.sqrt(np.mean([row['covered'] for row in valid])*(1-np.mean([row['covered'] for row in valid]))/len(valid))) if valid else None,
        'mean_estimate':float(np.mean([row['estimate'] for row in valid])) if valid else None,
        'mean_finite_frame_rate':float(np.mean([row['finite_frame_rate'] for row in valid])) if valid else None,
        'zero_width_zero_upper_populations':sum(row['zero_width_zero_upper'] for row in valid),
        'zero_augmented_error_populations':sum(row['all_groups_have_zero_augmented_error'] for row in valid),
        'out_of_range_estimate_populations':sum(row['out_of_range_estimate'] for row in valid),
        'undefined_replicate_populations':sum(row['undefined_replicates']>0 for row in valid),
        'hypothetical_false_pass_risk_01_populations':sum(row['would_false_pass_risk_01'] for row in valid),
        'hypothetical_false_pass_finite_frame_risk_01_populations':sum(row['would_false_pass_finite_frame_risk_01'] for row in valid),
        'median_H':float(np.median([row['H'] for row in valid])) if valid else None,
        'median_hit_source_groups':float(np.median([row['hit_source_groups'] for row in valid])) if valid else None,
        'diagnostic_first_population':records[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    if (out/'registration.json').exists():
        raise FileExistsError('preserve prior diagnostics; use a fresh stress output')
    seed, populations, groups, replicates = 2026110601,256,300,2000
    specification={'purpose':'synthetic draft inference stress diagnostic only',
        'script_sha256':sha256(Path(__file__)),'seed':seed,'populations_per_scenario':populations,
        'groups_per_population':groups,'replicates':replicates,'scenarios':SCENARIOS,
        'labels':'generated synthetic only; no experiment labels read',
        'method_changes':False,'formal_audit_registration':False,'model_calls':0}
    specification['specification_id']=content_id(specification)
    atomic_json(out/'registration.json',specification)
    rng = np.random.Generator(np.random.PCG64(seed))
    start = time.monotonic()
    results=[]
    try:
        for scenario in SCENARIOS:
            atomic_json(out/'status.json',{'status':'RUNNING_SYNTHETIC_DIAGNOSTIC','scenario':scenario['name'],'pid':os.getpid()})
            result=simulate(scenario,rng,populations,groups,replicates)
            results.append(result)
            atomic_json(out/(scenario['name']+'.json'),result)
            print(json.dumps({k:result[k] for k in ('specification','coverage_95','finite_frame_coverage_95','zero_width_zero_upper_populations','hypothetical_false_pass_finite_frame_risk_01_populations')}),flush=True)
        report={'status':'STRESS_DIAGNOSTICS_COMPLETE_DESIGN_STILL_UNREGISTERED',
            'specification_id':specification['specification_id'],'exact_joint_check':exact_joint_check(),
            'scenarios':results,'wall_seconds':time.monotonic()-start,
            'at_hkt':datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat(),
            'limitations':['Synthetic superpopulation coverage is distinct from conditional fixed-frame coverage.',
                '256 populations per scenario only; Monte Carlo uncertainty is reported.',
                'Current bootstrap candidate alone can fail for sparse domains; no formal adoption or quota from this check.',
                'No test data, formal audit sample, policy parameter or frozen implementation was changed.'],
            'formal_acceptance_issued':False,'model_calls':0}
        report['diagnostic_id']=content_id(report)
        atomic_json(out/'report.json',report)
        atomic_json(out/'status.json',{'status':report['status'],'diagnostic_id':report['diagnostic_id'],'wall_seconds':report['wall_seconds']})
    except BaseException as error:
        atomic_json(out/'status.json',{'status':'INCOMPLETE_SYNTHETIC_DIAGNOSTIC','error':str(error)})
        raise


if __name__=='__main__':
    main()
