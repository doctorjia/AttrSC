import itertools
import math

import numpy as np
import pytest

from scripts.draft_attrsc_finite_frame_bounds import fixed_frame_bounds, task_coefficients


def test_all_binary_completions_match_sharp_signed_reuse_bounds():
    terms=[('a',3),('b',-2),('a',4),('c',5),('d',-7),('c',-1),('e',2)]
    reviewed={'a':'valid','b':'invalid','c':'unresolved'}
    result=fixed_frame_bounds(terms,reviewed,constant=10,denominator=13)
    oracle=[]
    for c,d,e in itertools.product((0,1),repeat=3):
        value={'a':1,'b':0,'c':c,'d':d,'e':e}
        oracle.append((10+sum(weight*value[task] for task,weight in terms))/13)
    assert result['lower']==min(oracle) and result['upper']==max(oracle)
    assert result['NOT_SCORED_tasks']==['d','e']
    assert result['unresolved_reviewed_tasks']==['c']


def test_same_task_paired_quality_is_zero_for_missing_and_unresolved_labels():
    for labels in ({},{'shared':'unresolved'}):
        result=fixed_frame_bounds([('shared',1),('shared',-1)]*100,labels,denominator=100)
        assert result['lower']==result['upper']==0
        assert result['influential_unique_tasks']==0
    assert task_coefficients([('shared',1)]*100)=={'shared':100}


def test_zero_observed_errors_cannot_certify_unreviewed_hit_error_absent():
    # Nine reviewed V HITs and one unaudited HIT. A zero model/observed-error
    # bootstrap can return [0,0], while the actual finite-frame risk may be .1.
    terms=[(f't{i}',-1) for i in range(10)]
    labels={f't{i}':'valid' for i in range(9)}
    result=fixed_frame_bounds(terms,labels,constant=10,denominator=10)
    assert result['lower']==0 and result['upper']==.1
    assert result['upper']>.01
    labels['t9']='invalid'
    census=fixed_frame_bounds(terms,labels,constant=10,denominator=10)
    assert census['lower']==census['upper']==.1


def test_same_source_draws_and_shared_task_values_envelope_oracle_bootstrap():
    # Two sources share one task; this bound's algebra even permits that reuse.
    # It does not assert the independence assumptions of the Poisson proposal.
    sources=[[('shared',2),('only_a',-1)],[('shared',-1),('only_b',4)]]
    bounds=[]
    for source_counts in ((2,0),(1,1),(0,2)):
        terms=[(task,weight*count) for source,count in zip(sources,source_counts) for task,weight in source]
        bounds.append(fixed_frame_bounds(terms,{'only_a':'valid'}))
    for shared,b in itertools.product((0,1),repeat=2):
        labels={'shared':shared,'only_a':1,'only_b':b}
        values=[]
        for source_counts in ((2,0),(1,1),(0,2)):
            values.append(sum(count*sum(weight*labels[task] for task,weight in source)
                              for source,count in zip(sources,source_counts)))
        for value,bound in zip(values,bounds):
            assert bound['lower']<=value<=bound['upper']
        assert np.quantile([row['lower'] for row in bounds],.025)<=np.quantile(values,.025)
        assert np.quantile([row['upper'] for row in bounds],.975)>=np.quantile(values,.975)


@pytest.mark.parametrize('bad', [float('nan'),float('inf'),True])
def test_nonfinite_weights_and_fake_completed_labels_rejected(bad):
    with pytest.raises(ValueError): fixed_frame_bounds([('task',bad)],{})
    with pytest.raises(ValueError): fixed_frame_bounds([('task',1)],{},denominator=bad)
    with pytest.raises(ValueError): fixed_frame_bounds([('task',1)],{'task':'NOT_SCORED'})


def test_missing_and_unresolved_are_distinct_and_census_bounds_still_retain_U():
    bounds=fixed_frame_bounds([('missing',2),('U',3),('I',4)],{'U':'unresolved','I':'invalid'})
    assert bounds['lower']==0 and bounds['upper']==5
    assert bounds['NOT_SCORED_tasks']==['missing'] and bounds['unresolved_reviewed_tasks']==['U']
    assert not bounds['formal_rule_changed'] and not bounds['source_population_coverage_claim']
