import json
from pathlib import Path

import pytest

from benchmarks.lmarena_paper.metrics import paired_bootstrap, summarize
from benchmarks.lmarena_paper.selection import choose, configurations, register, test_status as status_for_test


def event(i, *, hit=True, b=100, served='s', ref='r', group=None, seed=142, extra=0):
    return {'event_id': str(i), 'query_id': i, 'kind': 'hit' if hit else 'miss', 'baseline_tokens': b,
            'served_task_id': served, 'reference_task_id': ref, 'source_group_id': group or f'g{i}',
            'seed': seed, 'extra_tokens': extra,
            'costs': [{'input_tokens': extra, 'output_tokens': 0}] if extra else []}


def census(judgments):
    return {'design_id': 'fixture-census', 'sample_kind': 'probability', 'complete': True,
            'frame': {t: {'pi': 1., 'stratum': 'all'} for t in judgments}, 'sample': dict(judgments)}


def summary(events, judgments, **kw):
    return summarize(events, judgments, audit=census(judgments), bootstrap_replicates=20, **kw)


def test_pooled_totals_are_not_mean_ratios_and_negative_savings_retained():
    events = [event(0, b=1000, served='bad', ref='good', extra=20)] + [
              event(i, b=100, served='good', ref='good', seed=143) for i in range(1, 10)]
    result = summary(events, {'good': 'valid', 'bad': 'invalid'})
    assert result['status'] == 'COMPLETE'
    assert result['totals']['H'] == 10 and result['totals']['B'] == 1900
    assert result['conservative']['R_hit'] == .1  # not (.0 + 1.) / 2
    assert result['conservative']['S_valid'] == pytest.approx(880 / 1900)
    assert result['conservative']['S_cons'] == pytest.approx(1 - 20 / 1900)
    costly = summary(events, {'good': 'valid', 'bad': 'invalid'}, extra_tokens=3000)
    assert costly['conservative']['S_valid'] < 0


def test_unresolved_bounds_identical_task_zero_delta_and_zero_hits_na():
    events = [event(0, hit=False, served='u', ref='u'), event(1, served='v', ref='u')]
    result = summary(events, {'u': 'unresolved', 'v': 'unresolved'})
    assert result['conservative']['R_hit'] == 1.
    assert result['optimistic']['R_hit'] == 0.
    assert result['unresolved_bounds']['quality_delta'] == [-.5, .5]
    assert result['unresolved_bounds']['S_valid'] == [0, .5]
    none = summary([event(0, hit=False, served='u', ref='u'), event(1, hit=False, served='u', ref='u')], {'u': 'unresolved'})
    assert none['conservative']['R_hit'] is None
    assert none['conservative']['quality_delta'] == 0
    assert status_for_test(none, {'status': 'SELECTED', 'epsilon': .01}) == 'ZERO_HIT'


def test_probability_difference_correction_preserves_exposures_and_shared_task():
    events = [event(0, served='a', ref='a'), event(1, served='a', ref='a')]
    judgments = {'a': 'invalid'}
    audit = {'design_id': 'union-sampling', 'sample_kind': 'probability', 'complete': True,
             'frame': {'a': {'pi': .5, 'stratum': 'hit'}}, 'sample': {'a': 'valid'}}
    result = summarize(events, judgments, audit=audit, inference=False)
    assert result['totals']['valid_hits_low'] == 4.  # two exposures * (0 + (1-0)/.5)
    assert result['totals']['quality_delta_low'] == 0
    assert result['conservative']['Q'] == 2.
    assert result['diagnostics'] and result['status'] == 'INCOMPLETE'  # never clipped into feasibility


def test_no_audit_missing_labels_unknown_costs_and_challenge_are_not_rankable():
    events = [event(0), event(1)]
    judgments = {'s': 'valid', 'r': 'invalid'}
    assert summarize(events, judgments, inference=False)['status'] == 'INCOMPLETE'
    assert summarize(events, {}, inference=False)['reason'] == 'NOT_SCORED'
    unknown = summary(events, judgments, accounting_complete=False)
    assert unknown['T_extra'] is None and unknown['conservative']['S_valid'] is None
    with pytest.raises(ValueError, match='challenge'):
        summarize(events, judgments, audit={**census(judgments), 'sample_kind': 'challenge'}, inference=False)
    with pytest.raises(ValueError, match='NOT_SCORED'):
        summary(events, {'s': 'NOT_SCORED', 'r': 'valid'})


def test_non_census_requires_joint_design_replicates_and_positive_probability():
    events = [event(0), event(1)]
    judgments = {'s': 'valid', 'r': 'valid'}
    audit = census(judgments)
    audit['frame']['s']['pi'] = .5
    result = summarize(events, judgments, audit=audit, bootstrap_replicates=20)
    assert result['interval_status'] == 'MISSING_JOINT_AUDIT_REPLICATES' and result['status'] == 'INCOMPLETE'
    audit['frame']['s']['pi'] = 0
    with pytest.raises(ValueError, match='positive'):
        summarize(events, judgments, audit=audit, inference=False)


def test_joint_design_residual_weights_match_direct_hand_computation():
    events = [event(0), event(1)]
    judgments = {'s': 'invalid', 'r': 'valid'}
    audit = {'design_id': 'joint-fixture', 'sample_kind': 'probability', 'complete': True,
             'frame': {'s': {'pi': .5, 'stratum': 'hit'}, 'r': {'pi': 1, 'stratum': 'reference'}},
             'sample': {'s': 'valid', 'r': 'valid'}, 'replicate_design': 'fixture-registered',
             'replicates': [{'group_counts': {'g0': 1, 'g1': 1}, 'audit_weights': {'s': w, 'r': 1}}
                            for w in (0, .5, 1, 1.5)]}
    ci, status = paired_bootstrap(events, judgments, audit=audit, extra_tokens=0, replicates=4)
    assert status == 'COMPLETE'
    assert ci['Q'] == pytest.approx([.075, 2.925])  # corrected Q replicate values: 0,1,2,3


def registration(tmp_path, k=1):
    config = json.loads((Path(__file__).resolve().parents[1] / 'configs/attrsc_lmarena_paper_runtime_v1.json').read_text())
    for method, spec in config['methods'].items():
        spec['search_grid'] = {key: values[:1] for key, values in spec['search_grid'].items()}
        if k == 2:
            key = next(iter(spec['search_grid']))
            spec['search_grid'][key] = config['methods'][method]['search_grid'][key] * 1
            # Use the reference plus one valid alternate parameter.
            if 'cosine_threshold' in spec['parameters']:
                spec['search_grid'] = {'cosine_threshold': [.85, .9]}
            elif method == 'gencache':
                spec['search_grid'] = {'min_examples': [1, 4]}
            else:
                spec['search_grid'] = {'delta': [.01, .02]}
    source = type('Source', (), {'verification': {'dataset_manifest_sha256': 'fixture'},
                                 'order': lambda self, split, seed: [seed]})()
    return register(source, config, tmp_path / 'registration.json')


def candidates(reg, *, hits=1, risk=.01, delta=-.01, saving=-.1):
    return {method: {cid: {'method': method, 'config_id': cid, 'parameters': params,
                   'split': 'calibration', 'registration_id': reg['registration_id'],
                   'dataset_manifest_sha256': reg['dataset_manifest_sha256'], 'seeds': [142, 143, 144],
                   'summary': {'status': 'COMPLETE', 'audit_complete': True, 'accounting_complete': True,
                               'estimator': 'census_human', 'totals': {'H': hits},
                               'conservative': {'R_hit': risk, 'quality_delta': delta, 'S_valid': saving}}}
                    for cid, params in grid.items()} for method, grid in reg['configurations'].items()}


def test_grid_is_eight_times_twelve():
    config = json.loads((Path(__file__).resolve().parents[1] / 'configs/attrsc_lmarena_paper_runtime_v1.json').read_text())
    assert {m: len(v) for m, v in configurations(config).items()} == {m: 12 for m in config['methods']}


def test_three_epsilon_boundaries_zero_hit_negative_credit_and_incomplete_grid(tmp_path):
    reg = registration(tmp_path)
    assert all(p['status'] == 'SELECTED' for p in choose(reg, candidates(reg))['operating_points'])
    assert all(p['status'] == 'NO_CALIBRATION_FEASIBLE_POINT'
               for p in choose(reg, candidates(reg, hits=0))['operating_points'])
    absent = candidates(reg)
    absent.pop('attrsc')
    assert all(p['status'] == 'INCOMPLETE' for p in choose(reg, absent)['operating_points'] if p['method'] == 'attrsc')
    highrisk = choose(reg, candidates(reg, risk=.03))['operating_points']
    assert [p['status'] for p in highrisk if p['method'] == 'attrsc'] == [
        'NO_CALIBRATION_FEASIBLE_POINT', 'NO_CALIBRATION_FEASIBLE_POINT', 'SELECTED']
    assert all(p['status'] == 'NO_CALIBRATION_FEASIBLE_POINT'
               for p in choose(reg, candidates(reg, delta=-.01001))['operating_points'])


def test_selector_rejects_test_and_ties_by_configuration_id(tmp_path):
    reg = registration(tmp_path, k=2)
    records = candidates(reg)
    points = choose(reg, records)['operating_points']
    for point in points:
        assert point['config_id'] == min(reg['configurations'][point['method']])
    records['attrsc'][next(iter(records['attrsc']))]['split'] = 'test'
    with pytest.raises(ValueError, match='calibration'):
        choose(reg, records)


def test_test_failure_retains_frozen_point():
    point = {'status': 'SELECTED', 'epsilon': .02}
    value = {'status': 'COMPLETE', 'totals': {'H': 10}, 'conservative': {'R_hit': .03, 'quality_delta': 0}}
    assert status_for_test(value, point) == 'TEST_FAIL'
    value['conservative']['R_hit'] = .02
    assert status_for_test(value, point) == 'TEST_PASS'
