"""Main-table rows and the shared-Qwen view. All 24 method/target slots survive."""
from .selection import test_status, validate_points


def main_rows(registration, points, analyses):
    validate_points(points, registration)
    rows, baselines = [], []
    for point in points['operating_points']:
        record = analyses.get(point['method'], {}).get(point['config_id'])
        if record and (record['split'] != 'test' or record['registration_id'] != registration['registration_id']
                       or record.get('frozen_points_id') != points['frozen_points_id']
                       or record.get('runtime_environment_id') != point.get('runtime_environment_id')
                       or record['parameters'] != point['parameters']):
            raise ValueError('main table requires held-out test of exactly the frozen operating point')
        summary = record['summary'] if record else {'status': 'INCOMPLETE'}
        status = test_status(summary, point)
        totals, estimates = summary.get('totals', {}), summary.get('conservative', {})
        failures = []
        if status == 'TEST_FAIL':
            if estimates['R_hit'] > point['epsilon']:
                failures.append('hit_risk')
            if estimates['quality_delta'] < -.01:
                failures.append('quality_delta')
        row = {'method': point['method'], 'epsilon': point['epsilon'], 'config_id': point['config_id'],
               'representation': registration['config']['methods'][point['method']]['representation'],
               'status': status, 'failure_reasons': ','.join(failures), 'rank': None,
               'N': totals.get('N'), 'H': totals.get('H'), 'B': totals.get('B'), 'T_extra': summary.get('T_extra'),
               **{m: estimates.get(m) for m in ('HR', 'R_hit', 'WRP', 'VHR', 'Q', 'Q0', 'quality_delta',
                                               'S_valid', 'S_gross', 'S_cons')}}
        rows.append(row)
        if summary.get('status') == 'COMPLETE':
            baselines.append({'N': totals['N'], 'B': totals['B'], 'Q0': estimates['Q0'],
                              'Q0_bounds': summary['unresolved_bounds']['Q0']})
    if baselines and any(b != baselines[0] for b in baselines):
        raise ValueError('methods disagree on common no-cache population/quality; reconcile shared audit first')
    baseline = baselines[0] if baselines else {}
    no_cache = {k: None for k in rows[0]}
    no_cache.update(method='no_cache', representation='common_reference', status='COMPLETE' if baseline else 'INCOMPLETE',
                    N=baseline.get('N'), B=baseline.get('B'), Q0=baseline.get('Q0'), Q=baseline.get('Q0'))
    if baseline:
        no_cache.update(H=0, T_extra=0, HR=0, WRP=0, VHR=0, quality_delta=0, S_valid=0, S_gross=0, S_cons=0)
    for epsilon in (.01, .02, .05):
        ranked = sorted([r for r in rows if r['epsilon'] == epsilon and r['status'] == 'TEST_PASS'],
                        key=lambda r: (-r['S_valid'], r['R_hit'], r['method']))
        for rank, row in enumerate(ranked, 1):
            row['rank'] = rank
    return [no_cache, *rows]
