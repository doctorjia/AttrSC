"""Pooled validity metrics, probability-audit difference correction and paired intervals.

All totals refer to recorded events. Deduplicating judge/human tasks does not
deduplicate exposures, token denominators, or repeated orders.
"""
from __future__ import annotations

from collections import Counter
import math

import numpy as np

from .contracts import VERDICTS, paired_quality_bounds

BOUNDS = {'valid': (1., 1.), 'invalid': (0., 0.), 'unresolved': (0., 1.)}
METRICS = ('HR', 'R_hit', 'WRP', 'VHR', 'Q', 'Q0', 'quality_delta', 'S_valid', 'S_gross', 'S_cons')


def _verdict(value):
    verdict = value.get('verdict') if isinstance(value, dict) else value
    if verdict not in VERDICTS:
        raise ValueError('missing judgment or NOT_SCORED; never convert to unresolved')
    return verdict


def validate_audit(task_ids, audit):
    """Frame contains true task-union inclusion probabilities, including unsampled tasks."""
    if audit is None:
        return False
    if audit.get('audit_reference_kind') == 'ai_terra':
        from .ai_audit import VerifiedTerraAudit
        if not isinstance(audit, VerifiedTerraAudit) or audit.get('validation', {}).get('status') != 'VERIFIED':
            raise ValueError('Terra source requires verified raw A/B/C evidence; complete=true is insufficient')
    if audit.get('sample_kind') != 'probability' or not audit.get('design_id'):
        raise ValueError('challenge samples cannot estimate population totals')
    frame, sample = audit['frame'], audit['sample']
    if not task_ids <= set(frame) or not set(sample) <= set(frame):
        raise ValueError('audit frame/sample coverage mismatch')
    for tid, row in frame.items():
        pi = row['pi']
        if isinstance(pi, bool) or not math.isfinite(pi) or not 0 < pi <= 1 or not row.get('stratum'):
            raise ValueError('every task needs positive union probability and stratum')
        if tid in sample:
            _verdict(sample[tid])
        elif pi == 1:
            raise ValueError('missing census task')
    return audit.get('complete') is True


def _corrected_bounds(task, judgments, audit, weights=None):
    lo, hi = BOUNDS[_verdict(judgments[task])]
    if audit and task in audit['sample']:
        hlo, hhi = BOUNDS[_verdict(audit['sample'][task])]
        weight = (weights.get(task, 0.) if weights is not None else 1.) / audit['frame'][task]['pi']
        lo += (hlo - lo) * weight
        hi += (hhi - hi) * weight
    return lo, hi


def additive_totals(events, judgments, *, audit=None, group_counts=None, audit_weights=None):
    totals = Counter()
    for e in events:
        weight = group_counts.get(e['source_group_id'], 0) if group_counts is not None else 1
        if not weight:
            continue
        if e['kind'] not in {'hit', 'miss'} or type(e['baseline_tokens']) is not int or e['baseline_tokens'] <= 0:
            raise ValueError('invalid event decision/token denominator')
        served, reference = e['served_task_id'], e['reference_task_id']
        sv, rv = _verdict(judgments[served]), _verdict(judgments[reference])
        paired_quality_bounds(served, reference, sv, rv)  # also checks shared task consistency
        slo, shi = _corrected_bounds(served, judgments, audit, audit_weights)
        rlo, rhi = _corrected_bounds(reference, judgments, audit, audit_weights)
        hit, b = int(e['kind'] == 'hit'), e['baseline_tokens']
        delta = (0., 0.) if served == reference else (slo - rhi, shi - rlo)
        values = {'N': 1, 'H': hit, 'B': b, 'gross_credit': hit * b, 'T_gen': (1 - hit) * b,
                  'W_low': hit * (1 - shi), 'W_high': hit * (1 - slo),
                  'valid_hits_low': hit * slo, 'valid_hits_high': hit * shi,
                  'valid_credit_low': hit * b * slo, 'valid_credit_high': hit * b * shi,
                  'satisfied_low': slo, 'satisfied_high': shi, 'reference_low': rlo, 'reference_high': rhi,
                  'quality_delta_low': delta[0], 'quality_delta_high': delta[1]}
        for key, value in values.items():
            totals[key] += weight * value
    return dict(totals)


def ratios(totals, extra_tokens):
    if not totals or totals['N'] <= 0 or totals['B'] <= 0:
        raise ValueError('empty population or invalid denominator')
    n, h, b = totals['N'], totals['H'], totals['B']
    low, high = {}, {}
    for name, side in (('low', low), ('high', high)):
        side.update(HR=h / n, R_hit=totals['W_' + name] / h if h else None,
                    WRP=totals['W_' + name] / n, VHR=totals['valid_hits_' + name] / n,
                    Q=totals['satisfied_' + name] / n, Q0=totals['reference_' + name] / n,
                    quality_delta=totals['quality_delta_' + name] / n,
                    S_valid=(totals['valid_credit_' + name] - extra_tokens) / b if extra_tokens is not None else None,
                    S_gross=totals['gross_credit'] / b,
                    S_cons=1 - (totals['T_gen'] + extra_tokens) / b if extra_tokens is not None else None)
    conservative = {**low, 'R_hit': high['R_hit'], 'WRP': high['WRP']}
    return {'conservative': conservative, 'optimistic': {**high, 'R_hit': low['R_hit'], 'WRP': low['WRP']},
            'unresolved_bounds': {key: [low[key], high[key]] for key in METRICS}}


def summarize(events, judgments, *, audit=None, extra_tokens=None, accounting_complete=True,
              trajectory_complete=True, bootstrap_replicates=2000, bootstrap_seed=20261105,
              inference=True, order_extra_tokens=None):
    events = [{**e, 'extra_tokens': sum(c.get('input_tokens', 0) + c.get('output_tokens', 0)
                for c in e.get('costs', []))} for e in events]
    ids = [e['event_id'] for e in events]
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate event exposure')
    tasks = {e[k] for e in events for k in ('served_task_id', 'reference_task_id')}
    if not tasks <= set(judgments):
        return {'status': 'INCOMPLETE', 'reason': 'NOT_SCORED', 'missing_tasks': len(tasks - set(judgments))}
    audit_complete = validate_audit(tasks, audit)
    measured = sum(c.get('input_tokens', 0) + c.get('output_tokens', 0) for e in events for c in e.get('costs', []))
    if extra_tokens is None and accounting_complete:
        extra_tokens = measured
    if extra_tokens is not None and (not math.isfinite(extra_tokens) or extra_tokens < measured):
        raise ValueError('physical token total cannot omit committed event usage')
    if not accounting_complete:
        extra_tokens = None
    totals = additive_totals(events, judgments, audit=audit)
    model_totals = additive_totals(events, judgments)
    estimates = ratios(totals, extra_tokens)
    census = audit_complete and all(audit['frame'][tid]['pi'] == 1 for tid in tasks)
    ci, interval_status = None, 'NOT_REQUESTED'
    if inference:
        ci, interval_status = paired_bootstrap(events, judgments, audit=audit, extra_tokens=extra_tokens,
                    replicates=bootstrap_replicates, seed=bootstrap_seed)
    diagnostics = []
    # Preserve out-of-range difference estimators. Do not clip into feasibility.
    for metric in ('R_hit', 'Q', 'Q0', 'VHR', 'WRP'):
        for side in ('conservative', 'optimistic'):
            value = estimates[side][metric]
            if value is not None and not 0 <= value <= 1:
                diagnostics.append(f'OUT_OF_RANGE:{side}:{metric}')
    ai = bool(audit and audit.get('audit_reference_kind') == 'ai_terra')
    result = {'status': 'COMPLETE' if trajectory_complete and accounting_complete and audit_complete
              and (not inference or interval_status == 'COMPLETE') and not diagnostics else 'INCOMPLETE',
              'totals': totals, **estimates, 'T_extra': extra_tokens, 'audit_complete': audit_complete,
              'model_totals': model_totals,
              'audit_residual_totals': {key: totals[key] - model_totals[key] for key in totals},
              'accounting_complete': accounting_complete, 'trajectory_complete': trajectory_complete,
              'estimator': ('census_ai_terra' if census else 'qwen_plus_probability_terra_difference') if ai else
                           'census_human' if census else 'judge_plus_probability_audit_difference' if audit else 'model_only',
              'evaluation_reference': 'ai_terra' if ai else None,
              'audit_reference_kind': 'ai_terra' if ai else None,
              'audit_validation': audit.get('validation') if ai else None,
              'ci95': ci, 'interval_status': interval_status, 'diagnostics': diagnostics,
              'bootstrap_seed': bootstrap_seed, 'bootstrap_replicates': bootstrap_replicates,
              'task_count': len(tasks), 'unresolved_model_tasks': sum(_verdict(judgments[t]) == 'unresolved' for t in tasks)}
    # Seed-specific numbers remain descriptive; eligibility uses pooled totals above.
    seeds = sorted({e['seed'] for e in events if 'seed' in e})
    result['per_order'] = {str(s): ratios(additive_totals([e for e in events if e.get('seed') == s],
                                  judgments, audit=audit), (order_extra_tokens or {}).get(str(s),
                                  sum(e['extra_tokens'] for e in events if e.get('seed') == s))
                                  if accounting_complete else None) for s in seeds}
    return result


def paired_bootstrap(events, judgments, *, audit, extra_tokens, replicates=2000, seed=20261105):
    """Shared source-group draws for all methods/orders. Never rerun policies.

    A noncensus audit requires registered joint source/design replicate weights;
    pretending an ordinary cluster bootstrap covers audit sampling is rejected.
    Each replicate has group_counts and task audit_weights (multipliers of 1/pi).
    The same file and RNG seed must be used for every paired method comparison.
    """
    if type(replicates) is not int or replicates < 2:
        raise ValueError('at least two bootstrap replicates required')
    groups = sorted({e['source_group_id'] for e in events})
    if len(groups) < 2:
        return None, 'INSUFFICIENT_SOURCE_GROUPS'
    tasks = {e[k] for e in events for k in ('served_task_id', 'reference_task_id')}
    if not validate_audit(tasks, audit) or extra_tokens is None:
        return None, 'INCOMPLETE_AUDIT_OR_ACCOUNTING'
    census = all(audit['frame'][t]['pi'] == 1 for t in tasks)
    designs = audit.get('replicates')
    if not census and (not audit.get('replicate_design') or not designs or len(designs) != replicates):
        return None, 'MISSING_JOINT_AUDIT_REPLICATES'
    rng = np.random.Generator(np.random.PCG64(seed))
    values = {k: [] for k in METRICS}
    # Event-level extra charges are resampled with their source group; preparation
    # and physical costs after rolled-back events remain fixed deployment overhead.
    event_extra = sum(e.get('extra_tokens', 0) for e in events)
    fixed_extra = extra_tokens - event_extra
    grouped = {g: [] for g in groups}
    for event in events:
        grouped[event['source_group_id']].append(event)
    names = list(additive_totals(events[:1], judgments, audit=audit))
    group_index = {g: i for i, g in enumerate(groups)}
    group_totals = [additive_totals(grouped[g], judgments, audit=audit if census else None) for g in groups]
    matrix = np.array([[total.get(k, 0) for k in names] for total in group_totals])
    extra_by_group = np.array([sum(e.get('extra_tokens', 0) for e in grouped[g]) for g in groups])
    residuals = {}
    if not census:
        audited_tasks = set(audit['sample'])
        for event in events:
            base = additive_totals([event], judgments)
            for tid in {event['served_task_id'], event['reference_task_id']} & audited_tasks:
                single = {**audit, 'sample': {tid: audit['sample'][tid]}}
                corrected = additive_totals([event], judgments, audit=single)
                key = (group_index[event['source_group_id']], tid)
                residuals.setdefault(key, np.zeros(len(names)))[:] += [corrected[k] - base[k] for k in names]
        residual_groups = np.array([key[0] for key in residuals], dtype=int)
        residual_tasks = [key[1] for key in residuals]
        residual_matrix = np.array(list(residuals.values())).reshape(-1, len(names))
    for index in range(replicates):
        count_array = np.bincount(rng.integers(len(groups), size=len(groups)), minlength=len(groups))
        if not census:
            design = designs[index]
            counts, weights = design['group_counts'], design['audit_weights']
            if set(counts) - set(groups) or any(type(v) is not int or v < 0 for v in counts.values()) \
                    or sum(counts.values()) != len(groups) or not set(audit['sample']) <= set(weights) \
                    or any(not math.isfinite(w) or w < 0 for w in weights.values()):
                raise ValueError('invalid joint source/audit replicate weights')
            count_array = np.array([counts.get(g, 0) for g in groups])
        total_array = count_array @ matrix
        if not census and residuals:
            total_array += (count_array[residual_groups] * np.array([weights[t] for t in residual_tasks])) @ residual_matrix
        total = dict(zip(names, total_array))
        extra = fixed_extra + count_array @ extra_by_group
        result = ratios(total, extra)['conservative']
        for key, value in result.items():
            if value is not None:
                values[key].append(value)
    ci = {k: np.quantile(v, [.025, .975]).tolist() if len(v) == replicates else None for k, v in values.items()}
    return ci, 'COMPLETE'
