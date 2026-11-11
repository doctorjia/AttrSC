"""Unregistered, deterministic bounds for additive fixed-frame audit targets.

This is an auxiliary inference draft, NOT a confidence interval, formal audit
registration, or replacement for the registered source/design bootstrap. It
uses no Qwen labels to assert the values of unaudited Terra tasks. No policy,
frozen runtime, or experiment selection rule imports this module.
"""
from collections import defaultdict
import math


def task_coefficients(terms):
    """Aggregate signed event exposures by immutable task ID, retaining reuse."""
    grouped = defaultdict(list)
    for task_id, weight in terms:
        if not isinstance(task_id,str) or not task_id or isinstance(weight,bool) \
                or not isinstance(weight,(int,float)) or not math.isfinite(weight):
            raise ValueError('finite event coefficient and immutable task ID required')
        grouped[task_id].append(weight)
    return {task_id:value for task_id,values in grouped.items()
            if (value:=math.fsum(values)) != 0}


def fixed_frame_bounds(terms, reviewed, *, constant=0., denominator=1.):
    """Sharp extrema of (constant + sum(c_t * satisfaction_t))/denominator.

    V -> 1, I -> 0, U -> [0,1]. Unreviewed tasks also have [0,1], but their
    execution status stays NOT_SCORED. Each task has one common value across
    its signed exposures. These bounds identify the fixed additive target;
    they do not cover unsampled source populations or common AI mistakes.
    """
    if isinstance(denominator,bool) or not math.isfinite(denominator) or denominator<=0 \
            or isinstance(constant,bool) or not math.isfinite(constant):
        raise ValueError('positive finite denominator and finite constant required')
    coefficients = task_coefficients(terms)
    low, high = [constant], [constant]
    unknown, unresolved = [], []
    for task_id, coefficient in coefficients.items():
        if task_id not in reviewed:
            lower, upper = 0.,1.
            unknown.append(task_id)
        else:
            verdict = reviewed[task_id]
            if isinstance(verdict,dict): verdict=verdict['verdict']
            if verdict not in {'valid','invalid','unresolved'}:
                raise ValueError('NOT_SCORED cannot be supplied as a completed judgment')
            if verdict=='unresolved':
                lower, upper = 0.,1.
                unresolved.append(task_id)
            else:
                lower=upper=float(verdict=='valid')
        low.append(coefficient*(lower if coefficient>=0 else upper))
        high.append(coefficient*(upper if coefficient>=0 else lower))
    return {'status':'DRAFT_DETERMINISTIC_FIXED_FRAME_BOUND_NOT_CONFIDENCE_INTERVAL',
        'lower':math.fsum(low)/denominator,'upper':math.fsum(high)/denominator,
        'influential_unique_tasks':len(coefficients),
        'NOT_SCORED_tasks':sorted(unknown),'unresolved_reviewed_tasks':sorted(unresolved),
        'formal_rule_changed':False,'source_population_coverage_claim':False}
