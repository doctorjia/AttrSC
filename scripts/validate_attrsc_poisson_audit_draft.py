#!/usr/bin/env python3
"""Synthetic validation of a DRAFT independent-Poisson task audit; no model calls.

This is not a registered formal design, quota, label source or experiment result.
It cannot be applied to the fixed-size overlapping SRS used by the old pilot.
"""
import argparse
import itertools
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.lmarena_paper.contracts import content_id
from benchmarks.lmarena_stream.checkpoint import atomic_json


def validate(seed=20261106, populations=4000, groups=300, tasks_per_group=6):
    rng = np.random.default_rng(seed)
    # Exact conditional design check, including overlapping Bernoulli strata.
    primary = np.array([0., 1., 0.])
    actual = np.array([1., 0., 1.])
    pi = 1 - (1 - np.array([.2, .4, .3])) * (1 - np.array([.1, .2, 0.]))
    estimates, probabilities = [], []
    for bits in itertools.product((0, 1), repeat=3):
        selected = np.array(bits)
        probabilities.append(np.prod(np.where(selected, pi, 1 - pi)))
        estimates.append(primary.sum() + (selected / pi * (actual - primary)).sum())
    expected = np.dot(probabilities, estimates)
    variance = np.dot(probabilities, (np.array(estimates) - expected)**2)
    exact_var = np.sum((1 - pi) / pi * (actual - primary)**2)
    assert abs(expected - actual.sum()) < 1e-12 and abs(variance - exact_var) < 1e-12

    # Latent source-level errors induce strong within-source correlation; each
    # unique task appears in several event exposures, retaining that dependence.
    shape = (populations, groups, tasks_per_group)
    theta = rng.beta(1, 9, (populations, groups, 1))
    terra = rng.random(shape) < theta
    qwen = np.where(terra, rng.random(shape) < .4, rng.random(shape) < .05)
    exposures = rng.integers(1, 4, shape) * (rng.poisson(4, (populations, groups, 1)) + 1)
    p1 = np.where(qwen, .55, .18)
    p2 = np.where(rng.random(shape) < .35, .22, 0.)
    union_pi = 1 - (1 - p1) * (1 - p2)
    selected = (rng.random(shape) < p1) | (rng.random(shape) < p2)
    residual = terra.astype(float) - qwen.astype(float)
    true_g = (exposures * terra).sum(axis=2)
    base_g = (exposures * qwen).sum(axis=2)
    denominator_g = exposures.sum(axis=2)
    u_g = base_g + (exposures * selected / union_pi * residual).sum(axis=2)
    ratio = u_g.sum(axis=1) / denominator_g.sum(axis=1)
    influence = u_g - ratio[:, None] * denominator_g
    variance_hat = influence.var(axis=1, ddof=1) / groups / denominator_g.mean(axis=1)**2
    coverage = np.mean(np.abs(ratio - .1) <= 1.96 * np.sqrt(variance_hat))
    empirical_var = ratio.var(ddof=1)

    # Actual 2,000 source/observed-audit-cluster bootstrap weights. The task
    # multiplier is 1; source counts jointly resample all phase-I data AND the
    # realized, independent phase-II audit indicators within each source.
    bootstrap_cover, bootstrap_variances = [], []
    for index in range(128):
        counts = rng.multinomial(groups, np.full(groups, 1 / groups), size=2000)
        estimates = (counts @ u_g[index]) / (counts @ denominator_g[index])
        lo, hi = np.quantile(estimates, [.025, .975])
        bootstrap_cover.append(lo <= .1 <= hi)
        bootstrap_variances.append(estimates.var(ddof=1))
    # Census and zero-residual limits must reduce exactly to source bootstrap.
    census_u = base_g[:5] + (exposures[:5] * residual[:5]).sum(axis=2)
    assert np.array_equal(census_u, true_g[:5])
    no_residual_u = (exposures[:5] * terra[:5]).sum(axis=2)
    assert np.array_equal(no_residual_u, true_g[:5])

    return {'status': 'DRAFT_SYNTHETIC_VALIDATION_NOT_FORMAL_REGISTRATION',
        'seed': seed, 'populations': populations, 'source_groups_per_population': groups,
        'unique_tasks_per_group': tasks_per_group, 'true_superpopulation_ratio': .1,
        'exact_conditional_HT': {'expected_total': float(expected), 'true_total': float(actual.sum()),
                                'enumerated_variance': float(variance), 'analytic_variance': float(exact_var)},
        'monte_carlo': {'mean_estimate': float(ratio.mean()), 'empirical_variance': float(empirical_var),
            'mean_variance_estimate': float(variance_hat.mean()),
            'variance_ratio': float(variance_hat.mean() / empirical_var), 'normal_95_coverage': float(coverage),
            'source_bootstrap_replicates': 2000, 'bootstrap_populations': 128,
            'bootstrap_95_coverage': float(np.mean(bootstrap_cover)),
            'bootstrap_mean_variance': float(np.mean(bootstrap_variances))},
        'required_conditions': [
            'every unique request-context-answer task belongs to exactly one frozen source group; verify the complete formal frame',
            'independent Bernoulli draws for every task/stratum; union inclusion 1-product(1-p_s); no fixed-size-SRS draws',
            'all cross-method/config/order task reuse stays inside its source group; all event multiplicities retained',
            'common source-group draws for every method/order; fixed recorded AI labels; no policy reruns',
            'register this augmented-source-cluster joint design, quotas/probabilities and hard budgets before using it',
            'budget/precision shortfall remains INCOMPLETE; never truncate an inconvenient realized sample'],
        'argument': {'group_estimator': 'U_g = X_g + sum_{t in g} I_t*r_t/pi_t; D_g known full-group denominator',
            'conditional_mean': 'E_audit(U_g | complete frame) = Y_g',
            'cross_group_audit_covariance': '0 only under independent Poisson task inclusion and unique task source ownership',
            'joint_covariance': 'under exchangeable independent source units, Cov(U_g) = Cov(Y_g) + E[Cov_audit(U_g|frame)]',
            'replicates': 'multinomial source counts resample observed (phase-I fields, audit indicators, observed labels) clusters jointly; audit_weights=1',
            'scope': 'conditional frozen-trace source/audit variability; no common AI error, model drift or counterfactual policy rerun uncertainty'},
        'limitations': ['synthetic validation and stated assumptions are not a general proof for arbitrary audit designs',
            'do not apply these weights to the existing fixed-size overlapping-SRS pilot',
            'finite-sample sparse HIT domains and unresolved bounds need separate checks; quotas remain unset',
            'formal task frame and formal labels do not yet exist; no formal acceptance or operating-point claim'],
        'method_changes': False, 'formal_registration_created': False, 'model_calls': 0}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = validate()
    result['validation_id'] = content_id(result)
    atomic_json(args.output, result)
    print(json.dumps({k: result[k] for k in ('status', 'exact_conditional_HT', 'monte_carlo', 'validation_id')}, indent=2))


if __name__ == '__main__':
    main()
