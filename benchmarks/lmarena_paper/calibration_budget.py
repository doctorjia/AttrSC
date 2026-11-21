"""One calibration-only NN step allowance shared by the eight registered methods.

An optimizer step is not a request, a Bayesian fit, or an API call. Methods
without native neural training consume zero of this allowance. Other physical
costs remain in the existing accounting journals.
"""
from __future__ import annotations

from copy import deepcopy

METHODS = ('gptcache', 'filtered_gptcache', 'gencache', 'cortex', 'krites',
           'vcache', 'mvr_cache_online', 'attrsc')


def default_budget():
    return {
        'schema_version': 1,
        'methods': list(METHODS),
        'unit': 'native_nn_optimizer_step',
        'max_optimizer_steps_per_update': 128,
        'max_optimizer_steps_per_trajectory': 4096,
        'wall_time_limit_seconds': None,
        'resources': {
            'concurrent_trajectories': 1,
            'cpu_vcpus': 8,
            'gpu_count': 1,
            'gpu_model': 'Tesla V100',
            'gpu_memory_gib': 32,
            'host_ram_gib_approx': 38,
            'numerical_threads': 1,
            'local_model_services_in_scope': True,
        },
    }


def validate_budget(budget):
    expected = default_budget()
    if not isinstance(budget, dict) or set(budget) != set(expected):
        raise ValueError('calibration budget must use the shared eight-method schema')
    if (type(budget['schema_version']) is not int or budget['schema_version'] != 1 or budget['unit'] != expected['unit']
            or budget['methods'] != list(METHODS) or budget['wall_time_limit_seconds'] is not None):
        raise ValueError('calibration budget requires all eight methods, NN optimizer steps, and no time limit')
    for key in ('max_optimizer_steps_per_update', 'max_optimizer_steps_per_trajectory'):
        if type(budget[key]) is not int or budget[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if budget['max_optimizer_steps_per_update'] > budget['max_optimizer_steps_per_trajectory']:
        raise ValueError('update allowance exceeds trajectory allowance')
    if (budget['resources'] != expected['resources']
            or any(type(budget['resources'][k]) is not type(v) for k, v in expected['resources'].items())):
        raise ValueError('all calibration methods must use the registered common resource pool')
    return budget


def apply_training_budget(training, method, split, budget):
    """Return effective options without changing the registered test training."""
    if budget is not None:
        validate_budget(budget)
    result = deepcopy(training)
    if budget is None or split != 'calibration' or method != 'mvr_cache_online':
        return result
    result = result or {}
    for key in ('max_optimizer_steps_per_update', 'max_optimizer_steps_per_trajectory'):
        result[key] = budget[key]
    return result


def resolve_training(config, method, split):
    return apply_training_budget(config['methods'][method].get('training'), method, split,
                                 config.get('calibration_budget'))
