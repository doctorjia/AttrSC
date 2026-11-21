"""Preregistered grids and calibration-only operating points. Never use test to tune."""
from __future__ import annotations

from itertools import product
import math
from pathlib import Path

from benchmarks.lmarena_stream.checkpoint import atomic_json
from .adapters import METHODS
from .contracts import content_id

EPSILON = (.01, .02, .05)
AI_PROTOCOL = 'attrsc_lmarena_paper_ai_audit_v2'


def configurations(config):
    if 'calibration_budget' in config:
        from .calibration_budget import validate_budget
        validate_budget(config['calibration_budget'])
    if set(config['methods']) != set(METHODS) or config['protocol_id'] not in {'attrsc_lmarena_paper_v1', AI_PROTOCOL}:
        raise ValueError('paper protocol requires all seven baselines plus AttrSC')
    if config['protocol_id'] == AI_PROTOCOL:
        evaluation = config.get('evaluation', {})
        if evaluation.get('evaluation_reference') != 'ai_terra' or evaluation.get('audit_reference_kind') != 'ai_terra' \
                or evaluation.get('model') != 'gpt-6.1-terra' or evaluation.get('reasoning_effort') != 'high':
            raise ValueError('AI protocol must register the Terra evaluation reference/model/effort')
    selection = config['selection']
    if selection['epsilon'] != list(EPSILON) or selection['quality_delta_min'] != -.01 \
            or selection['calibration_seeds'] != [142, 143, 144] or selection['test_seeds'] != [42, 43, 44]:
        raise ValueError('risk/quality/seed protocol changed')
    result = {}
    for method, specification in config['methods'].items():
        grid = specification['search_grid']
        keys = sorted(grid)
        candidates = [{**specification['parameters'], **dict(zip(keys, point))}
                      for point in product(*(grid[k] for k in keys))]
        ids = [content_id(p)[:12] for p in candidates]
        if len(set(ids)) != len(ids) or not 0 < len(candidates) <= min(20, selection['max_configs_per_method']):
            raise ValueError('duplicate candidates or search budget exceeded')
        result[method] = dict(zip(ids, candidates))
    if len({len(v) for v in result.values()}) != 1:
        raise ValueError('every method requires the same registered search opportunity')
    return result


def register(source, config, output):
    from .runtime import implementation_identity
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    body = {'schema_version': 1, 'protocol_id': config['protocol_id'], 'config': config,
            'implementation_sha256': implementation_identity(),
            'configurations': configurations(config), 'dataset_manifest_sha256': source.verification['dataset_manifest_sha256'],
            'orders': {f'{split}:{seed}': content_id(source.order(split, seed)) for split, seeds in
                       [('calibration', [142, 143, 144]), ('test', [42, 43, 44])] for seed in seeds}}
    body['registration_id'] = content_id(body)
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, body)
    return body


def validate_registration(registration):
    body = {k: v for k, v in registration.items() if k != 'registration_id'}
    if content_id(body) != registration['registration_id'] or configurations(body['config']) != body['configurations']:
        raise ValueError('registration changed')


def choose(registration, candidates):
    """Candidates are verified pooled calibration analyses indexed by method/config.

    An incomplete grid does not establish infeasibility. A winner is frozen only
    after all planned candidates for that method have complete audit and billing.
    """
    validate_registration(registration)
    points = []
    analysis_ids = []
    for method, grid in registration['configurations'].items():
        complete = True
        eligible = []
        for cid, parameters in grid.items():
            record = candidates.get(method, {}).get(cid)
            if record is None:
                complete = False
                continue
            if record.get('split') != 'calibration' or record.get('registration_id') != registration['registration_id'] \
                    or record.get('dataset_manifest_sha256') != registration['dataset_manifest_sha256'] \
                    or record.get('method') != method or record.get('config_id') != cid \
                    or record.get('parameters') != parameters or record.get('seeds') != [142, 143, 144]:
                raise ValueError('selector accepts matching calibration analyses only')
            analysis_ids.append(content_id(record))
            summary = record['summary']
            if registration['protocol_id'] == AI_PROTOCOL and (summary.get('evaluation_reference') != 'ai_terra'
                    or summary.get('audit_reference_kind') != 'ai_terra'
                    or summary.get('estimator') not in {'census_ai_terra', 'qwen_plus_probability_terra_difference'}
                    or summary.get('audit_validation', {}).get('status') != 'VERIFIED'):
                raise ValueError('AI selection requires verified Terra-reference analyses')
            if summary['status'] != 'COMPLETE' or not summary.get('audit_complete') \
                    or not summary.get('accounting_complete') or summary.get('estimator') == 'model_only':
                complete = False
                continue
            if summary['totals']['H'] > 0:
                value = summary['conservative']
                if any(value.get(k) is None or not math.isfinite(value[k]) for k in
                       ('R_hit', 'quality_delta', 'S_valid')) or not 0 <= value['R_hit'] <= 1:
                    complete = False
                    continue
                eligible.append((cid, parameters, summary, record.get('runtime_environment_id')))
        for epsilon in EPSILON:
            feasible = [item for item in eligible if item[2]['conservative']['R_hit'] <= epsilon
                        and item[2]['conservative']['quality_delta'] >= -.01]
            feasible.sort(key=lambda item: (-item[2]['conservative']['S_valid'],
                                            item[2]['conservative']['R_hit'], item[0]))
            selected = feasible[0] if complete and feasible else None
            points.append({'method': method, 'epsilon': epsilon,
                           'status': 'SELECTED' if selected else 'NO_CALIBRATION_FEASIBLE_POINT' if complete else 'INCOMPLETE',
                           'config_id': selected[0] if selected else None,
                           'parameters': selected[1] if selected else None,
                           'runtime_environment_id': selected[3] if selected else None,
                           'calibration_summary': selected[2] if selected else None})
    body = {'schema_version': 1, 'protocol_id': registration['protocol_id'],
            'registration_id': registration['registration_id'],
            'dataset_manifest_sha256': registration['dataset_manifest_sha256'],
            'calibration_analysis_sha256': sorted(analysis_ids), 'operating_points': points,
            'selection_rule': registration['config']['selection'], 'transferred_state': None}
    body['frozen_points_id'] = content_id(body)
    return body


def validate_points(points, registration):
    validate_registration(registration)
    body = {k: v for k, v in points.items() if k != 'frozen_points_id'}
    if content_id(body) != points['frozen_points_id'] or points['registration_id'] != registration['registration_id'] \
            or points['dataset_manifest_sha256'] != registration['dataset_manifest_sha256']:
        raise ValueError('frozen operating points changed or belong to different data')


def test_status(summary, point):
    if point['status'] != 'SELECTED':
        return point['status']
    if summary.get('status') != 'COMPLETE':
        return 'INCOMPLETE'
    if summary['totals']['H'] == 0:
        return 'ZERO_HIT'
    value = summary['conservative']
    return 'TEST_PASS' if value['R_hit'] <= point['epsilon'] and value['quality_delta'] >= -.01 else 'TEST_FAIL'


def write_points(path, points):
    path = Path(path)
    if path.exists():
        raise FileExistsError('frozen points are immutable; use a new registration/version')
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, points)
