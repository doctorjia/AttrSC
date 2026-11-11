"""Read-only baseline measurements; never an acceleration or deadline acceptance.

Event phase timers overlap: online_seconds includes lookup and update, while
audit_hash_seconds is outside it. Cost categories are another view of that same
work, and physical embedding receipts may include unsuccessful/uncommitted work.
Do not add these views together to obtain wall time.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import math
from pathlib import Path


PHASES = ('lookup_seconds', 'audit_hash_seconds', 'update_seconds', 'online_seconds')
COST_FIELDS = ('calls', 'seconds', 'gpu_seconds', 'optimizer_steps', 'input_tokens', 'output_tokens')
WINDOWS = ((0, 1000), (1000, 2000), (2000, 4000), (4000, None))


def _number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def _object(path, issues, *, optional=False):
    if optional and not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(value, dict):
            raise ValueError('expected an object')
        return value
    except (OSError, ValueError) as exc:
        issues.append(f'{path.name}: {type(exc).__name__}')
        return {}


def _jsonl(path, issues):
    """Only LF-terminated records count; preserve any corrupt or torn tail."""
    rows, offsets = [], []
    if not path.exists():
        issues.append(f'{path.name}: missing')
        return rows, offsets
    with path.open('rb') as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.endswith(b'\n'):
                issues.append(f'{path.name}: truncated final line {line_number}')
                break
            try:
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError('expected an object')
            except (ValueError, UnicodeDecodeError):
                issues.append(f'{path.name}: invalid record {line_number}')
                break
            rows.append(value)
            offsets.append(handle.tell())
    return rows, offsets


def _checkpoint(directory, binding, issues):
    """Read commit metadata without decoding tensors or importing policy code.

This validates the state metadata hash, not the arrays payload. Full checkpoint
recovery remains a separate engineering check.
"""
    pointer = directory / 'checkpoints/current.json'
    if not pointer.exists():
        return None
    try:
        name = json.loads(pointer.read_text())['generation']
        if not isinstance(name, str) or Path(name).name != name or not name.startswith('generation-'):
            raise ValueError('invalid generation')
        generation = pointer.parent / name
        manifest = json.loads((generation / 'manifest.json').read_text())
        state_path = generation / 'state.json'
        record = manifest['files']['state.json']
        if manifest['binding'] != binding or state_path.stat().st_size != record['bytes'] \
                or _sha256(state_path) != record['sha256']:
            raise ValueError('checkpoint state metadata mismatch')
        state = json.loads(state_path.read_text())
        values = dict(state['items'])
        cursor, size = dict(values['engine']['items'])['cursor'], values['trace_bytes']
        if type(cursor) is not int or cursor < 0 or type(size) is not int or size < 0:
            raise ValueError('invalid cursor/trace size')
        return cursor, size
    except (OSError, ValueError, KeyError, TypeError):
        issues.append('checkpoint: invalid commit metadata')
        return None


def _cost_totals(records, issues):
    totals = {}
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get('category'), str):
            issues.append('costs: invalid category record')
            continue
        bucket = totals.setdefault(record['category'], {**dict.fromkeys(COST_FIELDS, 0), 'records': 0})
        bucket['records'] += 1
        for key in COST_FIELDS:
            value = record.get(key)
            if not _number(value):
                issues.append(f'costs: invalid or missing {key}')
            else:
                bucket[key] += value
    return totals


def summarize_run(run_dir, *, observed_wall_seconds, expected_requests):
    """Summarize one run without changing it or invoking a model.

observed_wall_seconds must include all measured attempts/resumes for this run.
It may be None if the supervisor cannot establish that coverage. Only committed
events contribute to segments; trace_events also exposes a pending trace suffix.
"""
    if type(expected_requests) is not int or expected_requests <= 0:
        raise ValueError('expected_requests must be a positive integer')
    if observed_wall_seconds is not None and (not _number(observed_wall_seconds) or observed_wall_seconds == 0):
        raise ValueError('observed_wall_seconds must be positive and finite, or None')
    directory, issues = Path(run_dir), []
    result = _object(directory / 'result.json', issues)
    manifest = _object(directory / 'run_manifest.json', issues)
    binding = manifest.get('binding')
    if not binding or result.get('binding') != binding:
        issues.append('result/manifest binding missing or mismatched')
    if manifest.get('expected_requests') != expected_requests:
        issues.append('manifest expected_requests mismatch')
    events, offsets = _jsonl(directory / 'trace.jsonl', issues)
    prefix = []
    for position, event in enumerate(events):
        if event.get('position') != position or type(event.get('position')) is not int \
                or event.get('event_id') != f'{binding}:{position}' or event.get('kind') not in {'hit', 'miss'}:
            issues.append(f'trace.jsonl: noncontiguous or mismatched event at {position}')
            break
        prefix.append(event)
    checkpoint_present = (directory / 'checkpoints/current.json').exists()
    checkpoint = _checkpoint(directory, binding, issues)
    if checkpoint is not None:
        cursor, trace_bytes = checkpoint
        if cursor > len(prefix) or trace_bytes != (offsets[cursor - 1] if cursor else 0):
            issues.append('checkpoint: committed prefix exceeds or differs from trace')
            cursor = 0
        boundary_source = 'checkpoint_state_metadata'
    elif not checkpoint_present and result.get('status') in {'COMPLETE', 'INTERRUPTED'}:
        cursor = result.get('cursor')
        if type(cursor) is not int or not 0 <= cursor <= len(prefix):
            issues.append('result: invalid committed cursor')
            cursor = 0
        boundary_source = 'terminal_result'
    else:
        cursor, boundary_source = 0, 'unavailable'
    committed = prefix[:cursor]
    if len(events) != cursor:
        issues.append('trace contains events outside verified committed prefix')
    if result.get('status') != 'COMPLETE':
        issues.append('run has not completed')
    if result.get('cursor') != cursor or cursor != expected_requests \
            or result.get('expected_requests') != expected_requests:
        issues.append('final cursor/expected request count incomplete or mismatched')

    embedding_issues = []
    embedding, _ = _jsonl(directory / 'embedding-usage.jsonl', embedding_issues)
    unknown_tokens = sum(type(row.get('input_tokens')) is not int or row['input_tokens'] < 0 for row in embedding)
    failed_calls = sum(row.get('success') is not True for row in embedding)
    issues.extend(embedding_issues)
    accounting_complete = result.get('accounting_complete') is True \
        and not result.get('unmeasured_interruption', False) \
        and result.get('physical_llm_usage', {}).get('unknown_calls') == 0 \
        and not embedding_issues and not unknown_tokens and not result.get('error')
    if not accounting_complete:
        issues.append('physical accounting incomplete')
    # A failed-but-metered attempt is retained, not relabelled as a free call.
    if failed_calls:
        issues.append('physical embedding attempts include failures')

    diagnostics = result.get('diagnostics') or {}
    capacity = manifest.get('capacity')
    entries = [(event.get('report') or {}).get('memory', {}).get('entries') for event in committed]
    valid_entries = [value for value in entries if type(value) is int and value >= 0]
    if len(valid_entries) != len(entries):
        issues.append('resident entry counts missing or invalid')
    violations = sum(value > capacity for value in valid_entries) if type(capacity) is int else None
    if violations:
        issues.append('resident capacity exceeded')
    segments = []
    for lo, hi in WINDOWS:
        part = committed[lo:hi]
        phases = {}
        for key in PHASES:
            values = [event.get(key) for event in part]
            valid = [value for value in values if _number(value)]
            if len(valid) != len(values):
                issues.append(f'timing: invalid or missing {key}')
            phases[key] = {'total': sum(valid), 'mean': sum(valid) / len(valid) if valid else None,
                           'observations': len(valid)}
        segments.append({'start_position': lo, 'end_position_exclusive': hi, 'events': len(part),
                         'hits': sum(event['kind'] == 'hit' for event in part), 'seconds': phases,
                         'cost_categories': _cost_totals([cost for event in part for cost in event.get('costs', [])], issues)})
    categories = _cost_totals([cost for event in committed for cost in event.get('costs', [])], issues)
    setup = _cost_totals(result.get('setup_costs', []), issues)
    artifacts = result.get('artifacts') or {}
    artifact_checks = {}
    for name in ('trace.jsonl', 'answers.parquet', 'resources.jsonl'):
        path = directory / name
        artifact_checks[name] = bool(path.is_file() and name in artifacts and _sha256(path) == artifacts[name])
    if not all(artifact_checks.values()):
        issues.append('complete run artifacts missing or hash mismatch')
    if observed_wall_seconds is None:
        issues.append('total observed wall time unavailable')
    unique_issues = list(dict.fromkeys(issues))
    return {
        'schema_version': 1, 'baseline_only': True, 'run_directory': str(directory.resolve()),
        'method': manifest.get('method'), 'split': manifest.get('split'), 'purpose': manifest.get('purpose'),
        'seed': manifest.get('seed'), 'binding': binding,
        'registration_id': manifest.get('registration_id'), 'implementation_sha256': manifest.get('implementation_sha256'),
        'parameters': manifest.get('parameters'), 'training': manifest.get('training'),
        'status': result.get('status', 'NOT_STARTED'), 'complete': not unique_issues,
        'incomplete_reasons': unique_issues, 'error': result.get('error'),
        'expected_requests': expected_requests, 'trace_events': len(events),
        'contiguous_trace_events': len(prefix), 'committed_events': cursor,
        'commit_boundary_source': boundary_source, 'uncommitted_trace_events': max(0, len(events) - cursor),
        'observed_wall_seconds': observed_wall_seconds,
        'observed_committed_events_per_second': cursor / observed_wall_seconds if observed_wall_seconds else None,
        'accounting_complete': accounting_complete, 'physical_llm_usage': result.get('physical_llm_usage'),
        'physical_embedding_usage': {'calls': len(embedding), 'failed_calls': failed_calls,
            'unknown_input_token_calls': unknown_tokens,
            'input_tokens': sum(row['input_tokens'] for row in embedding if type(row.get('input_tokens')) is int and row['input_tokens'] >= 0),
            'seconds': sum(row['seconds'] for row in embedding if _number(row.get('seconds'))),
            'scope': 'all physical attempts in ledger, including uncommitted work'},
        'segments': segments, 'cost_categories': categories, 'setup_cost_categories': setup,
        'failed_work': result.get('failed_work', []),
        'capacity': {'limit': capacity, 'peak_resident_entries': max(valid_entries, default=None),
                     'violating_events': violations, 'evictions': diagnostics.get('evictions'),
                     'eviction_policy': manifest.get('eviction_policy', diagnostics.get('eviction'))},
        'diagnostics': {key: diagnostics.get(key) for key in ('entries', 'model_version', 'index_version',
            'replay_pairs', 'distinct_acquired_pairs', 'reencoded_entries', 'rescored_observations',
            'codegen_calls', 'validation_calls')},
        'training_updates': [{key: update.get(key) for key in ('position', 'stop_reason', 'optimizer_steps',
            'epochs', 'published', 'actor_changed', 'index_version')} for update in diagnostics.get('training_updates', [])],
        'artifact_hash_checks': artifact_checks,
        'timing_scope': 'overlapping event phases and cost categories; only supervisor wall time is additive across serial runs',
        'checkpoint_scope': 'commit metadata only; full tensor integrity/recovery is not revalidated here',
    }


def project_feasibility(measurements, budget):
    """Return conditional baseline scenarios, never acceptance of a one-week run.

measurements is a sequence of summarize_run outputs, or a name-to-output mapping.
No partial run, microbenchmark or longer/different workload is extrapolated.
"""
    values = list(measurements.values() if isinstance(measurements, Mapping) else measurements)
    scenarios = []
    for row in values:
        if row.get('complete') is not True or row.get('accounting_complete') is not True \
                or row.get('method') != 'mvr_cache_online' or row.get('split') != 'calibration' \
                or row.get('purpose') != 'pilot' or row.get('expected_requests') != 8542 \
                or row.get('committed_events') != 8542 or row.get('capacity', {}).get('limit') != 1000:
            continue
        wall = row.get('observed_wall_seconds')
        if not _number(wall) or wall == 0:
            continue
        scenarios.append({'measurement_binding': row.get('binding'), 'run_directory': row.get('run_directory'),
            'kind': 'same_shape_serial_scenario_not_grid_forecast', 'observed_requests': 8542,
            'observed_wall_seconds': wall, 'assumed_identical_trajectories': 36,
            'serial_hours': wall * 36 / 3600,
            'warning': 'Repeats this one measured shape 36 times; different grid points/orders, contention and late training growth are unmeasured.'})
    return {'schema_version': 1, 'baseline_only': True, 'status': 'NOT_ESTABLISHED',
        'acceleration_acceptance': 'NOT_ESTABLISHED', 'one_week_feasibility': 'NOT_ESTABLISHED',
        'm2_acceptance_issued': False, 'measurement_count': len(values),
        'complete_measurements': sum(row.get('complete') is True for row in values),
        'mvr_calibration_same_shape_scenarios': scenarios,
        'planning_thresholds_not_estimates': budget.get('deadline_budgets_not_estimates', {}),
        'frozen_plan_id': budget.get('frozen_plan_id'),
        'unverified_requirements': ['accelerated implementation and differential acceptance',
            'all registered configurations and order-dependent costs', 'DeepSeek concurrency, usage and errors',
            'Terra audit workload and sustained quota', 'Llama GPU windows',
            'E3 eligibility and E9 frozen workloads', 'full resource-constrained dependency schedule'],
        'limits': ['Baseline measurements cannot establish acceleration or one-week completion.',
            'No linear extrapolation to longer E2/E3/E9 workloads is treated as evidence.',
            'The 36-run scenario excludes judging, preparation, failures and differing configurations.']}
