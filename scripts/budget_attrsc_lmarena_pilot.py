#!/usr/bin/env python3
"""Inspectable pilot accounting and probability audit exports, not formal scoring."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.lmarena_paper.contracts import JudgeTask, content_id
from benchmarks.lmarena_paper.freeze import sha256
from benchmarks.lmarena_stream.checkpoint import atomic_json
from scripts.pilot_attrsc_lmarena_paper import METHODS, disk_bytes, lines, now, read


def workload_counts(n_calibration, n_test, candidates=12):
    return {'calibration_trajectories': 8 * candidates * 3,
            'calibration_events': 8 * candidates * 3 * n_calibration,
            'main_test_trajectories_upper': 72, 'main_test_events_upper': 72 * n_test,
            'feedback_ablation_events_upper': 12 * n_test,
            'attribute_full_flow_events_upper': 12 * n_test,
            'common_no_cache_events': 3 * n_test}


def union_probability(task, strata, sizes):
    return 1 - math.prod(1 - sizes[s] / len(frame) for s, frame in strata.items() if task in frame)


def audit_export(output, bundle, *, seed=20261105):
    """Independent task-SRS in each source/phase stratum, then take the union.

    The frame is a pilot frame, never a sample from the full test population.
    Same-task membership in multiple strata changes the actual union pi.
    """
    destination = output / 'audit'
    if destination.exists():
        raise FileExistsError(destination)
    rows = {r['query_id']: r for r in pq.read_table(bundle / 'eligible_requests.parquet').to_pylist()}
    refs = {r['query_id']: r for r in pq.read_table(bundle / 'reference_answers.parquet').to_pylist()}
    tasks, strata, mappings, groups = {}, defaultdict(set), [], defaultdict(set)
    run_hashes = {}
    for method in METHODS:
        path = output / 'runs' / method / 'trace.jsonl'
        if not path.exists():
            continue
        run_hashes[method] = sha256(path)
        for event in lines(path):
            qid = event['query_id']
            if rows[qid]['split'] != 'calibration':
                raise ValueError('test request in pilot audit')
            r = event['request']
            for kind, answer in (('served', event['answer']), ('reference', refs[qid]['answer'])):
                task = JudgeTask(r['query'], r['context_json'], r['temporal_reference'], r['application_scope'], answer)
                if task.task_id != event[f'{kind}_task_id']:
                    raise ValueError('task identity differs from actual answer')
                tid = task.task_id
                tasks[tid] = task.payload()
                groups[tid].add(event['source_group_id'])
                stratum = 'no_cache' if kind == 'reference' else f'{method}:{event["kind"]}'
                strata[stratum].add(tid)
                mappings.append({'event_id': event['event_id'], 'task_id': tid, 'kind': kind,
                                 'stratum': stratum, 'source_group_id': event['source_group_id']})
    if not tasks:
        raise ValueError('no completed pilot events')
    # Census rare HIT strata, sample larger HIT strata and MISS/reference sources.
    sizes = {s: min(len(f), 40 if s.endswith(':hit') else 24 if s == 'no_cache' else 8)
             for s, f in strata.items()}
    selected = set()
    draws = {}
    for s, frame in sorted(strata.items()):
        # Independent deterministic RNG per stratum makes the union formula valid.
        generator = np.random.default_rng(int(content_id([seed, s])[:16], 16))
        draw = generator.choice(sorted(frame), size=sizes[s], replace=False).tolist()
        selected.update(draw)
        draws[s] = draw
    ordered = sorted(selected, key=lambda tid: content_id([seed, 'blind_order', tid]))
    destination.mkdir()
    with (destination / 'frame.jsonl').open('x') as handle:
        for tid in sorted(tasks):
            handle.write(json.dumps({'task_id': tid, 'pi': union_probability(tid, strata, sizes),
                'selected': tid in selected, 'strata': [s for s, f in strata.items() if tid in f],
                'source_groups': sorted(groups[tid])}) + '\n')
    (destination / 'event-task-map.jsonl').write_text(''.join(json.dumps(m) + '\n' for m in mappings))
    blinded = [{'task_id': tid, **tasks[tid]} for tid in ordered]
    (destination / 'tasks.jsonl').write_text(''.join(json.dumps(t, ensure_ascii=True) + '\n' for t in blinded))
    for reviewer in ('reviewer_a', 'reviewer_b'):
        with (destination / f'{reviewer}.jsonl').open('x') as handle:
            for i, tid in enumerate(ordered):
                handle.write(json.dumps({'blind_id': f'P{i+1:04}', **tasks[tid], 'verdict': None, 'reason': None,
                    'rationale': None, 'reviewer_id': None, 'elapsed_seconds': None}, ensure_ascii=False) + '\n')
    atomic_json(destination / 'private-blind-map.json', {f'P{i+1:04}': tid for i, tid in enumerate(ordered)})
    design = {'design_id': content_id({'run_hashes': run_hashes, 'seed': seed, 'sizes': sizes}),
              'population': 'observed calibration pilot tasks only; no formal population inference',
              'sampling': 'independent SRS without replacement within task source/HIT-MISS strata; union tasks',
              'seed': seed, 'strata': {s: {'N': len(f), 'n': sizes[s]} for s, f in strata.items()},
              'pi': '1 - product_s(1 - n_s/N_s) over all strata containing the task',
              'draws': draws, 'frame_tasks': len(tasks), 'sample_tasks': len(selected),
              'event_exposures': len(mappings) // 2, 'run_trace_sha256': run_hashes,
              'tasks_sha256': sha256(destination / 'tasks.jsonl'),
              'human_status': 'PENDING', 'formal_joint_replicate_weights': 'NOT_YET_REGISTERED',
              'review_process': 'two independent blind reviews; third-person adjudication; record evidence/time'}
    atomic_json(destination / 'design.json', design)
    return design


def annotation_scenarios():
    risk = {str(d): math.ceil(1.96**2 * .01 * .99 / d**2) for d in (.005, .003)}
    quality = {str(v): math.ceil(1.96**2 * v / .005**2) for v in (.01, .05, .1, 1.)}
    return {'status': 'SCENARIOS_ONLY_PENDING_HUMANS',
            'risk_independent_hit_counts_p_001': risk,
            'paired_quality_counts_half_width_0005_by_assumed_variance': quality,
            'note': 'Not final cluster/design-corrected intervals. Residual variance, pairing, overlap, '
                    'finite populations and nonresponse require real pilot human records.',
            'hours_per_1000_unique_tasks': [
                {'minutes_per_review_assumed': minutes, 'disagreement_rate_assumed': .2,
                 'adjudication_minutes_assumed': 3, 'two_reviewers_hours': 1000 * minutes * 2 / 60,
                 'adjudication_hours': 1000 * .2 * 3 / 60} for minutes in (1, 2, 4)],
            'nine_top_level_sources': 9, 'deduplication': 'union task inclusion probabilities; retain all event weights'}


def storage_projection(points, n, trace_rate):
    """Fit retained artifacts as fixed state + linear growth, then add exports.

    MVR weights/optimizer state are fixed per run, not a per-request allocation.
    A single stage cannot separate the two and remains a conservative linear plan.
    """
    if len(points) > 1:
        slope, fixed = np.polyfit(*zip(*points), 1)
        slope, fixed = max(0., float(slope)), max(0., float(fixed))
    else:
        fixed, slope = 0., points[0][1] / points[0][0]
    return {'bytes': 1.3 * (fixed + slope * n + trace_rate * n),
            'fixed_bytes': fixed, 'bytes_per_request': slope, 'stage_points': points}


def budget(output, bundle):
    summary = read(output / 'pilot-summary.json')
    requests = pq.read_table(bundle / 'eligible_requests.parquet', columns=['split']).to_pylist()
    ncal = sum(r['split'] == 'calibration' for r in requests)
    ntest = len(requests) - ncal
    forecasts = []
    for method, record in summary['methods'].items():
        directory = output / 'runs' / method
        events = lines(directory / 'trace.jsonl')
        if not events:
            forecasts.append({'method': method, 'status': 'UNMEASURED'})
            continue
        # Local wall time excludes physical service/training subintervals before fitting
        # its dependence on cache size. Hashing is a distinct measured interval.
        x = np.array([max(0, e['report']['memory']['entries'] - e['report']['admissions']) for e in events])
        cost_seconds = np.array([sum(c.get('seconds', 0) for c in e['costs']) for e in events])
        local = np.maximum(0, np.array([e['online_seconds'] for e in events]) - cost_seconds)
        local += np.array([e['audit_hash_seconds'] for e in events])
        slope = max(0., float(np.polyfit(x, local, 1)[0])) if np.ptp(x) else 0.
        intercept = max(0., float(local.mean() - slope * x.mean()))
        cache_growth = events[-1]['report']['memory']['entries'] / len(events)
        llm = record.get('physical_llm_usage') or {}
        emb = record.get('physical_embedding_usage') or {}
        trace_rate = (directory / 'trace.jsonl').stat().st_size / len(events)
        storage_points = []
        for receipt in record.get('stage_receipts', []):
            command = receipt['command']
            stop = int(command[command.index('--stop-after') + 1])
            storage_points.append((stop, receipt['disk_after_bytes']))
        storage_points = sorted(storage_points) or [(len(events), disk_bytes(directory))]
        for split, n, trajectories in [('calibration', ncal, 36), ('test', ntest, 9)]:
            seconds = n * intercept + slope * cache_growth * n * (n - 1) / 2 + n * float(cost_seconds.mean())
            # Retain two checkpoints. Include future answers/resources exports and
            # receipts, with a 30% explicit allowance, not a confidence interval.
            storage = storage_projection(storage_points, n, trace_rate)
            bytes_per_flow = storage['bytes']
            forecasts.append({'method': method, 'split': split, 'status': 'EXTRAPOLATION_NOT_A_GUARANTEE',
                'observed_events': len(events), 'observed_cache_entries': int(x.max()),
                'extrapolation_factor': n / len(events), 'trajectories_upper': trajectories,
                'flow_hours_model': seconds / 3600, 'campaign_hours_model': seconds * trajectories / 3600,
                'flow_storage_gib_planning': bytes_per_flow / 1024**3,
                'campaign_storage_gib_planning': bytes_per_flow * trajectories / 1024**3,
                'storage_fixed_gib_model': storage['fixed_bytes'] / 1024**3,
                'storage_growth_bytes_per_request_model': storage['bytes_per_request'],
                'llm_calls_per_flow_model': llm.get('calls', 0) / len(events) * n,
                'llm_tokens_per_flow_model': (llm.get('input_tokens', 0) + llm.get('output_tokens', 0)) / len(events) * n,
                'embedding_calls_per_flow_model': emb.get('calls', 0) / len(events) * n,
                'local_seconds_intercept': intercept, 'local_seconds_per_cache_entry': slope,
                'cost_seconds_per_observed_event': float(cost_seconds.mean()),
                'accounting_complete': record.get('accounting_complete')})
    online_usage = {k: sum((r.get('physical_llm_usage') or {}).get(k, 0) for r in summary['methods'].values())
                    for k in ('calls', 'input_tokens', 'output_tokens', 'unknown_calls')}
    offline_usage = {name: read(output / name / 'offline-cost.json') for name in ('primary_judge', 'secondary_judge')
                     if (output / name / 'offline-cost.json').exists()}
    stress_path = output / 'gencache-construction-stress/result.json'
    actual = {'online_llm': online_usage, 'offline_llm': offline_usage,
              'stress_llm': read(stress_path).get('physical_llm_usage') if stress_path.exists() else None,
              'main_stream_embedding': {k: sum((r.get('physical_embedding_usage') or {}).get(k, 0)
                  for r in summary['methods'].values()) for k in ('calls', 'observed_input_tokens', 'unknown_input_token_calls')},
              'active_child_wall_seconds': sum(read(p)['wall_seconds'] for p in output.rglob('*-receipt.json')
                                               if p.name != 'completion-receipt.json'),
              'artifact_bytes_at_report': disk_bytes(output)}
    result = {'created_at_hkt': now(), 'n_calibration': ncal, 'n_test': ntest,
              'K12': workload_counts(ncal, ntest), 'K20': workload_counts(ncal, ntest, 20),
              'forecasts': forecasts, 'annotation_budget': annotation_scenarios(),
              'actual_pilot_costs': actual,
              'monetary_budget': {'status': 'UNIT_RATES_NOT_PROVIDED',
                  'formula': 'measured/projected machine hours * machine rate + reviewer hours * labor rate',
                  'query_embedding_preparation': 'historical frozen vectors; original compute receipts unavailable'},
              'limitations': ['Reference configurations and seed 142 only; grid extremes and other seeds unmeasured.',
                'Cache growth and physical-call rates may change substantially later in a trajectory.',
                'Wall forecast excludes repeated setup/verification, queueing, offline judging, human work and retries.',
                'Storage includes 30% planning allowance, two checkpoints and export duplication; no raw-data copies.',
                'Distinct offline tasks must be counted from actual traces; not multiplied by all events.',
                'Negative savings, unknown usage and missing audit remain explicit; no formal ranking.']}
    atomic_json(output / 'budget.json', result)
    with (output / 'budget.csv').open('w', newline='') as handle:
        keys = sorted(set().union(*(r.keys() for r in forecasts)))
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(forecasts)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['audit-export', 'budget'])
    p.add_argument('--output', type=Path, default=ROOT / 'results/attrsc_lmarena_paper_v1/p1_pilot_20261105_v2')
    p.add_argument('--bundle', type=Path, default=ROOT / 'results/attrsc_lmarena_paper_v1/data')
    args = p.parse_args()
    result = audit_export(args.output, args.bundle) if args.action == 'audit-export' else budget(args.output, args.bundle)
    print(json.dumps({k: v for k, v in result.items() if k in ('sample_tasks', 'frame_tasks', 'n_calibration', 'n_test')}))


if __name__ == '__main__':
    main()
