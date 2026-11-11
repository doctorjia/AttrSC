#!/usr/bin/env python3
"""Read-only planning diagnostics for a growing calibration audit pool.

This never samples tasks, reads judge labels, changes policy, or issues an
acceptance. All counts come from one SQLite read transaction. Pilot cost
extrapolations are scenarios, not formal quotas or precision guarantees.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.lmarena_paper.contracts import content_id

METHODS = ('gptcache', 'filtered_gptcache', 'gencache', 'cortex', 'krites',
           'vcache', 'mvr_cache_online', 'attrsc')


def require(value, message):
    if not value:
        raise ValueError(message)


def file_hash(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def profile(db):
    """Caller owns the read transaction; never alter its snapshot."""
    identity = json.loads(db.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()[0])
    require(identity['schema_version'] == 2, 'unsupported audit pool schema')
    active_methods = identity.get('active_methods', METHODS)
    require(len(set(active_methods)) == len(active_methods) and set(active_methods) <= set(METHODS)
        and 'attrsc' in active_methods, 'invalid active method scope')
    require(not db.execute('PRAGMA foreign_key_check').fetchall(), 'broken task exposure links')
    require(not db.execute('''SELECT 1 FROM exposures e JOIN tasks t USING(task_id)
        WHERE e.source_group_id != t.source_group_id LIMIT 1''').fetchone(), 'task source ownership conflict')
    require(not db.execute('''SELECT 1 FROM exposures WHERE role NOT IN
        ('served','paired_reference','common_no_cache') LIMIT 1''').fetchone(), 'unknown exposure role')
    require(not db.execute('''SELECT 1 FROM exposures WHERE role='common_no_cache'
        GROUP BY seed,position HAVING COUNT(*) != 1 LIMIT 1''').fetchone(), 'duplicate common reference exposure')
    require(not db.execute('''SELECT 1 FROM exposures WHERE role='common_no_cache'
        AND (method!='no_cache' OR decision!='reference') LIMIT 1''').fetchone(), 'invalid common reference role')

    tasks, answer_lengths, sources = 0, Counter(), Counter()
    for tid, group, text in db.execute('SELECT task_id,source_group_id,payload_json FROM tasks ORDER BY task_id'):
        payload = json.loads(text)
        require(content_id(payload) == tid, 'task payload differs from its identity')
        require(isinstance(payload['answer'], str), 'task answer must be text')
        length = len(payload['answer'])
        bucket = next(label for maximum, label in
            ((256,'0-256'),(1024,'257-1024'),(4096,'1025-4096'),(float('inf'),'4097+')) if length <= maximum)
        answer_lengths[bucket] += 1
        sources[group] += 1
        tasks += 1

    # A paired_reference is a per-method mapping. It must never be added to the
    # single common no-cache N/B when reporting the reference denominator.
    counts = dict(db.execute('SELECT role,COUNT(*) FROM exposures GROUP BY role'))
    paired_sql = '''FROM exposures s JOIN exposures r ON s.event_id=r.event_id
        AND r.role='paired_reference' WHERE s.role='served' '''
    paired = db.execute('SELECT COUNT(*) ' + paired_sql).fetchone()[0]
    require(paired == counts.get('served', 0) == counts.get('paired_reference', 0), 'unpaired formal exposure')
    require(not db.execute('''SELECT 1 ''' + paired_sql + ''' AND
        (s.query_id!=r.query_id OR s.source_group_id!=r.source_group_id OR s.method!=r.method
        OR s.config_id IS NOT r.config_id OR s.seed!=r.seed OR s.position!=r.position
        OR s.baseline_tokens!=r.baseline_tokens OR s.decision!=r.decision) LIMIT 1''').fetchone(), 'paired exposure identity differs')
    identical = db.execute('SELECT COUNT(*) ' + paired_sql + ' AND s.task_id=r.task_id').fetchone()[0]
    require(not db.execute('SELECT 1 ' + paired_sql + " AND s.decision='miss' AND s.task_id!=r.task_id LIMIT 1").fetchone(), 'MISS reference identity differs')

    common = [dict(zip(('seed','events','baseline_tokens','source_groups'), row)) for row in db.execute('''
        SELECT seed,COUNT(*),SUM(baseline_tokens),COUNT(DISTINCT source_group_id)
        FROM exposures WHERE role='common_no_cache' GROUP BY seed ORDER BY seed''')]
    strata = [dict(zip(('method','config_id','seed','decision','events','unique_tasks','source_groups','baseline_tokens'), row))
        for row in db.execute('''SELECT method,config_id,seed,decision,COUNT(*),COUNT(DISTINCT task_id),
        COUNT(DISTINCT source_group_id),SUM(baseline_tokens) FROM exposures WHERE role='served'
        GROUP BY method,config_id,seed,decision ORDER BY method,config_id,seed,decision''')]
    present = sorted({row['method'] for row in strata})
    require(set(present) <= set(active_methods), 'excluded or unknown formal method')
    repeats = {}
    for role in ('common_no_cache','served','paired_reference'):
        weights = [row[0] for row in db.execute('SELECT COUNT(*) FROM exposures WHERE role=? GROUP BY task_id', (role,))]
        repeats[role] = {'exposures': sum(weights), 'unique_tasks': len(weights),
            'max_task_multiplicity': max(weights, default=0)}
    runs = [dict(zip(('binding','manifest_sha256','committed_cursor','trace_bytes','prefix_sha256','complete'), row))
        for row in db.execute('SELECT * FROM runs ORDER BY binding')]
    return {'status': 'INTERIM_FRAME_DIAGNOSTIC_NOT_AUDIT_ACCEPTANCE', 'pool_identity': identity,
        'input_snapshot': {'runs': runs, 'exposure_counts': counts, 'unique_tasks': tasks},
        'checks': {'task_payload_hashes': 'VERIFIED', 'unique_source_ownership_in_current_pool': 'VERIFIED',
            'served_reference_mapping': 'VERIFIED', 'common_reference_not_multiplied_by_methods': 'VERIFIED'},
        'reference_denominator': {'orders': common, 'N': sum(row['events'] for row in common),
            'B': sum(row['baseline_tokens'] for row in common), 'paired_reference_exposures_excluded': counts.get('paired_reference',0)},
        'paired_quality': {'served_events': paired, 'identical_task_pairs_cancel_exactly': identical,
            'different_task_pairs_require_paired_scoring': paired-identical},
        'observed_served_strata': strata, 'methods_present': present,
        'methods_not_yet_present': [method for method in active_methods if method not in present],
        'task_reuse_by_role': repeats, 'task_source_groups': len(sources),
        'max_unique_tasks_per_source': max(sources.values(), default=0),
        'answer_length_characters': dict(sorted(answer_lengths.items())),
        'length_measurement': 'Unicode characters, not tokenizer tokens or a proposed sampling stratum',
        'formal_quotas_frozen': False, 'formal_sample_frozen': False, 'model_calls': 0,
        'limitations': ['Current committed prefixes only; absent methods and future answers are unknown.',
            'Source ownership is checked only for tasks collected so far, not the complete future frame.',
            'No answer-validity labels or precision claims; descriptive HIT counts are not risk estimates.',
            'No changes to frozen trajectories, eligibility, parameters, or source groups.']}


def pilot_cost_scenarios(receipt, sizes):
    require(receipt['status'] == 'VERIFIED' and receipt['tasks'] > 0, 'verified pilot receipt required')
    n = receipt['tasks']
    actual = receipt['physical_usage']
    jobs = receipt['roles']
    return {'basis': 'Actual accepted 139-task pilot; descriptive scaling only, task mix and service costs can change.',
        'pilot_tasks': n, 'pilot_receipt_id': receipt['receipt_id'],
        'scenarios': [{'unique_audit_tasks': size,
            'Terra_input_tokens': size*actual['input_tokens']/n,
            'Terra_output_tokens': size*actual['output_tokens']/n,
            'Terra_cached_input_tokens_subset': size*actual['cached_input_tokens']/n,
            'Terra_web_actions': size*actual['web_actions']/n,
            'Terra_role_executions_including_C_initial_and_C_final': size*sum(jobs.values())/n,
            'local_J2_input_tokens': size*receipt['J_usage']['secondary_judge']['input_tokens']/n,
            'local_J2_output_tokens': size*receipt['J_usage']['secondary_judge']['output_tokens']/n,
            'currency_cost': None} for size in sizes],
        'currency_status': 'NOT_EXPOSED; not zero',
        'not_a_budget': 'No quota, token cap, wall-time cap, sampling probability or precision target is registered here.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pool', type=Path, required=True)
    parser.add_argument('--pilot-receipt', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), 'diagnostic output already exists')
    with sqlite3.connect(args.pool.resolve().as_uri()+'?mode=ro', uri=True) as db:
        db.execute('PRAGMA query_only=ON')
        db.execute('BEGIN')
        result = profile(db)
        db.rollback()
    receipt = json.loads(args.pilot_receipt.read_text())
    require(content_id({k:v for k,v in receipt.items() if k!='receipt_id'}) == receipt['receipt_id'], 'pilot receipt hash differs')
    result['cost_scenarios'] = pilot_cost_scenarios(receipt, (500,1000,2000,4000))
    result['Qwen_current_pool_cost_scenario'] = {'unique_tasks': result['input_snapshot']['unique_tasks'],
        **{key: result['input_snapshot']['unique_tasks']*receipt['J_usage']['primary_judge'][key]/receipt['tasks']
           for key in ('input_tokens','output_tokens','calls')},
        'scope': 'Current pool only, not a forecast of the final 288-run frame; no calls were made.'}
    result['profiler_sha256'] = file_hash(__file__)
    result['pilot_receipt_sha256'] = file_hash(args.pilot_receipt)
    result['at_hkt'] = datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat()
    result['diagnostic_id'] = content_id(result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # An immutable report; never replace an earlier snapshot.
    with args.output.open('x') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
    print(json.dumps({'status': result['status'], 'unique_tasks': result['input_snapshot']['unique_tasks'],
        'paired_quality': result['paired_quality'], 'diagnostic_id': result['diagnostic_id']}))


if __name__ == '__main__':
    main()
