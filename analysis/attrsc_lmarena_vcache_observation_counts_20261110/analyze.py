"""Inventory existing vCache observation traces; no model/cache execution.

python analysis/attrsc_lmarena_vcache_observation_counts_20261110/analyze.py
"""
from collections import Counter
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from statistics import median
from zoneinfo import ZoneInfo
import csv
import json

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SOURCES = {}


def record(path):
    path = Path(path)
    h = sha256()
    before = path.stat()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    SOURCES[str(path.relative_to(ROOT))] = {
        'sha256': h.hexdigest(), 'bytes': before.st_size, 'mtime_ns': before.st_mtime_ns,
    }
    return path


def read(path):
    return json.loads(record(path).read_text())


def events(path):
    with record(path).open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def save_csv(name, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def stats(values, minimum):
    values = list(values)
    bins = Counter(str(n) if n < 4 else '4-7' if n < 8 else '8-15' if n < 16 else '16+' for n in values)
    return {
        'cache_inserts': len(values), 'actual_feedback_updates': sum(values),
        'entries_ge4_feedback': sum(n >= 4 for n in values),
        'entries_ge4_fraction': sum(n >= 4 for n in values) / len(values) if values else None,
        'entries_reached_configured_gate': sum(n >= minimum for n in values),
        'pre_gate_feedback_updates': sum(min(n, minimum) for n in values),
        'mean_real_feedback': sum(values) / len(values) if values else None,
        'median_real_feedback': median(values) if values else None,
        'max_real_feedback': max(values, default=None),
        **{f'entries_feedback_{key}': bins[key] for key in ('0', '1', '2', '3', '4-7', '8-15', '16+')},
        **{f'entries_ge{n}_feedback': sum(x >= n for x in values) for n in (1, 2, 3, 4, 8, 16)},
    }


def reconstruct(path, schema):
    counts = {}
    kinds = Counter()
    ids = set()
    for pos, e in enumerate(events(path)):
        qid = e['query_id']
        assert qid not in ids
        ids.add(qid)
        if schema == 'historical':
            assert e['event_index'] == pos + 1
            hit = e['predicted_hit']
            cid = e['candidate_query_id']
            cid = None if cid is None else str(cid)
            obs = int(cid is not None and not hit)
            if cid is not None:
                assert e['observations_before'] == counts[cid] + 2
            admission = e['cache_size_after'] - len(counts)
            assert admission == int(not hit and (cid is None or not e['candidate_label']))
            newkey = str(qid)
            memory = e['cache_size_after']
        else:
            assert e['position'] == pos
            hit = e['kind'] == 'hit'
            if schema == 'paper':
                candidate = e['audit']['candidate']
                cid = candidate['entry_id'] if candidate else None
                obs = int(e['online_feedback'] is not None)
            else:
                cid = e['candidate_entry_id']
                obs = e['real_observations']
            assert obs == int(cid is not None and not hit)
            admission = e['report']['admissions']
            memory = e['report']['memory']['entries']
            assert e['report']['synthetic_anchors'] == 2 * admission
            newkey = f'vcache:{len(counts)}'
        kinds['hits' if hit else 'misses'] += 1
        assert admission in (0, 1)
        if cid is not None:
            assert cid in counts
            counts[cid] += obs
        if admission:
            assert newkey not in counts
            counts[newkey] = 0
        assert len(counts) == memory
    return counts, {'committed_requests': len(ids), 'hits': kinds['hits'], 'misses': kinds['misses']}


def streaming_row(path, family, schema='streaming'):
    d = read(path / 'result.json')
    if schema == 'paper':
        manifest = read(path / 'run_manifest.json')
        params = manifest['parameters']
        seed = manifest['seed']
        feedback = manifest['feedback']
        n = d['cursor']
        trace = path / 'trace.jsonl'
        expected = {'cache_inserts': d['diagnostics']['entries'],
                    'actual_feedback_updates': d['diagnostics']['real_observations']}
    else:
        params = d['parameters']
        seed = d.get('seed', 42)
        feedback = 'qwen3.5:9b_llm_judge' if 'llm_judge' in str(path) else 'answer_cosine_ge_0.8'
        n = d['summary']['requests']
        trace = path / 'events.jsonl'
        expected = {'cache_inserts': d['summary']['entry_admissions'],
                    'actual_feedback_updates': d['summary']['real_observations']}
    counts, totals = reconstruct(trace, schema)
    m = params['min_real_observations']
    result = {
        'family': family, 'run_id': str(path.relative_to(ROOT)),
        'setting': f'2+{m}', 'min_real_observations': m,
        'delta': params['delta'], 'seed': seed, 'status': d['status'],
        'feedback_protocol': feedback, 'summary_requests': n, **totals, **stats(counts.values(), m),
        'note': '' if n == totals['committed_requests'] else
            'Summary includes one scored request whose feedback failed before event commit; use committed_requests for cache-state counts.',
    }
    for key, val in expected.items():
        assert result[key] == val, (str(path), key, result[key], val)
    assert n - totals['committed_requests'] in (0, 1)
    if d['status'].lower() == 'complete':
        assert n == totals['committed_requests']
    return result


def main():
    rows = []
    for seed in (42, 43, 44):
        folder = ROOT / f'results/attrsc_lmarena_track_b_global/vcache/seed_{seed}'
        d = read(folder / 'summary.json')
        assert d['complete'] and d['settings']['capacity'] == 0
        assert d['settings']['minimum_observations_to_exploit'] == 6
        counts, totals = reconstruct(folder / 'trace.jsonl', 'historical')
        row = {'family': 'track_b_global_30983', 'run_id': str(folder.relative_to(ROOT)),
               'setting': '2+4', 'min_real_observations': 4, 'delta': .02, 'seed': seed,
               'status': 'complete', 'feedback_protocol': 'precomputed_answer_cosine_ge_0.8',
               'summary_requests': totals['committed_requests'], **totals, **stats(counts.values(), 4), 'note': ''}
        assert row['cache_inserts'] == d['native_diagnostics']['cache_size']
        assert row['actual_feedback_updates'] == d['native_diagnostics']['oracle_feedback_calls']
        rows.append(row)
    campaign_root = ROOT / 'results/attrsc_lmarena_streaming_v2/p5_formal'
    for p in sorted((campaign_root / 'runs/vcache').glob('*/seed_*/result.json')):
        rows.append(streaming_row(p.parent, 'streaming_v2_42580'))
    for p in sorted(ROOT.glob('results/vcache_llm_judge*/result.json')):
        rows.append(streaming_row(p.parent, 'llm_feedback_formal' if p.parent.name.endswith('_formal') else 'llm_feedback_smoke'))
    for p in sorted(ROOT.glob('results/attrsc_lmarena_paper_ai_audit_v2/calibration/vcache/*/seed-*/result.json')):
        rows.append(streaming_row(p.parent, 'paper_calibration_8542', 'paper'))
    for folder, family in [
        ('results/attrsc_lmarena_paper_v1/p1_pilot_20261105_v2/runs/vcache', 'paper_pilot'),
        ('results/attrsc_lmarena_paper_ai_audit_v2/m2-engineering/live_probes_v1/runs/vcache', 'paper_engineering_probe'),
        ('results/attrsc_lmarena_streaming_v2/p5_recovery_check/runs/vcache/7c71ce334690/seed_42', 'p5_recovery_check'),
    ]:
        rows.append(streaming_row(ROOT / folder, family, 'paper' if family.startswith('paper') else 'streaming'))
    smoke = ROOT / 'results/attrsc_lmarena_streaming_v2/p3_smoke_seed42_n16/vcache.jsonl'
    counts, totals = reconstruct(smoke, 'streaming')
    smoke_summary = read(smoke.parent / 'summary.json')
    smoke_run = smoke_summary['runs']['vcache']
    assert smoke_run['diagnostics']['min_real_observations'] == 4
    assert totals['committed_requests'] == smoke_run['summary']['requests']
    assert len(counts) == smoke_run['summary']['entry_admissions']
    assert sum(counts.values()) == smoke_run['summary']['real_observations']
    rows.append({'family': 'p3_smoke', 'run_id': str(smoke.relative_to(ROOT)),
                 'setting': '2+4', 'min_real_observations': 4, 'delta': .02, 'seed': 42,
                 'status': 'smoke_complete', 'feedback_protocol': 'answer_cosine_ge_0.8',
                 'summary_requests': totals['committed_requests'], **totals, **stats(counts.values(), 4),
                 'note': 'Engineering smoke; not an independent formal run.'})
    save_csv('recorded_runs.csv', rows)

    inventory = []
    campaign = read(campaign_root / 'campaign.json')
    queue = read(campaign_root / 'queue.json')
    for j in campaign['jobs']:
        if j['method'] != 'vcache':
            continue
        directory = campaign_root / 'runs' / j['id']
        found = next((r for r in rows if r['run_id'] == str(directory.relative_to(ROOT))), None)
        inventory.append({'campaign': 'streaming_v2', 'job_id': j['id'], 'seed': j['seed'],
                          **j['parameters'], 'queue_status': queue['jobs'][j['id']]['status'],
                          'result_status': found['status'] if found else 'absent',
                          'committed_requests': found['committed_requests'] if found else None})
    paper_queue = read(ROOT / 'results/attrsc_lmarena_paper_ai_audit_v2/m3/calibration-queue-active7-v1.json')
    for j in paper_queue['jobs']:
        if j['method'] != 'vcache':
            continue
        found = next((r for r in rows if r['run_id'] == str(Path(j['output']).relative_to(ROOT))), None)
        inventory.append({'campaign': 'paper_calibration', 'job_id': str(Path(j['output']).relative_to(ROOT)),
                          'seed': j['seed'], **j['parameters'], 'queue_status': None,
                          'result_status': found['status'] if found else 'absent',
                          'committed_requests': found['committed_requests'] if found else None})
    save_csv('gate_inventory.csv', inventory)

    pair_rows = []
    for p in sorted(ROOT.glob('results/attrsc_lmarena_six_caches/vcache/*/summary.json')):
        d = read(p)
        n = d['completed_trials']
        assert d['complete'] and d['protocol'] == 'isolated pair episode; reset, insert one endpoint, query the other'
        assert d['vcache_min_observations'] == 0
        pair_rows.append({'run_id': str(p.parent.relative_to(ROOT)), 'seed': d['seed'],
                          'shard': d['shard_index'], 'lookup_requests': n, 'warm_insert_inputs': n,
                          'cache_inserts_across_resets': n, 'entries_ge4_feedback': 0,
                          'actual_feedback_updates': 0,
                          'note': 'Each episode resets, inserts one entry, then read-only lookup. Fixed-cosine cold-start fallback; not a native Bayesian 2+0 sweep.'})
    save_csv('isolated_pair_runs.csv', pair_rows)
    record(ROOT / 'scripts/eval_lmarena_hard_negative_caches.py')
    dataset = read(ROOT / 'results/attrsc_lmarena_paper_v1/data/dataset_manifest.json')
    stage_a_path = record(ROOT / 'analysis/observation_gate_stage_a_20261026/per_run.csv')
    with stage_a_path.open() as f:
        stage_a = list(csv.DictReader(f))
    for row in rows:
        series = ('vcache_historical' if row['family'] == 'track_b_global_30983' else
                  'vcache_full' if row['family'] == 'streaming_v2_42580' and row['status'] == 'complete' else None)
        if series:
            old = next(r for r in stage_a if r['series'] == series and int(r['seed']) == row['seed'])
            for oldkey, key in [('requests', 'committed_requests'), ('entries', 'cache_inserts'),
                                ('mature_entries', 'entries_ge4_feedback'), ('real_feedback_calls', 'actual_feedback_updates')]:
                assert int(old[oldkey]) == row[key]
    replay_path = record(ROOT / 'analysis/observation_gate_stage_b_20261026/pooled_metrics.csv')
    with replay_path.open() as f:
        replay = [r for r in csv.DictReader(f) if r['series'] == 'vcache_historical']
    save_csv('fixed_history_replay.csv', replay)
    audit = {
        'executed_at_hkt': datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat(),
        'scope': 'vCache on AttrSC_LMArena and its paper calibration subset; engineering and isolated-pair protocols separated.',
        'definitions': {
            'requests': 'Committed event count. summary_requests is separately retained when a scored but uncommitted failure exists.',
            'observations': 'Two synthetic anchors per created entry plus acquired real positive/negative feedback.',
            'entries_ge4_feedback': 'Count of inserted entries with at least four real feedback updates by the recorded endpoint.',
            'cache_inserts': 'Cumulative admissions; all reconstructed online runs start empty and retain entries without eviction.',
            'gate': 'Minimum real observations to permit exploitation, not the lifetime observation count.',
        },
        'dataset_lineage': {'paper_selected_requests': dataset['selected'], 'paper_eligible_requests': dataset['eligible'],
                            'paper_calibration_requests': 8542, 'note': 'New split/seed/protocol; do not pool with the old full stream.'},
        'caveats': [
            'Separate subsets, seeds, gate settings and feedback protocols are not interchangeable.',
            'No gate 2+3 is in either recorded sweep grid.',
            'Zero-event failed attempts do not supply an experimental outcome; absent jobs are not zero-valued outcomes.',
            'Old Stage A inventory has seed43 at 20,001 requests; the latest original run records 32,325. Only the latest original endpoint is counted.',
            'Fixed-history replay changes local gate masks only and does not create gate-specific insertion or feedback trajectories.',
            'Resumed attempts, stop-100/600 snapshots, checkpoints, scheduling comparison clones, and retrospective audits are not additional independent observation experiments.',
            'MVR-Cache observations are a different method and are not pooled into vCache.',
        ],
        'counts': rows, 'pair_runs': pair_rows, 'gate_inventory': inventory,
        'source_files': SOURCES,
    }
    for rel, metadata in SOURCES.items():
        current = (ROOT / rel).stat()
        assert current.st_size == metadata['bytes'] and current.st_mtime_ns == metadata['mtime_ns'], rel
    (OUT / 'audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n')
    for row in rows:
        print(json.dumps({k: row.get(k) for k in ['family','setting','delta','seed','status','summary_requests','committed_requests','cache_inserts','actual_feedback_updates','entries_ge4_feedback']}, ensure_ascii=False))
    print('pair_runs', json.dumps(pair_rows))


if __name__ == '__main__':
    main()
