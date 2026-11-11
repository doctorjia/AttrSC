"""Count recorded SemCacheLMArena vCache events; never run a cache or model.

Run: python analysis/semcache_vcache_observation_counts_20261110/analyze.py
The four-feedback count is cumulative over entry lifetimes, including evictions.
"""
from collections import Counter
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from zoneinfo import ZoneInfo
import csv
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
NATIVE = ROOT / 'results/lmarena_gencache_vcache_native_qwen/vcache'
FIXED = ROOT / 'results/lmarena_five_baselines_qwen/vcache/summary.json'


def main():
    summary = json.loads((NATIVE / 'summary.json').read_text())
    trace = [json.loads(line) for line in (NATIVE / 'online_trace.jsonl').open() if line.strip()]
    warm = summary['shared_manifest']['warmup_queries']
    diagnostic = summary['native_diagnostics']
    assert summary['benchmark'] == 'vCache_SemBenchmarkLmArena'
    assert diagnostic['initial_anchor_observations_per_entry'] == 2
    assert diagnostic['minimum_observations_to_exploit'] == 6
    assert len(trace) == summary['metrics']['queries'] == 2000
    assert len({row['row_id'] for row in trace}) == len(trace)
    explore = [r for r in trace if r['action'] == 'EXPLORE']
    exploit = [r for r in trace if r['action'] == 'EXPLOIT']
    assert len(explore) == summary['metrics']['misses'] == 1384
    assert len(exploit) == summary['metrics']['hits'] == 616
    assert diagnostic['no_neighbor_explorations'] == 0
    assert all(r['nearest_class_id'] is not None for r in trace)
    assert all(r['nearest_observations_before'] >= 2 for r in trace)
    assert all(r['nearest_observations_before'] >= 6 for r in exploit)
    log = (NATIVE / 'nohup.out').read_text()
    assert 'feedback update failed' not in log
    assert 'Traceback (most recent call last)' not in log

    # The historical runner synchronously appends one observation on EXPLORE.
    # ID_Set mismatch causes a new insert; ID_Set agreement does not.
    # Each new entry starts with two anchors; counts never shrink within its life.
    # Hence each EXPLORE at total=5 uniquely crosses from 3 to 4 real feedbacks.
    inserts = [r for r in explore if r['class_id'] != r['nearest_class_id']]
    crossings = [r for r in explore if r['nearest_observations_before'] == 5]
    histogram = Counter(r['nearest_observations_before'] for r in explore)
    assert all(histogram[n] >= histogram[n + 1] for n in range(2, max(histogram)))
    assert sum(n for obs, n in histogram.items() if obs < 6) == diagnostic['cold_start_explorations']
    assert warm + len(inserts) >= histogram[2] >= len(crossings)

    counts = {
        'setting': '2+4', 'seed': 42, 'delta': diagnostic['delta'],
        'test_query_inputs': len(trace), 'warmup_query_inputs': warm,
        'all_query_inputs_including_warmup': len(trace) + warm,
        'test_cache_inserts': len(inserts), 'warmup_cache_inserts': warm,
        'cumulative_cache_inserts_including_warmup': warm + len(inserts),
        'entries_ever_received_at_least_four_real_feedbacks': len(crossings),
        'final_cache_size': diagnostic['final_cache_size'],
        'actual_feedback_updates': len(explore),
    }
    rows = []
    for gate in range(5):
        rows.append({
            'setting': f'2+{gate}',
            'status': 'recorded_online_run' if gate == 4 else 'no_matching_local_run_found',
            **{k: v if gate == 4 else None for k, v in counts.items() if k != 'setting'},
        })
    with (OUT / 'gate_counts.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Keep historical implementation evidence, because the current wrapper's
    # cold-start defaults changed after this August run.
    historical = {}
    for name in ['baseline/vcache/vcache_wrapper.py', 'scripts/eval_lmarena_five_baselines.py']:
        source = subprocess.check_output(['git', 'show', f'ea0b63e:{name}'], cwd=ROOT, text=True)
        historical[name] = {'git_revision': 'ea0b63e', 'sha256': sha256(source.encode()).hexdigest()}
    assert '"minimum_observations_to_exploit": 6' in source

    files = [NATIVE / 'summary.json', NATIVE / 'online_trace.jsonl', NATIVE / 'nohup.out', FIXED]
    fixed = json.loads(FIXED.read_text())
    audit = {
        'executed_at_hkt': datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat(),
        'scope': 'Existing local SemCacheLMArena experiments only; no new benchmark, model calls, or policy replay.',
        'counts': counts,
        'definitions': {
            'setting': 'Two synthetic anchors plus minimum required real feedback; not a cap on lifetime observations.',
            'query_inputs': 'Tests are online query inputs; warmup is reported separately and in the inclusive total.',
            'cache_inserts': 'Cumulative created entries, including the 250 force-inserted warmup entries and later evictions.',
            'real_feedback': 'One positive or negative ID_Set comparison appended during EXPLORE; excludes synthetic anchors and unverified HITs. This is not an LLM-judge call count.',
            'four_feedback_entries': 'Number of EXPLORE events with nearest_observations_before=5, each appending the fourth real feedback. Counts entry lifetimes, not distinct classes or final residents.',
        },
        'limitations': [
            'No matching local SemCacheLMArena online runs found for gates 2+0, 2+1, 2+2, or 2+3; missing is not zero.',
            'This is a 250-class subset, not all 63,796 dataset rows.',
            'The trace does not retain entry IDs or final observation metadata. Cumulative maturity crossings are recoverable; final-resident mature entries and a complete per-entry distribution are not supplied.',
            'The wrapper now has different cold-start defaults. Historical summary and ea0b63e source establish this recorded run used 2+4.',
            'AttrSC_LMArena / AnswerReuse-Arena observation-gate runs and fixed-history gate replays are different workloads and are excluded.',
        ],
        'verification': {
            'trace_matches_summary': True, 'unique_test_query_ids': True,
            'no_feedback_update_failure_logged': True,
            'cold_start_explorations_match': True,
            'explore_total_observations_before_histogram': dict(sorted(histogram.items())),
            'negative_feedback_insertion_events': len(inserts),
            'distinct_classes_crossing_four_feedbacks': len({r['nearest_class_id'] for r in crossings}),
        },
        'other_semcache_runs': [
            {'source': str(FIXED.relative_to(ROOT)), 'protocol': fixed['protocol'],
             'test_query_inputs': fixed['metrics']['queries'], 'warmup_cache_inserts': 250,
             'test_cache_inserts': 0, 'cumulative_cache_inserts': 250,
             'entries_ever_received_at_least_four_real_feedbacks': 0,
             'note': 'Read-only fixed-cache run; not an online observation-gate sweep.'},
            {'source': 'results/cache_update_judge_lmarena_pilot/summary.json',
             'test_query_inputs': 100, 'warmup_query_inputs': 100, 'final_cache_size': 196,
             'four_feedback_entries': None,
             'note': 'Admission pilot lacks nearest-entry observation traces; final size is not used as an inferred cumulative insert count.'},
            {'source': 'results/vcache_update_judge_lmarena_ollama_pilot/summary.json',
             'test_query_inputs': 100, 'warmup_query_inputs': 100, 'final_cache_size': 168,
             'four_feedback_entries': None,
             'note': 'Admission pilot lacks nearest-entry observation traces; final size is not used as an inferred cumulative insert count.'},
        ],
        'source_files': {str(p.relative_to(ROOT)): {'sha256': sha256(p.read_bytes()).hexdigest(), 'bytes': p.stat().st_size} for p in files},
        'historical_code': historical,
    }
    (OUT / 'audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
