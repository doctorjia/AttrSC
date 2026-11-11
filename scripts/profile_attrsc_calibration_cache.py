#!/usr/bin/env python3
"""Calibration-only readonly cache-size diagnostics, separate from scored streams."""
import argparse
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from attrsc.cache.attrsc import AttrSC
from attrsc.decompose.rule_based import RuleBasedDecomposer, _get_nlp
from attrsc.pipeline import build_cache_entry
from benchmarks.lmarena_paper.adapters import readonly_lookup
from benchmarks.lmarena_paper.runtime import FrozenSource, implementation_identity, state_digest
from benchmarks.lmarena_stream.checkpoint import atomic_json
from scripts.pilot_attrsc_lmarena_paper import now


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--bundle', type=Path, default=ROOT / 'results/attrsc_lmarena_paper_v1/data')
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if _get_nlp() is None:
        raise RuntimeError('NER is required')
    source = FrozenSource(args.bundle)
    order = source.order('calibration', 142)
    decompose = RuleBasedDecomposer()
    # These fully populated synthetic states measure scan growth; no source
    # answer is ever exposed to a running policy or used for quality labels.
    cache = AttrSC(max_capacity=float('inf'), missing_attribute_policy='compatible', gate_profile='typed')
    probes = [source.rows[qid] for qid in order[-32:]]
    probe_decompositions = [decompose(r['query']) for r in probes]
    levels, rows, setup = {100, 1000, 4000, len(order)}, [], 0.
    for i, qid in enumerate(order, 1):
        start = perf_counter()
        row = source.rows[qid]
        if row['split'] != 'calibration':
            raise ValueError('test request in diagnostic')
        vector = source.vectors[source.embedding_rows[qid]]
        entry = build_cache_entry(row['query'], decompose(row['query']), source.references[qid]['answer'], vector)
        entry.entry_id = f'diagnostic:{qid}'
        cache.insert(entry)
        setup += perf_counter() - start
        if i not in levels:
            continue
        before = state_digest(cache.entries)
        matrix = np.stack([e.query_embedding for e in cache.entries.values()])
        values = {'cosine_scan': [], 'typed_compatible': [], 'decomposition': []}
        for probe, decomposition in zip(probes, probe_decompositions):
            query_vec = source.vectors[source.embedding_rows[probe['query_id']]]
            start = perf_counter()
            decompose(probe['query'])
            values['decomposition'].append(perf_counter() - start)
            start = perf_counter()
            np.argmax(matrix @ query_vec)
            values['cosine_scan'].append(perf_counter() - start)
            start = perf_counter()
            readonly_lookup(cache, decomposition, query_vec, .85, gate='compatible')
            values['typed_compatible'].append(perf_counter() - start)
        if state_digest(cache.entries) != before:
            raise ValueError('readonly diagnostic mutated the cache')
        rows.append({'cache_entries': i, 'query_probe_count': len(probes), 'cumulative_setup_seconds': setup,
                     'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                     'timing_seconds': {k: {'mean': float(np.mean(v)), 'p50': float(np.median(v)),
                                            'p95': float(np.quantile(v, .95))} for k, v in values.items()},
                     'state_unchanged': True})
        atomic_json(args.output.with_suffix('.progress.json'), {'levels': rows})
    atomic_json(args.output, {'created_at_hkt': now(), 'implementation_sha256': implementation_identity(),
        'dataset_manifest_sha256': source.verification['dataset_manifest_sha256'], 'split': 'calibration',
        'kind': 'readonly synthetic all-admit states; warm frozen-vector inputs; no quality estimates',
        'latency_scope': 'one diagnostic process; CPU contention must be checked in outer OS samples',
        'test_size_34030': 'UNMEASURED; do not duplicate calibration examples to claim test-size measurement',
        'levels': rows})


if __name__ == '__main__':
    main()
