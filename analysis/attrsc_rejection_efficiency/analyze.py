"""Read-only replay of existing AttrSC/GPTCache decisions; no model calls."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.eval_lmarena_hard_negative_caches import (
    DEFAULT_TOKENIZER_DIR, load_generation_token_counts,
)

OUT = ROOT / 'analysis/attrsc_rejection_efficiency'
OUT.mkdir(exist_ok=True)


def read_records(folder, system):
    for path in sorted((folder / system).glob('shard-*/trace.jsonl')):
        with path.open() as stream:
            for line in stream:
                yield json.loads(line)


def analyze(name, data_name):
    folder = ROOT / 'results' / name
    summary = json.loads((folder / 'summary_all.json').read_text())
    total = summary['systems']['attrsc']['metrics']['decisions']
    counts, provenance = load_generation_token_counts(
        ROOT / 'data' / data_name / 'evaluation',
        tokenizer_dir=DEFAULT_TOKENIZER_DIR, max_new_tokens=1024,
    )
    print(f'{name}: tokenizer counts loaded ({len(counts)} queries)', flush=True)
    trial_ids = [None] * total
    labels = np.zeros(total, dtype=bool)
    base_hits = np.zeros(total, dtype=bool)
    attr_hits = np.zeros(total, dtype=bool)
    gate_pass = np.zeros(total, dtype=bool)
    scores = np.full(total, np.nan)
    attr_scores = np.full(total, np.nan)
    tokens = np.zeros(total, dtype=np.int64)
    ambiguity = np.zeros(total, dtype=bool)
    query_ids = np.zeros(total, dtype=np.int64)
    warm_ids = np.zeros(total, dtype=np.int64)
    for row in read_records(folder, 'gptcache'):
        i = row['global_index']
        assert 0 <= i < total and trial_ids[i] is None
        trial_ids[i] = row['trial_id']
        labels[i] = row['ground_truth_label'] == 1
        base_hits[i] = row['predicted_hit']
        scores[i] = row['score']
        tokens[i] = counts[row['test_query_id']]
        query_ids[i] = row['test_query_id']
        warm_ids[i] = row['warm_query_id']
        ambiguity[i] = row['has_answer_ambiguity']
    assert all(x is not None for x in trial_ids)
    seen = np.zeros(total, dtype=bool)
    for row in read_records(folder, 'attrsc'):
        i = row['global_index']
        assert not seen[i] and trial_ids[i] == row['trial_id']
        assert labels[i] == bool(row['ground_truth_label'])
        assert query_ids[i] == row['test_query_id']
        assert warm_ids[i] == row['warm_query_id']
        seen[i] = True
        attr_hits[i] = row['predicted_hit']
        gate_pass[i] = row['details']['tier1_candidates'] > 0
        if row['score'] is not None:
            attr_scores[i] = row['score']
    assert seen.all() and np.isfinite(scores).all()
    assert np.array_equal(base_hits, scores >= .85)
    assert np.array_equal(attr_hits, gate_pass & (attr_scores >= .85))
    assert not (attr_hits & ~base_hits).any()
    score_difference = float(np.max(np.abs(scores[gate_pass] - attr_scores[gate_pass])))

    def metric(hit):
        tp = int(np.count_nonzero(hit & labels))
        fp = int(np.count_nonzero(hit & ~labels))
        p = int(labels.sum())
        n = total - p
        avoided = int(tokens[hit].sum())
        valid = int(tokens[hit & labels].sum())
        return dict(decisions=total, tp=tp, fn=p-tp, fp=fp, tn=n-fp,
                    hits=tp+fp, hit_rate=(tp+fp)/total, recall=tp/p,
                    fpr=fp/n, precision=tp/(tp+fp) if tp+fp else 0,
                    avoided_tokens=avoided, tokens_per_event=avoided/total,
                    true_positive_tokens=valid, true_positive_tokens_per_event=valid/total,
                    false_positive_tokens=avoided-valid)

    def budget_replay(candidate_scores, fp_budget):
        eligible = np.flatnonzero(np.isfinite(candidate_scores))
        order = eligible[np.argsort(-candidate_scores[eligible], kind='stable')]
        ordered_scores = candidate_scores[order]
        # Only complete equal-score blocks are eligible; no label-dependent tie break.
        boundaries = np.r_[np.flatnonzero(ordered_scores[:-1] != ordered_scores[1:]), len(order)-1]
        negatives = np.cumsum(~labels[order])
        allowed = boundaries[negatives[boundaries] <= fp_budget]
        if not len(allowed):
            threshold = float(np.nextafter(ordered_scores[0], np.inf))
        else:
            threshold = float(ordered_scores[allowed[-1]])
        return dict(threshold=threshold, fp_budget=int(fp_budget),
                    **metric(np.isfinite(candidate_scores) & (candidate_scores >= threshold)))

    base = metric(base_hits)
    attr = metric(attr_hits)
    for system, actual in [('gptcache', base), ('attrsc', attr)]:
        expected = summary['systems'][system]['metrics']
        for key in ['decisions', 'tp', 'fn', 'fp', 'tn', 'hits']:
            assert actual[key] == expected[key], (system, key)
    accounting_path = folder / 'high_level_metrics.json'
    if accounting_path.exists():
        saved = json.loads(accounting_path.read_text())['systems']
        for system, actual in [('gptcache', base), ('attrsc', attr)]:
            assert actual['avoided_tokens'] == saved[system]['generation_avoided_tokens']
    else:
        saved = json.loads((ROOT / 'analysis/lmarena_hard_negative_pareto/token_accounting.json').read_text())
        for system, actual in [('gptcache', base), ('attrsc', attr)]:
            assert actual['avoided_tokens'] == saved['generation_avoided_tokens'][system]

    lost = base_hits & ~attr_hits
    lost_tp = lost & labels
    removed_fp = lost & ~labels
    loss = dict(
        fewer_hits=int(lost.sum()), lost_true_positives=int(lost_tp.sum()),
        removed_false_positives=int(removed_fp.sum()),
        total_gate_rejects=int((~gate_pass).sum()),
        total_positive_gate_rejects=int((~gate_pass & labels).sum()),
        lost_true_positive_tokens=int(tokens[lost_tp].sum()),
        removed_false_positive_tokens=int(tokens[removed_fp].sum()),
        lost_true_positive_share_of_baseline_tp=int(lost_tp.sum()) / base['tp'],
        lost_true_positive_share_of_attrsc_fn=int(lost_tp.sum()) / attr['fn'],
        token_savings_loss_relative=(base['avoided_tokens'] - attr['avoided_tokens']) / base['avoided_tokens'],
        true_positive_token_loss_relative=int(tokens[lost_tp].sum()) / base['true_positive_tokens'],
        fpr_reduction_relative=(base['fpr'] - attr['fpr']) / base['fpr'],
        fpr_reduction_pp=100*(base['fpr'] - attr['fpr']),
        loss_tokens_per_event=base['tokens_per_event'] - attr['tokens_per_event'],
    )
    assert loss['fewer_hits'] == loss['lost_true_positives'] + loss['removed_false_positives']
    assert base['avoided_tokens'] - attr['avoided_tokens'] == loss['lost_true_positive_tokens'] + loss['removed_false_positive_tokens']
    effective_attr_scores = np.where(gate_pass, attr_scores, np.nan)
    sweep = []
    for threshold in [.80,.81,.82,.83,.84,.85,.86,.87,.88,.89,.90,.92,.95]:
        for system, replay_scores in [('gptcache', scores), ('attrsc', effective_attr_scores)]:
            sweep.append(dict(system=system, threshold=threshold,
                              **metric(np.isfinite(replay_scores) & (replay_scores >= threshold))))
    slices = {}
    for group, mask in [('unambiguous', ~ambiguity), ('ambiguous', ambiguity)]:
        slices[group] = dict(events=int(mask.sum()), lost_tp=int((lost_tp & mask).sum()),
                             removed_fp=int((removed_fp & mask).sum()),
                             lost_tp_tokens=int(tokens[lost_tp & mask].sum()),
                             removed_fp_tokens=int(tokens[removed_fp & mask].sum()))

    result = dict(source=str(folder), data_dir=data_name, provenance=provenance,
                  baseline=base, attrsc=attr, loss=loss, slices=slices,
                  gptcache_at_attrsc_fp_budget=budget_replay(scores, attr['fp']),
                  attrsc_at_gptcache_fp_budget=budget_replay(effective_attr_scores, base['fp']),
                  total_uncached_generation_tokens=int(tokens.sum()),
                  score_max_difference=score_difference,
                  caveat='Thresholds calibrated and evaluated on the same recorded dataset; descriptive replay, not held-out performance. Both pair directions and shared queries are dependent observations.',
                  sweep=sweep)
    with (OUT / f'{data_name}_threshold_sweep.csv').open('w') as file:
        writer = csv.DictWriter(file, fieldnames=list(sweep[0]))
        writer.writeheader(); writer.writerows(sweep)
    # Retain bounded, deterministically ordered lost-TP examples for optional gate diagnosis.
    examples = np.flatnonzero(lost_tp)
    examples = examples[np.argsort(-tokens[examples], kind='stable')[:10]]
    result['largest_lost_tp_examples'] = [dict(trial_id=trial_ids[i], warm_query_id=int(warm_ids[i]), test_query_id=int(query_ids[i]), tokens=int(tokens[i]), cosine=float(scores[i])) for i in examples]
    print(json.dumps({k:v for k,v in result.items() if k not in ['sweep','provenance','largest_lost_tp_examples']}, indent=2), flush=True)
    return result


if __name__ == '__main__':
    results = {}
    for folder, data_name in [('attrsc_lmarena_six_caches', 'attrsc_LMArena'), ('lmarena_hard_negative_caches', 'vCache_LMArenaHardNegatives')]:
        results[data_name] = analyze(folder, data_name)
        (OUT / 'metrics.json').write_text(json.dumps(results, indent=2) + '\n')
