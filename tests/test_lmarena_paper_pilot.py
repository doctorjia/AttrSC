"""Budget denominators and overlapping-task sampling must not invent precision."""
import pytest
import json
from benchmarks.lmarena_paper.cli import frozen_tokenizer_directory
from benchmarks.lmarena_paper.freeze import record
from scripts.pilot_attrsc_lmarena_paper import lines

from scripts.budget_attrsc_lmarena_pilot import annotation_scenarios, storage_projection, union_probability, workload_counts


def test_budget_does_not_multiply_common_baseline_or_three_epsilon_calibration():
    counts = workload_counts(8542, 34030)
    assert counts['calibration_events'] == 2460096
    assert counts['main_test_events_upper'] == 2450160
    assert counts['common_no_cache_events'] == 102090
    assert workload_counts(8542, 34030, 20)['calibration_trajectories'] == 480


def test_overlap_uses_true_union_inclusion_probability():
    strata = {'a': {'shared', 'x'}, 'b': {'shared', 'y', 'z', 'w'}}
    assert union_probability('shared', strata, {'a': 1, 'b': 1}) == pytest.approx(.625)
    assert union_probability('x', strata, {'a': 1, 'b': 1}) == .5
    assert union_probability('shared', strata, {'a': 2, 'b': 1}) == 1


def test_human_precision_remains_a_scenario_without_real_reviews():
    result = annotation_scenarios()
    assert result['status'] == 'SCENARIOS_ONLY_PENDING_HUMANS'
    assert result['risk_independent_hit_counts_p_001']['0.005'] == 1522
    assert result['paired_quality_counts_half_width_0005_by_assumed_variance']['0.05'] == 7684


def test_storage_preserves_model_fixed_cost_instead_of_multiplying_it_by_requests():
    points = [(100, 1000 + 100 * 20), (600, 1000 + 600 * 20), (1000, 1000 + 1000 * 20)]
    projection = storage_projection(points, 34030, 10)
    assert projection['fixed_bytes'] == pytest.approx(1000)
    assert projection['bytes'] == pytest.approx(1.3 * (1000 + 34030 * 30))


def test_jsonl_preserves_unicode_separators_and_ignores_only_an_uncommitted_tail(tmp_path):
    path = tmp_path / 'trace.jsonl'
    rows = [{'answer': 'a\u0085b\u2028c\u2029d'}, {'position': 2}]
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows) + '{"partial":')
    assert lines(path) == rows


def test_tokenizer_identity_resolves_named_snapshot_and_rejects_change(tmp_path):
    blobs = tmp_path / 'model' / 'blobs'
    snapshot = tmp_path / 'model' / 'snapshots' / 'frozen-revision'
    blobs.mkdir(parents=True)
    snapshot.mkdir(parents=True)
    (blobs / 'hash').write_text('{}')
    (snapshot / 'tokenizer.json').symlink_to(blobs / 'hash')
    (tmp_path / 'dataset_manifest.json').write_text(json.dumps({'tokenizer_files': [record(snapshot / 'tokenizer.json')]}))
    (tmp_path / 'protocol.json').write_text(json.dumps({'baseline': {'tokenizer_revision': 'frozen-revision'}}))
    assert frozen_tokenizer_directory(tmp_path) == snapshot
    (blobs / 'hash').write_text('{"changed":true}')
    with pytest.raises(ValueError, match='differs from frozen'):
        frozen_tokenizer_directory(tmp_path)
