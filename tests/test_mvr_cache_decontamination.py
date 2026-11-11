"""Decontamination must distinguish counterfactuals and preserve the frozen stream."""
from pathlib import Path
import json

import numpy as np
import pytest

from baseline.mvr_cache.question_families import question_families
from scripts.build_attrsc_lmarena_decontaminated import filtered_csr


def test_core_question_keys_preserve_relevant_conditions():
    assert 'count-r-in-strawberry' in question_families('How many Rs are in strawberry? First spell it out.')
    assert 'count-r-in-strawberry' not in question_families('How many r are in the phrase red strawberry?')
    assert 'compare-9-11-and-9-9' in question_families('Which is larger, 9.9 or 9.11?')
    assert 'compare-9-11-and-9-9' not in question_families('Which is larger, 9.99 or 9.11?')
    assert 'compare-9-11-and-9-9' not in question_families('Which Python version is larger: 9.9 or 9.11?')
    assert 'ten-sentences-final-word-apple' in question_families('Generate ten sentences ending in apple.')
    assert 'ten-sentences-final-word-apple' not in question_families('Generate eleven sentences ending in apple.')
    assert 'one-farmer-one-sheep-boat-capacity-two' in question_families('A farmer and one sheep cross a river in a boat with room for one human and one animal. Minimum trips?')
    assert 'one-farmer-one-sheep-boat-capacity-two' not in question_families('A farmer and two sheep cross a river in a boat. Minimum trips?')
    assert 'one-farmer-one-sheep-boat-capacity-two' not in question_families('A farmer and one sheep cross a river in a boat with room for one person or one animal. Minimum trips?')


def test_induced_graph_uses_original_ids_and_keeps_isolated_survivors():
    ids=np.asarray([3,8,21])
    pairs=[{'query_id_1':3,'query_id_2':8,'is_equivalent':True},
           {'query_id_1':8,'query_id_2':21,'is_equivalent':False}]
    offsets,neighbors,n=filtered_csr(ids,pairs)
    assert offsets.tolist()==[0,1,2,2]
    assert neighbors.tolist()==[8,3]
    assert n==1


def test_frozen_common_subset_covers_train_and_validation_and_exact_orders():
    root=Path(__file__).resolve().parents[1]
    dataset=root/'data/AnswerReuse-Arena_decontaminated_v1'
    if not (dataset/'dataset_manifest.json').exists():pytest.skip('Frozen local dataset not materialized')
    manifest=json.loads((dataset/'dataset_manifest.json').read_text())
    selected=np.load(dataset/'included_query_ids.npy',allow_pickle=False)
    excluded=np.load(dataset/'excluded_query_ids.npy',allow_pickle=False)
    original=np.load(root/'results/attrsc_lmarena_track_b_global/shared/query_ids.npy',allow_pickle=False)
    assert not set(selected)&set(excluded)
    assert set(selected)|set(excluded)==set(original)
    review=json.loads((root/'results/mvr_cache/fairness-audit-20261019/review_summary.json').read_text())
    assert set(review['confirmed_track_b_target_ids'])<=set(excluded)
    registry=json.loads((dataset/'family_registry.json').read_text())
    assert {r['split'] for rows in registry['active_exposed_families'].values() for r in rows}=={'train','val'}
    shared=Path(manifest['shared_dir'])
    for seed in (42,43,44):
        parent=np.load(root/f'results/attrsc_lmarena_track_b_global/shared/order_seed_{seed}.npy',allow_pickle=False)
        actual=np.load(shared/f'order_seed_{seed}.npy',allow_pickle=False)
        assert actual.tolist()==[int(i) for i in parent if i not in set(excluded)]
