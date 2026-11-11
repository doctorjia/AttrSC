import json
import sqlite3

import pytest

from benchmarks.lmarena_paper.contracts import JudgeTask
from scripts.collect_attrsc_calibration_pool import Pool
from scripts.profile_attrsc_audit_pool import pilot_cost_scenarios, profile


def pool_fixture(tmp_path):
    path = tmp_path / 'pool.sqlite'
    pool = Pool(path, {'schema_version': 2, 'registration_id': 'test-only'})
    ref = JudgeTask('相同问题\u2028', '[]', '', '', '共同答案')
    other = JudgeTask('相同问题\u2028', '[]', '', '', '另一个答案')
    with pool.db:
        pool.task(ref, 'source-a')
        pool.task(other, 'source-a')
        rows = []
        for seed in (142,143,144):
            for position in (0,1):
                rows.append((f'common:{seed}:{position}', 'common_no_cache', ref.task_id,
                    'source-a','no_cache',None,seed,position,position+10,'reference',7,'{}'))
        for method in ('gptcache','filtered_gptcache'):
            for position in (0,1):
                answer = other if method=='gptcache' and position==1 else ref
                for role, task in (('served',answer),('paired_reference',ref)):
                    rows.append((f'{method}:{position}',role,task.task_id,'source-a',method,
                        'config',142,position,position+10,'miss' if position==0 else 'hit',7,'{}'))
        pool.db.executemany('INSERT INTO exposures VALUES(?,?,?,?,?,?,?,?,?,?,?,?)', rows)
    return pool, path, ref


def test_common_denominator_and_shared_task_cancellation_keep_event_weights(tmp_path):
    pool, path, ref = pool_fixture(tmp_path)
    changes = pool.db.total_changes
    result = profile(pool.db)
    assert result['reference_denominator']['N'] == 6
    assert result['reference_denominator']['B'] == 42
    assert result['reference_denominator']['paired_reference_exposures_excluded'] == 4
    assert result['paired_quality'] == {'served_events':4, 'identical_task_pairs_cancel_exactly':3,
        'different_task_pairs_require_paired_scoring':1}
    assert result['task_reuse_by_role']['served'] == {'exposures':4,'unique_tasks':2,'max_task_multiplicity':3}
    assert len(result['observed_served_strata']) == 4
    assert result['task_source_groups']==1 and result['max_unique_tasks_per_source']==2
    assert len(result['methods_not_yet_present']) == 6
    assert result['model_calls']==0 and not result['formal_sample_frozen']
    assert pool.db.total_changes==changes
    with sqlite3.connect(path.as_uri()+'?mode=ro',uri=True) as reader:
        reader.execute('PRAGMA query_only=ON')
        reader.execute('BEGIN')
        assert profile(reader) == result
        with pytest.raises(sqlite3.OperationalError):
            reader.execute('DELETE FROM tasks')


@pytest.mark.parametrize('mutation,message',[
    ("UPDATE exposures SET source_group_id='other' WHERE role='served'", 'source ownership'),
    ("DELETE FROM exposures WHERE role='paired_reference' AND event_id='gptcache:0'", 'unpaired'),
    ("UPDATE exposures SET baseline_tokens=999 WHERE role='paired_reference'", 'paired exposure identity'),
    ("UPDATE tasks SET payload_json='{}'", 'payload differs'),
    ("UPDATE exposures SET position=0 WHERE role='common_no_cache'", 'duplicate common'),
])
def test_corrupt_provenance_is_rejected_instead_of_reported_as_verified(tmp_path, mutation, message):
    pool, _, _ = pool_fixture(tmp_path)
    with pool.db: pool.db.execute(mutation)
    with pytest.raises(ValueError,match=message):
        profile(pool.db)


def test_pilot_scaling_keeps_cached_tokens_a_subset_and_currency_missing():
    receipt={'status':'VERIFIED','tasks':10,'receipt_id':'unit-only',
        'physical_usage':{'input_tokens':1000,'output_tokens':20,'cached_input_tokens':800,'web_actions':4},
        'roles':{'A':10,'B':10,'C_initial':2,'C_final':2},
        'J_usage':{'secondary_judge':{'input_tokens':200,'output_tokens':10}}}
    result=pilot_cost_scenarios(receipt,(1000,))
    scenario=result['scenarios'][0]
    assert scenario['Terra_input_tokens']==100000
    assert scenario['Terra_cached_input_tokens_subset']==80000
    assert scenario['Terra_role_executions_including_C_initial_and_C_final']==2400
    assert scenario['currency_cost'] is None
    assert 'No quota' in result['not_a_budget']
    receipt['status']='INCOMPLETE'
    with pytest.raises(ValueError,match='verified pilot'):
        pilot_cost_scenarios(receipt,(1000,))
