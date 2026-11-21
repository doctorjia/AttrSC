"""Physical optimizer-step budget survives model/checkpoint rollback and crashes."""
import hashlib
import json

import pytest

from benchmarks.lmarena_paper.step_budget import StepBudget


BINDING = {'method': 'mvr_cache_online', 'split': 'calibration', 'seed': 142, 'config': 'fixture'}


def test_settlement_charges_only_actual_work_and_resumption_keeps_it(tmp_path):
    path = tmp_path / 'physical-budget.json'
    budget = StepBudget(path, BINDING, 4096)
    token = budget.reserve(128)
    assert budget.charged_steps == 128 and budget.remaining == 3968
    budget.settle(token, 31)
    assert budget.charged_steps == 31 and budget.remaining == 4065
    resumed = StepBudget(path, BINDING, 4096)
    assert resumed.charged_steps == 31
    assert resumed.summary()['known_actual_steps'] == 31
    assert resumed.summary()['accounting_complete']


def test_unsettled_restart_forfeits_reservation_without_claiming_actual_work(tmp_path):
    path = tmp_path / 'budget.json'
    budget = StepBudget(path, BINDING, 256)
    known = budget.reserve(128)
    budget.settle(known, 40)
    interrupted = budget.reserve(128)
    resumed = StepBudget(path, BINDING, 256)
    assert resumed.summary() == {'limit': 256, 'charged_steps': 168, 'remaining': 88,
                                'known_actual_steps': 40, 'unknown_reserved_steps': 128,
                                'unsettled_reservations': 0, 'recovered_unknown_reservations': 1,
                                'accounting_complete': False}
    with pytest.raises(ValueError, match='recovered as unknown'):
        resumed.settle(interrupted, 0)
    assert StepBudget(path, BINDING, 256).summary() == resumed.summary()
    with pytest.raises(ValueError, match='exhausted'):
        resumed.reserve(128)
    resumed.settle(resumed.reserve(88), 88)
    assert resumed.remaining == 0


def test_checkpoint_rollback_cannot_refund_settled_steps(tmp_path):
    path = tmp_path / 'budget.json'
    budget = StepBudget(path, BINDING, 128)
    budget.settle(budget.reserve(128), 80)
    # The policy may restore an older checkpoint; physical work stays charged.
    restored_policy_optimizer_steps = 0
    budget = StepBudget(path, BINDING, 128)
    assert restored_policy_optimizer_steps == 0 and budget.remaining == 48
    budget.settle(budget.reserve(48), 48)
    with pytest.raises(ValueError, match='exhausted'):
        budget.reserve(1)


def test_settle_is_exactly_once_and_unknown_tokens_are_rejected(tmp_path):
    budget = StepBudget(tmp_path / 'budget.json', BINDING, 128)
    token = budget.reserve(128)
    budget.settle(token, 0)
    with pytest.raises(ValueError, match='already settled'):
        budget.settle(token, 0)
    with pytest.raises(ValueError, match='unknown'):
        budget.settle('missing', 0)
    assert budget.remaining == 128


@pytest.mark.parametrize('invalid', [-1, 1.5, float('nan'), float('inf'), True, '1', None])
def test_invalid_counts_cannot_change_budget(tmp_path, invalid):
    path = tmp_path / 'budget.json'
    with pytest.raises(ValueError):
        StepBudget(path, BINDING, invalid)
    budget = StepBudget(path, BINDING, 128)
    token = budget.reserve(64)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        budget.reserve(invalid)
    with pytest.raises(ValueError):
        budget.settle(token, invalid)
    assert path.read_bytes() == before


def test_reservation_bounds_and_zero_budget(tmp_path):
    budget = StepBudget(tmp_path / 'budget.json', BINDING, 128)
    for count in [0, 129]:
        with pytest.raises(ValueError):
            budget.reserve(count)
    token = budget.reserve(10)
    with pytest.raises(ValueError, match='exceed reservation'):
        budget.settle(token, 11)
    assert budget.charged_steps == 10
    empty = StepBudget(tmp_path / 'empty.json', BINDING, 0)
    with pytest.raises(ValueError, match='exhausted'):
        empty.reserve(1)


def test_identity_or_limit_mismatch_fails_closed_without_modifying_file(tmp_path):
    path = tmp_path / 'budget.json'
    StepBudget(path, BINDING, 128).reserve(128)
    before = path.read_bytes()
    for binding, limit in [({**BINDING, 'seed': 143}, 128), (BINDING, 129),
                           ({**BINDING, 'seed': True}, 128)]:
        with pytest.raises(ValueError, match='mismatch'):
            StepBudget(path, binding, limit)
        assert path.read_bytes() == before


@pytest.mark.parametrize('contents', ['{', '{}', 'null', '{"payload":{},"payload":{},"sha256":"x"}'])
def test_malformed_ledger_is_never_reset(tmp_path, contents):
    path = tmp_path / 'budget.json'
    path.write_text(contents)
    with pytest.raises(ValueError, match='invalid step budget ledger'):
        StepBudget(path, BINDING, 128)
    assert path.read_text() == contents


def test_checksum_and_semantic_corruption_fail_closed(tmp_path):
    path = tmp_path / 'budget.json'
    token = StepBudget(path, BINDING, 128).reserve(128)
    envelope = json.loads(path.read_text())
    envelope['payload']['reservations'][token]['reserved_steps'] = 129
    path.write_text(json.dumps(envelope))
    with pytest.raises(ValueError, match='checksum'):
        StepBudget(path, BINDING, 128)
    canonical = json.dumps(envelope['payload'], sort_keys=True, separators=(',', ':'), allow_nan=False)
    envelope['sha256'] = hashlib.sha256(canonical.encode()).hexdigest()
    path.write_text(json.dumps(envelope))
    with pytest.raises(ValueError, match='exceeds limit'):
        StepBudget(path, BINDING, 128)


def test_atomic_write_failure_poisoned_object_requires_reopen(tmp_path, monkeypatch):
    from benchmarks.lmarena_paper import step_budget
    path = tmp_path / 'budget.json'
    budget = StepBudget(path, BINDING, 128)
    real_atomic_json = step_budget.atomic_json

    def replace_then_fail(path, value):
        real_atomic_json(path, value)
        raise OSError('simulated failure after replacement')

    monkeypatch.setattr(step_budget, 'atomic_json', replace_then_fail)
    with pytest.raises(OSError, match='simulated'):
        budget.reserve(128)
    with pytest.raises(RuntimeError, match='reopen'):
        budget.reserve(1)
    monkeypatch.setattr(step_budget, 'atomic_json', real_atomic_json)
    resumed = StepBudget(path, BINDING, 128)
    assert resumed.remaining == 0
    assert resumed.summary()['unknown_reserved_steps'] == 128
