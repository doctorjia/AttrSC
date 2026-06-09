# tests/test_online_learner_v8.py
import random
import pytest
import numpy as np
from attrhc.cache.online_learner_v8 import _SignalLearner, PerEntryOnlineLearnerV8


def _make_learner_with_data(n_pos: int, n_neg: int) -> _SignalLearner:
    sl = _SignalLearner("cos")
    for _ in range(n_pos):
        sl.observations.append((round(random.uniform(0.88, 1.0), 3), 1))
    for _ in range(n_neg):
        sl.observations.append((round(random.uniform(0.50, 0.82), 3), 0))
    return sl


def test_signal_learner_cold_start_returns_uninformative():
    sl = _SignalLearner("cos")
    assert sl.predict_p_correct(0.9) == 0.5
    assert sl.predict_tau(0.9) == 1.0


def test_signal_learner_refit_requires_n6():
    sl = _SignalLearner("cos")
    # 3 pos + 2 neg = 5 obs < 6 → refit skipped
    for i in range(3):
        sl.observations.append((0.9, 1))
    for i in range(2):
        sl.observations.append((0.6, 0))
    sl._refit()
    assert sl.t_hat is None  # not fitted


def test_signal_learner_refit_succeeds_at_n6():
    sl = _make_learner_with_data(3, 3)  # 6 obs, both classes
    sl._refit()
    assert sl.t_hat is not None
    assert 0.0 <= sl.t_hat <= 1.0
    assert sl.gamma is not None and sl.gamma > 0
    assert sl.var_t is not None and sl.var_t >= 0.0


def test_signal_learner_predict_p_correct_monotone():
    sl = _make_learner_with_data(6, 6)
    sl._refit()
    assert sl.t_hat is not None
    # P(correct | high signal) > P(correct | low signal)
    assert sl.predict_p_correct(0.95) > sl.predict_p_correct(0.50)


def test_signal_learner_predict_tau_between_0_and_1():
    sl = _make_learner_with_data(6, 6)
    sl._refit()
    tau = sl.predict_tau(0.85)
    assert 0.0 <= tau <= 1.0


def test_cache_entry_has_v8_signal_learners():
    """CacheEntry should have learner_v8_cos/attr/pres as _SignalLearner instances."""
    from attrhc.cache.entry import CacheEntry
    from attrhc.cache.online_learner_v8 import _SignalLearner
    import numpy as np
    entry = CacheEntry(
        query="test", answer="ans",
        query_embedding=np.zeros(16, dtype=np.float32),
    )
    assert isinstance(entry.learner_v8_cos, _SignalLearner)
    assert isinstance(entry.learner_v8_attr, _SignalLearner)
    assert isinstance(entry.learner_v8_pres, _SignalLearner)
    assert entry.learner_v8_cos.signal_name == "cos"
    assert entry.learner_v8_attr.signal_name == "attr"
    assert entry.learner_v8_pres.signal_name == "pres"
    # Each starts empty
    assert entry.learner_v8_cos.observations == []
    assert entry.learner_v8_cos.t_hat is None


def test_per_entry_learner_v8_decide_cold_start_always_explore():
    """Any learner with n < 6 must always return EXPLORE."""
    from attrhc.cache.entry import CacheEntry
    import numpy as np
    learner = PerEntryOnlineLearnerV8()
    entry = CacheEntry(
        query="q", answer="a",
        query_embedding=np.zeros(16, dtype=np.float32),
    )
    # No observations → cold start
    for _ in range(50):
        action, _ = learner.decide(entry, (0.95, 0.8, 0.7))
        assert action == "EXPLORE", "cold start must always EXPLORE"


def test_per_entry_learner_v8_noisy_or_combination():
    """noisy-OR: P = 1 - Π(1 - P_k). With all P_k=1 → P=1.0."""
    from attrhc.cache.entry import CacheEntry
    import numpy as np
    learner = PerEntryOnlineLearnerV8()
    entry = CacheEntry(
        query="q", answer="a",
        query_embedding=np.zeros(16, dtype=np.float32),
    )
    # Inject enough data to fit all 3 learners
    for i in range(4):
        entry.learner_v8_cos.observations.append((0.92 + i * 0.01, 1))
        entry.learner_v8_attr.observations.append((0.80 + i * 0.01, 1))
        entry.learner_v8_pres.observations.append((0.75 + i * 0.01, 1))
    for i in range(3):
        entry.learner_v8_cos.observations.append((0.50 + i * 0.05, 0))
        entry.learner_v8_attr.observations.append((0.20 + i * 0.05, 0))
        entry.learner_v8_pres.observations.append((0.15 + i * 0.05, 0))
    for sl in (entry.learner_v8_cos, entry.learner_v8_attr, entry.learner_v8_pres):
        sl._refit()
    # High-confidence signals → should mostly EXPLOIT
    exploit_count = sum(
        1 for _ in range(200)
        if learner.decide(entry, (0.95, 0.90, 0.85))[0] == "EXPLOIT"
    )
    assert exploit_count > 100, "high signals should mostly EXPLOIT"
