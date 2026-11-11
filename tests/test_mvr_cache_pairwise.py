from __future__ import annotations

import numpy as np
import pytest

from baseline.mvr_cache.oracle import PairwiseAnswerOracle


def test_distinct_query_ids_can_reuse_an_answer_without_a_pair_table_edge():
    oracle = PairwiseAnswerOracle(np.array([10, 20, 30]), np.array([[1., 0], [1., 0], [0, 1.]], dtype=np.float32))
    assert oracle.correct(10, 20)
    assert not oracle.correct(10, 30)
    with pytest.raises(KeyError):
        oracle.correct(10, 99)
    assert oracle.calls == 0  # Scoring never counts as online feedback.


def test_native_explore_feedback_is_synchronous_and_exploit_has_no_oracle(monkeypatch):
    pytest.importorskip("tensordict")
    import torch
    from scripts.eval_mvr_cache_attrsc_lmarena import build_cache
    from vcache.vcache_policy.strategies.verified_splitter import _Action

    class Encoder:
        def get_embedding(self, text):
            return np.array([1., 0.01*len(text)], dtype=np.float32)

    class Splitter:
        device = torch.device("cpu")
        embedding_model = Encoder()

        def encode_text(self, text):
            vector = torch.from_numpy(self.embedding_model.get_embedding(text))
            return {"pooled_knn": vector, "pooled_no_cls": vector}

        def split_text_return_maxsim_tensor_from_encoded(self, enc):
            return enc["pooled_knn"].unsqueeze(0)

        def split_text_return_maxsim_tensor(self, text):
            return self.split_text_return_maxsim_tensor_from_encoded(self.encode_text(text))

    oracle = PairwiseAnswerOracle(np.array([0, 1, 2, 3]), np.array([[1.,0], [1.,0], [0,1.], [0,1.]], dtype=np.float32))
    cache, engine, policy = build_cache(Splitter(), oracle, capacity=16)
    try:
        # Force native action selection only; use the real metadata, HNSW and update code.
        monkeypatch.setattr(policy.bayesian, "select_action", lambda **_: _Action.EXPLORE)
        engine.set_next_response("answer A")
        hit, *_ = cache.infer_with_cache_info(prompt="a", id_set=0)
        assert not hit and oracle.calls == 0 and policy.cache.vector_db_size() == 1
        initial_observations = len(policy.cache.get_metadata(embedding_id=0).observations)
        engine.set_next_response("equivalent answer")
        hit, *_ = cache.infer_with_cache_info(prompt="bb", id_set=1)
        assert not hit and oracle.calls == 1 and policy.cache.vector_db_size() == 1
        metadata = policy.cache.get_metadata(embedding_id=0)
        assert len(metadata.observations) == initial_observations + 1
        assert metadata.observations[-1][1] == 1  # Visible before next query, without sleep.
        engine.set_next_response("different answer")
        hit, *_ = cache.infer_with_cache_info(prompt="ccc", id_set=2)
        assert not hit and oracle.calls == 2 and policy.cache.vector_db_size() == 2
        assert len(policy._mv_index._indexed_parents) == 2
        monkeypatch.setattr(policy.bayesian, "select_action", lambda **_: _Action.EXPLOIT)
        engine.set_next_response("must never be consulted")
        hit, *_ = cache.infer_with_cache_info(prompt="dddd", id_set=3)
        assert hit and oracle.calls == 2 and policy.cache.vector_db_size() == 2
        from vcache.vcache_policy.strategies.verified_splitter import VerifiedSplitterDecisionPolicy
        monkeypatch.setattr(VerifiedSplitterDecisionPolicy, "_select_nn_by_maxsim_with_query", lambda *a, **k: (None, None))
        with pytest.raises(RuntimeError, match="refusing a silent benchmark miss"):
            cache.infer_with_cache_info(prompt="failed score", id_set=3)
    finally:
        policy.close()


def test_adapter_matches_native_feedback_after_native_queue_drains():
    """Differentially check callback contents, observation rounding and insertion.

    Force the same action schedule to isolate feedback adaptation. Native action
    parity on the measured run is checked separately by the trace replay audit.
    """
    pytest.importorskip("tensordict")
    import torch
    from scripts.eval_mvr_cache_attrsc_lmarena import build_cache
    from vcache import VCache
    from vcache.vcache_policy.strategies.verified_splitter import VerifiedSplitterDecisionPolicy
    from vcache.vcache_policy.strategies.verified import _Action

    class Encoder:
        def get_embedding(self, text):
            return np.array([1., .01*len(text)], dtype=np.float32)

    class Splitter:
        device = torch.device("cpu")
        embedding_model = Encoder()

        def encode_text(self, text):
            vector = torch.from_numpy(self.embedding_model.get_embedding(text))
            return {"pooled_knn": vector, "pooled_no_cls": vector}

        def split_text_return_maxsim_tensor_from_encoded(self, enc):
            return enc["pooled_knn"].unsqueeze(0)

        def split_text_return_maxsim_tensor(self, text):
            return self.split_text_return_maxsim_tensor_from_encoded(self.encode_text(text))

    def replay(native):
        oracle = PairwiseAnswerOracle(np.arange(96), np.eye(3, dtype=np.float32)[np.arange(96)%3])
        cache, engine, policy = build_cache(Splitter(), oracle, capacity=128)
        if native:
            config = cache.vcache_config
            policy.close()
            policy = VerifiedSplitterDecisionPolicy(
                delta=.02, splitter=Splitter(), device="cpu", candidate_selection="multivector_top_k",
                candidate_k=10, use_cached_candidate_segments=True, mix_fullcos=True)
            cache = VCache(config=config, policy=policy)
            pool = policy.executor

            class AwaitSubmission:
                def submit(self, fn, *args):
                    future = pool.submit(fn, *args)
                    future.result()  # Submitted callback has reached the native queue.
                    return future

                def shutdown(self, wait=True):
                    return pool.shutdown(wait=wait)

            policy.executor = AwaitSubmission()
        snapshots = []
        try:
            for qid in range(96):
                action = _Action.EXPLOIT if qid > 8 and qid % 4 == 0 else _Action.EXPLORE
                policy.bayesian.select_action = lambda **_: action
                engine.set_next_response(f"answer-{qid%3}")
                hit, _, _, candidate = cache.infer_with_cache_info(prompt=f"query-{qid}", id_set=qid)
                policy.callback_queue.join()
                metadata = sorted(policy.cache.get_all_embedding_metadata_objects(), key=lambda m:m.embedding_id)
                snapshots.append((hit, candidate.id_set, oracle.calls,
                                  [(m.embedding_id,m.id_set,list(m.observations)) for m in metadata]))
        finally:
            if native:
                policy.shutdown()
            else:
                policy.close()
        assert any(s[0] for s in snapshots) and snapshots[-1][2] > 0
        return snapshots

    assert replay(native=True) == replay(native=False)
