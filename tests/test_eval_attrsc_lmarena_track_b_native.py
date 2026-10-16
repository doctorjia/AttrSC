from __future__ import annotations

import numpy as np
import pytest

from baseline.gencache import GenCacheWrapper
from scripts.eval_attrsc_lmarena_track_b_native import (
    Confusion,
    EquivalenceGraph,
    _round_summary,
    endpoint_ids,
    equivalent_neighbor_csr,
    shuffled_orders,
)


def test_global_orders_are_reproducible_complete_permutations() -> None:
    ids = [2, 4, 7, 11, 19, 23]
    first = shuffled_orders(ids, [42, 43, 44])
    second = shuffled_orders(ids, [42, 43, 44])

    for seed in (42, 43, 44):
        assert first[seed].tolist() == second[seed].tolist()
        assert sorted(first[seed].tolist()) == ids
    assert first[42].tolist() != first[43].tolist()


def test_endpoint_selection_and_equivalent_neighbor_graph() -> None:
    rows = [
        {"query_id_1": 2, "query_id_2": 4, "is_equivalent": True},
        {"query_id_1": 4, "query_id_2": 7, "is_equivalent": False},
        {"query_id_1": 7, "query_id_2": 11, "is_equivalent": True},
    ]
    ids = endpoint_ids(rows)
    indptr, indices, positive_edges = equivalent_neighbor_csr(ids, rows)
    vectors = np.eye(4, dtype=np.float32)
    graph = EquivalenceGraph(np.asarray(ids), indptr, indices, vectors)

    assert ids == [2, 4, 7, 11]
    assert positive_edges == 2
    assert graph.best_available(2, set()) == (None, None)
    candidate, similarity = graph.best_available(2, {4, 7})
    assert candidate == 4
    assert similarity == pytest.approx(0.0)
    assert graph.best_available(4, {7}) == (None, None)


def test_operational_confusion_and_high_level_cost_definition() -> None:
    confusion = Confusion()
    outcomes = [
        confusion.add_operational(
            hit=True, returned_answer_correct=True, reusable_answer_available=True
        ),
        confusion.add_operational(
            hit=True, returned_answer_correct=False, reusable_answer_available=False
        ),
        confusion.add_operational(
            hit=False, returned_answer_correct=None, reusable_answer_available=True
        ),
        confusion.add_operational(
            hit=False, returned_answer_correct=None, reusable_answer_available=False
        ),
    ]
    candidate = Confusion(tp=1, fn=1, fp=1, tn=1)
    records = [
        {
            "query_id": index,
            "predicted_hit": index < 2,
            "returned_answer_correct": value,
            "operational_outcome": outcome,
            "stream_decile": index + 1,
            "event_index": index + 1,
            "construction_tokens_before": 3 if index == 0 else 10,
            "construction_tokens_after": 10 if index == 0 else 10,
        }
        for index, (value, outcome) in enumerate(
            zip([True, False, None, None], outcomes, strict=True)
        )
    ]
    summary = _round_summary(
        records=records,
        operational=confusion,
        candidate=candidate,
        token_counts={0: 100, 1: 50, 2: 25, 3: 10},
        construction_tokens=40,
    )

    assert confusion.summary()["fpr"] == pytest.approx(0.5)
    assert summary["high_level_metrics"] == {
        "generation_avoided_tokens": 150,
        "judge_tokens": 0,
        "cache_construction_tokens": 40,
        "net_saved_tokens": 110,
        "evaluated_query_events": 4,
        "net_tokens_saved_per_evaluated_query": 27.5,
        "fpr": 0.5,
    }


class _TinyEncoder:
    def __init__(self) -> None:
        self.vectors = {
            "prompt-a": np.asarray([1.0, 0.0], dtype=np.float32),
            "prompt-b": np.asarray([0.99, 0.01], dtype=np.float32),
            "answer-a": np.asarray([0.0, 1.0], dtype=np.float32),
        }

    def encode(self, texts: str | list[str], **_: object) -> np.ndarray:
        if isinstance(texts, str):
            return self.vectors[texts]
        return np.stack([self.vectors[text] for text in texts])


def test_gencache_exposes_candidate_from_the_same_lookup() -> None:
    cache = GenCacheWrapper(
        capacity=0,
        prompt_sim=0.8,
        output_sim=0.75,
        sentence_model=_TinyEncoder(),
        min_examples=2,
        embed_outputs=True,
    )
    cache.insert("prompt-a", "answer-a")

    assert cache.lookup("prompt-b") is None
    assert cache.last_lookup_cluster_id == 0
    assert list(cache.last_lookup_entries) == ["prompt-a"]
