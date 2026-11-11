from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.eval_lmarena_hard_negative_caches import (
    AttrSCPairSystem,
    Confusion,
    CortexPairSystem,
    GenCachePairSystem,
    GPTCachePairSystem,
    KritesPairSystem,
    PairRecord,
    PrecomputedEncoder,
    QueryRecord,
    VCachePairSystem,
    aggregate,
    _compact_embedding_text,
    build_trials,
    compute_high_level_metrics,
    run_system,
    select_pairs,
    summarize_trace,
)


class _YesLLM:
    def __init__(self) -> None:
        self.calls = 0

    def generate(self, *_: object, **__: object) -> SimpleNamespace:
        self.calls += 1
        return SimpleNamespace(text="YES", usage={})


def _encoder() -> PrecomputedEncoder:
    texts = [
        "What is the capital of France?",
        "Which city is France's capital?",
        "What is two plus two?",
        "Describe a black hole.",
        "Paris",
        "Four",
        "A dense astronomical object",
    ]
    vectors = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.99, 0.1, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.2, 0.8, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return PrecomputedEncoder(texts, vectors)


def test_confusion_summary_and_trace_reconciliation() -> None:
    confusion = Confusion()
    assert confusion.add(label=1, hit=True) == "tp"
    assert confusion.add(label=1, hit=False) == "fn"
    assert confusion.add(label=0, hit=True) == "fp"
    assert confusion.add(label=0, hit=False) == "tn"
    assert confusion.summary()["balanced_accuracy"] == 0.5

    records = [
        {
            "trial_id": f"trial-{index}",
            "direction": "low-to-high",
            "ground_truth_label": label,
            "predicted_hit": hit,
            "outcome": outcome,
            "latency_seconds": 0.1,
            "score": 0.9,
            "has_answer_ambiguity": False,
            "details": {},
        }
        for index, (label, hit, outcome) in enumerate(
            [(1, True, "tp"), (1, False, "fn"), (0, True, "fp"), (0, False, "tn")]
        )
    ]
    assert summarize_trace(records)["metrics"]["decisions"] == 4


def test_high_level_metrics_use_event_denominator_and_fp_over_negatives() -> None:
    records = [
        {
            "trial_id": f"trial-{index}",
            "direction": "low-to-high",
            "test_query_id": index,
            "ground_truth_label": label,
            "predicted_hit": hit,
            "outcome": outcome,
            "latency_seconds": 0.1,
            "score": 0.9,
            "has_answer_ambiguity": False,
            "details": {},
            "llm_usage": {"total_tokens": usage},
        }
        for index, (label, hit, outcome, usage) in enumerate(
            [
                (1, True, "tp", 2),
                (1, False, "fn", 1),
                (0, True, "fp", 3),
                (0, False, "tn", 0),
            ]
        )
    ]
    summary = summarize_trace(records)
    metrics = compute_high_level_metrics(
        records,
        summary,
        {0: 10, 1: 20, 2: 30, 3: 40},
        cache_construction_tokens=4,
    )
    assert metrics == {
        "generation_avoided_tokens": 40,
        "correct_hit_avoided_tokens": 10,
        "incorrect_hit_avoided_tokens": 30,
        "judge_tokens": 6,
        "cache_construction_tokens": 4,
        "net_saved_tokens": 0,
        "evaluated_query_events": 4,
        "net_tokens_saved_per_evaluated_query": 0.0,
        "fpr": 0.5,
    }


def test_embedding_compaction_is_bounded_and_preserves_both_ends() -> None:
    text = "A" * 100 + "middle" + "Z" * 100
    compacted = _compact_embedding_text(text, 80)
    assert len(compacted) == 80
    assert compacted.startswith("A")
    assert compacted.endswith("Z")
    assert "middle truncated" in compacted
    assert _compact_embedding_text("short", 80) == "short"


def test_pair_selection_direction_and_sharding_are_deterministic() -> None:
    queries = {
        index: QueryRecord(index, f"q{index}", f"a{index}", index == 3)
        for index in range(5)
    }
    pairs = [
        PairRecord(0, 1, 0, 1),
        PairRecord(1, 2, 1, 1),
        PairRecord(2, 3, 0, 1),
        PairRecord(3, 4, 1, 1),
    ]
    selected = select_pairs(
        pairs,
        queries=queries,
        answer_policy="unambiguous",
        max_pairs=0,
        sampling="natural",
        seed=42,
    )
    assert selected == pairs[:2]
    shard_0 = build_trials(selected, direction="both", shard_index=0, num_shards=2)
    shard_1 = build_trials(selected, direction="both", shard_index=1, num_shards=2)
    assert {trial.global_index for trial in shard_0} == {0, 2}
    assert {trial.global_index for trial in shard_1} == {1, 3}
    assert {trial.trial_id for trial in shard_0}.isdisjoint(
        {trial.trial_id for trial in shard_1}
    )


def test_all_six_pair_systems_follow_native_single_anchor_behavior() -> None:
    pytest.importorskip("vcache")
    encoder = _encoder()
    llm = _YesLLM()
    warm = QueryRecord(0, "What is the capital of France?", "Paris", False)
    test = QueryRecord(1, "Which city is France's capital?", "Paris", False)
    systems = [
        GPTCachePairSystem(encoder=encoder, threshold=0.85),
        CortexPairSystem(encoder=encoder, threshold=0.85, llm=llm),
        KritesPairSystem(
            encoder=encoder,
            threshold=0.85,
            sigma_min=0.82,
            llm=llm,
        ),
        GenCachePairSystem(
            encoder=encoder,
            threshold=0.85,
            llm=llm,
            min_examples=4,
            max_reflections=1,
            upstream_guard_semantics=False,
        ),
        VCachePairSystem(
            encoder=encoder,
            threshold=0.85,
            policy="verified",
            delta=0.02,
            minimum_observations_to_exploit=0,
        ),
        AttrSCPairSystem(
            encoder=encoder,
            threshold=0.85,
            missing_attribute_policy="compatible",
            gate_profile="typed",
        ),
    ]
    try:
        decisions = [system.decide(warm, test) for system in systems]
    finally:
        for system in systems:
            system.close()

    assert [decision.hit for decision in decisions] == [True, True, True, False, True, True]
    assert llm.calls == 1


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_tiny_prepared_data(data_dir: Path) -> None:
    data_dir.mkdir(parents=True)
    query_table = pa.Table.from_pylist(
        [
            {
                "query_id": 0,
                "prompt": "What is the capital of France?",
                "canonical_answer": "Paris",
                "has_answer_ambiguity": False,
            },
            {
                "query_id": 1,
                "prompt": "Which city is France's capital?",
                "canonical_answer": "Paris",
                "has_answer_ambiguity": False,
            },
            {
                "query_id": 2,
                "prompt": "What is two plus two?",
                "canonical_answer": "Four",
                "has_answer_ambiguity": False,
            },
            {
                "query_id": 3,
                "prompt": "Describe a black hole.",
                "canonical_answer": "A dense astronomical object",
                "has_answer_ambiguity": False,
            },
        ]
    )
    consensus_schema = pa.schema(
        [
            ("query_id_low", pa.int64()),
            ("query_id_high", pa.int64()),
            ("evidence_pair_count", pa.int64()),
            ("ground_truth_label", pa.int8()),
            ("is_self_pair", pa.bool_()),
            ("is_primary_evaluable", pa.bool_()),
        ]
    )
    consensus_table = pa.Table.from_pylist(
        [
            {
                "query_id_low": 0,
                "query_id_high": 1,
                "evidence_pair_count": 1,
                "ground_truth_label": 1,
                "is_self_pair": False,
                "is_primary_evaluable": True,
            },
            {
                "query_id_low": 2,
                "query_id_high": 3,
                "evidence_pair_count": 1,
                "ground_truth_label": 0,
                "is_self_pair": False,
                "is_primary_evaluable": True,
            },
        ],
        schema=consensus_schema,
    )
    tables = {
        "queries.parquet": query_table,
        "query_answer_variants.parquet": pa.table({"query_id": [0, 1, 2, 3]}),
        "pair_ground_truth.parquet": pa.table({"pair_id": [10, 20]}),
        "query_pair_consensus.parquet": consensus_table,
    }
    outputs = {}
    for name, table in tables.items():
        path = data_dir / name
        pq.write_table(table, path)
        outputs[name] = {"rows": table.num_rows, "sha256": _sha256(path)}
    (data_dir / "manifest.json").write_text(
        json.dumps({"counts": {}, "outputs": outputs}), encoding="utf-8"
    )


def _write_tiny_shared(data_dir: Path, shared_dir: Path) -> None:
    shared_dir.mkdir(parents=True)
    encoder = _encoder()
    texts = list(encoder._vectors)
    vectors = np.stack([encoder._vectors[text] for text in texts])
    texts_path = shared_dir / "texts.json"
    vectors_path = shared_dir / "vectors.npy"
    texts_path.write_text(json.dumps(texts), encoding="utf-8")
    np.save(vectors_path, vectors, allow_pickle=False)
    manifest = {
        "queries_sha256": _sha256(data_dir / "queries.parquet"),
        "texts_sha256": _sha256(texts_path),
        "vectors_sha256": _sha256(vectors_path),
        "embedding": {"model": "test", "dimension": 3},
        "selection": {
            "max_pairs": 0,
            "sampling": "natural",
            "answer_policy": "all",
            "seed": 42,
        },
    }
    (shared_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_end_to_end_gptcache_run_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_dir = tmp_path / "data"
    shared_dir = tmp_path / "shared"
    out_dir = tmp_path / "results"
    _write_tiny_prepared_data(data_dir)
    _write_tiny_shared(data_dir, shared_dir)

    class _NoopCountingLLM:
        def __init__(self, **_: object) -> None:
            pass

        @staticmethod
        def summary() -> dict[str, int]:
            return {"calls": 0}

        @staticmethod
        def close() -> None:
            return None

    monkeypatch.setattr(
        "scripts.eval_lmarena_hard_negative_caches.CountingOllamaLLM",
        _NoopCountingLLM,
    )
    args = SimpleNamespace(
        system="gptcache",
        data_dir=data_dir,
        shared_dir=shared_dir,
        out_dir=out_dir,
        threshold=0.85,
        direction="both",
        answer_policy="all",
        sampling="natural",
        max_pairs=0,
        seed=42,
        shard_index=0,
        num_shards=1,
        checkpoint_every=1,
        overwrite=False,
        ollama_url="http://unused",
        generation_model="test",
        max_new_tokens=1,
        gencache_min_examples=1,
        gencache_max_reflections=1,
        gencache_upstream_guard_semantics=False,
        krites_sigma_min=0.82,
        vcache_policy="verified",
        vcache_delta=0.02,
        vcache_min_observations=0,
        missing_attribute_policy="compatible",
        gate_profile="typed",
    )
    run_system(args)
    summary_path = out_dir / "gptcache" / "full" / "summary.json"
    first = json.loads(summary_path.read_text())
    assert first["metrics"]["tp"] == 2
    assert first["metrics"]["tn"] == 2
    assert first["complete"] is True

    run_system(args)
    resumed = json.loads(summary_path.read_text())
    assert resumed["resume"]["new_trials_this_invocation"] == 0
    assert resumed["completed_trials"] == 4

    monkeypatch.setattr(
        "scripts.eval_lmarena_hard_negative_caches.load_generation_token_counts",
        lambda *_args, **_kwargs: (
            {0: 10, 1: 20, 2: 30, 3: 40},
            {"prepared_unique_queries": 4},
        ),
    )
    aggregate(
        SimpleNamespace(
            out_dir=out_dir,
            systems=["gptcache"],
            allow_incomplete=False,
        )
    )
    combined = json.loads((out_dir / "summary_all.json").read_text())
    assert combined["strictly_comparable_trial_sets"] is True
    assert combined["systems"]["gptcache"]["metrics"]["decisions"] == 4
    assert combined["systems"]["gptcache"]["high_level_metrics"]["fpr"] == 0.0
    assert (out_dir / "high_level_metrics.json").exists()


def test_krites_grey_zone_judge_differs_from_gptcache_threshold() -> None:
    warm_text = "warm query"
    grey_text = "grey-zone paraphrase"
    answer = "cached answer"
    grey_cosine = 0.83
    encoder = PrecomputedEncoder(
        [warm_text, grey_text, answer],
        np.asarray(
            [
                [1.0, 0.0],
                [grey_cosine, np.sqrt(1.0 - grey_cosine**2)],
                [0.0, 1.0],
            ],
            dtype=np.float32,
        ),
    )
    warm = QueryRecord(0, warm_text, answer, False)
    test = QueryRecord(1, grey_text, answer, False)
    llm = _YesLLM()
    gptcache = GPTCachePairSystem(encoder=encoder, threshold=0.85)
    krites = KritesPairSystem(
        encoder=encoder,
        threshold=0.85,
        sigma_min=0.82,
        llm=llm,
    )

    assert gptcache.decide(warm, test).hit is False
    decision = krites.decide(warm, test)
    assert decision.hit is True
    assert decision.details["stage"] == "judge_accept"
    assert llm.calls == 1
