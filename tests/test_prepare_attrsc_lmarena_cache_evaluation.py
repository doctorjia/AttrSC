from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.eval_lmarena_hard_negative_caches import (
    load_primary_pairs,
    load_queries,
    prepared_benchmark,
    validate_prepared_data,
)
from scripts.prepare_attrsc_lmarena_cache_evaluation import prepare_evaluation


def _write_source(path: Path) -> None:
    path.mkdir(parents=True)
    queries = pa.table(
        {
            "id": pa.array([0, 1, 2], type=pa.int64()),
            "prompt": ["same intent a", "same intent b", "different answer"],
            "response_gpt-4.1-nano": ["answer", "answer", "other"],
            "source_row_id": pa.array([10, 20, 30], type=pa.int64()),
            "source_occurrence_count": pa.array([1, 2, 1], type=pa.int32()),
        }
    )
    pairs = pa.table(
        {
            "pair_id": pa.array([0, 1], type=pa.int64()),
            "query_id_1": pa.array([0, 1], type=pa.int64()),
            "query_id_2": pa.array([1, 2], type=pa.int64()),
            "source_row_id_1": pa.array([10, 20], type=pa.int64()),
            "source_row_id_2": pa.array([20, 30], type=pa.int64()),
            "query_sim": pa.array([0.91, 0.83], type=pa.float32()),
            "answer_sim": pa.array([0.95, 0.40], type=pa.float32()),
            "is_equivalent": [True, False],
        }
    )
    pq.write_table(queries, path / "train.parquet")
    pq.write_table(pairs, path / "semantic_pairs.parquet")
    (path / "dataset_manifest.json").write_text(
        json.dumps(
            {
                "embedding_model": "qwen3-embedding:8b",
                "unique_query_count": 3,
                "unique_semantic_pair_count": 2,
                "equivalent_pair_count": 1,
                "non_equivalent_pair_count": 1,
            }
        ),
        encoding="utf-8",
    )


def test_prepare_evaluation_is_lossless_and_accepted_by_six_cache_driver(
    tmp_path: Path,
) -> None:
    source = tmp_path / "AnswerReuse-Arena"
    evaluation = source / "evaluation"
    _write_source(source)

    manifest = prepare_evaluation(source, evaluation)

    assert manifest["benchmark"] == "AnswerReuse-Arena-unique-semantic-pairs"
    assert manifest["counts"]["unique_queries"] == 3
    assert manifest["counts"]["primary_evaluable_query_pairs"] == 2
    assert manifest["counts"]["primary_equivalent_pairs"] == 1
    assert manifest["counts"]["primary_non_equivalent_pairs"] == 1
    assert prepared_benchmark(evaluation) == "AnswerReuse-Arena-unique-semantic-pairs"

    validated = validate_prepared_data(evaluation)
    assert validated == manifest
    queries = load_queries(evaluation)
    assert queries[1].prompt == "same intent b"
    assert queries[1].canonical_answer == "answer"
    assert queries[1].has_answer_ambiguity is False
    pairs = load_primary_pairs(evaluation, answer_policy="all")
    assert [(pair.query_id_low, pair.query_id_high, pair.label) for pair in pairs] == [
        (0, 1, 1),
        (1, 2, 0),
    ]

    ground_truth = pq.read_table(evaluation / "pair_ground_truth.parquet")
    assert ground_truth["query_sim"].to_pylist() == pairs_query_sim(source)
    assert ground_truth["answer_sim"].to_pylist() == pairs_answer_sim(source)


def pairs_query_sim(source: Path) -> list[float]:
    return pq.read_table(source / "semantic_pairs.parquet", columns=["query_sim"])[
        "query_sim"
    ].to_pylist()


def pairs_answer_sim(source: Path) -> list[float]:
    return pq.read_table(source / "semantic_pairs.parquet", columns=["answer_sim"])[
        "answer_sim"
    ].to_pylist()
