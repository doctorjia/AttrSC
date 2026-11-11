from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.build_attrsc_lmarena_dataset import scan_semantic_neighbors, write_dataset


def _reference(path: Path) -> None:
    fields = [
        ("id", pa.int64()),
        ("prompt", pa.string()),
        ("ID_Set", pa.int64()),
        ("dataset_name", pa.string()),
        ("emb_text-embedding-3-large", pa.list_(pa.float32())),
        ("emb_text-embedding-3-large_lat", pa.float64()),
        ("emb_text-embedding-3-small", pa.list_(pa.float32())),
        ("emb_text-embedding-3-small_lat", pa.float64()),
        ("response_gpt-4o-mini", pa.string()),
        ("response_gpt-4o-mini_lat", pa.float64()),
        ("response_gpt-4.1-nano", pa.string()),
        ("response_gpt-4.1-nano_lat", pa.float64()),
        ("emb_gte", pa.list_(pa.float32())),
        ("emb_gte_lat", pa.float64()),
        ("emb_gte_ft", pa.list_(pa.float32())),
        ("emb_gte_ft_lat", pa.float64()),
        ("emb_e5_large_v2", pa.list_(pa.float32())),
        ("emb_e5_large_v2_lat", pa.float64()),
        ("emb_e5_large_v2_ft", pa.list_(pa.float32())),
        ("emb_e5_large_v2_ft_lat", pa.float64()),
    ]
    pq.write_table(pa.Table.from_arrays([pa.array([], type=t) for _, t in fields], names=[n for n, _ in fields]), path)


def test_scan_includes_all_pair_endpoints_without_answer_filter() -> None:
    vectors = np.asarray(
        [
            [1.0, 0.0],
            [0.9, math.sqrt(1.0 - 0.9**2)],
            [0.0, 1.0],
            [1.0, 0.0],
        ],
        dtype=np.float32,
    )

    scan = scan_semantic_neighbors(
        vectors, query_min=0.8, block_size=2
    )

    assert scan.pair_count == 3
    assert scan.degrees.tolist() == [2, 2, 0, 2]
    assert set(zip(scan.source_pair_id_1, scan.source_pair_id_2)) == {
        (0, 1), (0, 3), (1, 3)
    }
    assert np.allclose(scan.max_similarities[[0, 1, 3]], [1.0, 0.9, 1.0])
    assert scan.max_similarities[2] == -1.0


def test_write_dataset_exactly_deduplicates_endpoint_prompts(tmp_path: Path) -> None:
    source_path = tmp_path / "source.parquet"
    reference_path = tmp_path / "reference.parquet"
    output_dir = tmp_path / "AnswerReuse-Arena"
    pq.write_table(
        pa.table(
            {
                "question": ["same", "neighbor", "isolated", "same"],
                "answer": ["canonical", "peer", "unused", "duplicate answer"],
            }
        ),
        source_path,
    )
    _reference(reference_path)

    query_vectors = np.asarray(
        [[1.0, 0.0], [0.9, math.sqrt(1.0 - 0.9**2)], [0.0, 1.0], [1.0, 0.0]],
        dtype=np.float32,
    )
    # The canonical same/neighbor answers have cosine 0.6, so the pair is
    # retained but explicitly labeled non-equivalent.
    answer_vectors = np.asarray(
        [[1.0, 0.0], [0.6, 0.8], [0.0, 1.0], [1.0, 0.0]], dtype=np.float32
    )
    scan = scan_semantic_neighbors(query_vectors, query_min=0.8, block_size=2)
    manifest = write_dataset(
        source_path,
        reference_path,
        output_dir,
        scan=scan,
        query_vectors=query_vectors,
        answer_vectors=answer_vectors,
        query_min=0.8,
        answer_equivalence_min=0.8,
        embedding_model="test-model",
        source_sha256="source-hash",
    )

    rows = pq.read_table(output_dir / "train.parquet").to_pylist()
    assert [row["prompt"] for row in rows] == ["same", "neighbor"]
    assert [row["source_row_id"] for row in rows] == [0, 1]
    assert rows[0]["source_occurrence_count"] == 2
    assert rows[0]["response_gpt-4.1-nano"] == "canonical"
    assert rows[0]["ID_Set"] != rows[1]["ID_Set"]
    assert rows[0]["non_equivalent_neighbor_count"] == 1
    pairs = pq.read_table(output_dir / "semantic_pairs.parquet").to_pylist()
    assert len(pairs) == 1
    assert pairs[0]["query_sim"] == pytest.approx(0.9)
    assert pairs[0]["answer_sim"] == pytest.approx(0.6)
    assert pairs[0]["is_equivalent"] is False
    assert manifest["source_semantic_pair_count"] == 3
    assert manifest["source_endpoint_count"] == 3
    assert manifest["unique_query_count"] == 2
    assert manifest["selection"]["answer_sim"] == "not filtered"
    assert manifest["equivalence"]["is_equivalent"] == "answer_sim >= 0.8"


def test_duplicate_only_query_remains_in_benchmark(tmp_path: Path) -> None:
    source_path = tmp_path / "source.parquet"
    reference_path = tmp_path / "reference.parquet"
    output_dir = tmp_path / "AnswerReuse-Arena"
    pq.write_table(
        pa.table({"question": ["same", "same"], "answer": ["a", "b"]}),
        source_path,
    )
    _reference(reference_path)
    query_vectors = np.asarray([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    answer_vectors = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    scan = scan_semantic_neighbors(query_vectors, query_min=0.8)

    manifest = write_dataset(
        source_path,
        reference_path,
        output_dir,
        scan=scan,
        query_vectors=query_vectors,
        answer_vectors=answer_vectors,
        query_min=0.8,
        answer_equivalence_min=0.8,
        embedding_model="test-model",
        source_sha256="source-hash",
    )

    rows = pq.read_table(output_dir / "train.parquet").to_pylist()
    assert len(rows) == 1
    assert rows[0]["semantic_neighbor_count"] == 0
    assert rows[0]["max_query_sim"] == pytest.approx(1.0)
    assert pq.read_table(output_dir / "semantic_pairs.parquet").num_rows == 0
    assert manifest["duplicate_only_unique_query_count"] == 1
