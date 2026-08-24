from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
QdrantClient = pytest.importorskip("qdrant_client").QdrantClient
models = pytest.importorskip("qdrant_client.http.models")

from scripts.mine_lmarena_hard_negatives import (
    MiningConfig,
    iter_hard_negative_batches,
    mine,
)


def test_exact_thresholds_answer_filter_and_bands() -> None:
    queries = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.95, math.sqrt(1.0 - 0.95**2), 0.0],
            [0.87, 0.0, math.sqrt(1.0 - 0.87**2)],
        ],
        dtype=np.float32,
    )
    answers = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.9, math.sqrt(1.0 - 0.9**2), 0.0],
        ],
        dtype=np.float32,
    )

    batches = list(
        iter_hard_negative_batches(
            query_outer=queries,
            query_inner=queries,
            answers=answers,
            outer_start=0,
            inner_start=0,
            query_min=0.8,
            answer_max=0.8,
            band_085=0.85,
            band_090=0.9,
            answer_chunk_size=2,
            same_block=True,
        )
    )
    rows = []
    for band, columns, _ in batches:
        for index in range(len(columns["query_id_1"])):
            rows.append(
                (
                    int(columns["query_id_1"][index]),
                    int(columns["query_id_2"][index]),
                    band,
                    float(columns["query_similarity"][index]),
                    float(columns["answer_similarity"][index]),
                )
            )

    # (0, 2) is excluded because its answer similarity is 0.9.  All pairs are
    # unique, self-pairs are absent, and the surviving thresholds are disjoint.
    assert {(row[0], row[1], row[2]) for row in rows} == {(0, 1, 90), (1, 2, 80)}
    assert all(left < right for left, right, *_ in rows)
    assert all(q_score > 0.8 and a_score < 0.8 for *_, q_score, a_score in rows)


def test_cross_block_ids_are_canonical() -> None:
    outer = np.asarray([[1.0, 0.0]], dtype=np.float32)
    inner = np.asarray([[0.9, math.sqrt(0.19)]], dtype=np.float32)
    answers = np.asarray(
        [[0.0, 1.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float32
    )

    batches = list(
        iter_hard_negative_batches(
            query_outer=outer,
            query_inner=inner,
            answers=answers,
            outer_start=3,
            inner_start=0,
            query_min=0.8,
            answer_max=0.8,
            band_085=0.85,
            band_090=0.9,
            answer_chunk_size=16,
            same_block=False,
        )
    )

    assert len(batches) == 1
    band, columns, _ = batches[0]
    assert band == 85
    assert columns["query_id_1"].tolist() == [0]
    assert columns["query_id_2"].tolist() == [3]


def test_end_to_end_export_mine_and_idempotent_resume(tmp_path: Path) -> None:
    store = tmp_path / "qdrant"
    output = tmp_path / "output"
    queries = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.95, math.sqrt(1.0 - 0.95**2), 0.0],
            [0.87, 0.0, math.sqrt(1.0 - 0.87**2)],
        ],
        dtype=np.float32,
    )
    answers = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.9, math.sqrt(1.0 - 0.9**2), 0.0],
        ],
        dtype=np.float32,
    )
    client = QdrantClient(path=str(store))
    try:
        for name, vectors in (("queries", queries), ("answers", answers)):
            client.create_collection(
                collection_name=name,
                vectors_config=models.VectorParams(size=3, distance=models.Distance.COSINE),
            )
            client.upsert(
                collection_name=name,
                points=models.Batch(ids=[0, 1, 2], vectors=vectors.tolist()),
                wait=True,
            )
    finally:
        client.close()

    import_manifest = store / "import_manifest.json"
    import_manifest.write_text(
        json.dumps(
            {
                "status": "complete",
                "source_rows": 3,
                "vector_dim": 3,
                "query_points": 3,
                "answer_points": 3,
                "query_collection": "queries",
                "answer_collection": "answers",
                "source_sha256": "fake",
                "model": "fake",
            }
        ),
        encoding="utf-8",
    )
    config = MiningConfig(
        qdrant_path=store,
        import_manifest=import_manifest,
        output_dir=output,
        query_collection="queries",
        answer_collection="answers",
        block_size=2,
        export_batch_size=2,
        min_free_gb=0,
        max_output_gb=1,
    )

    result = mine(config)

    assert result["status"] == "complete"
    assert result["retained_total"] == 2
    assert result["retained_by_band"] == {"80": 1, "85": 0, "90": 1}
    assert result["temporary_vectors_removed"] is True
    assert not (output / "_vectors/queries.npy").exists()
    assert len(list((output / "_completed").glob("*.json"))) == 2
    files = sorted(output.glob("band=*/*.parquet"))
    assert len(files) == 2
    rows = pa.concat_tables([pq.read_table(path) for path in files]).to_pydict()
    assert set(zip(rows["query_id_1"], rows["query_id_2"])) == {(0, 1), (1, 2)}

    # A completed rerun returns immediately and does not recreate vector exports.
    second = mine(config)
    assert second == result
    assert not (output / "_vectors/queries.npy").exists()
