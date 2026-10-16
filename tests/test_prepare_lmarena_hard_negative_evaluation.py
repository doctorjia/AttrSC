from __future__ import annotations

import hashlib
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.prepare_lmarena_hard_negative_evaluation import prepare


def _source(rows: list[dict[str, object]]) -> pa.Table:
    return pa.Table.from_pylist(
        rows,
        schema=pa.schema(
            [
                ("id", pa.int64()),
                ("prompt", pa.string()),
                ("ID_Set", pa.int64()),
                ("response_gpt-4.1-nano", pa.string()),
                ("query_sim", pa.float32()),
                ("answer_sim", pa.float32()),
                ("is_equivalent", pa.int8()),
            ]
        ),
    )


def _row(
    row_id: int,
    prompt: str,
    pair_id: int,
    answer: str,
    label: int,
) -> dict[str, object]:
    return {
        "id": row_id,
        "prompt": prompt,
        "ID_Set": pair_id,
        "response_gpt-4.1-nano": answer,
        "query_sim": 0.9,
        "answer_sim": 0.5,
        "is_equivalent": label,
    }


def test_prepare_keeps_unique_inputs_and_auditable_ground_truth(tmp_path: Path) -> None:
    source = tmp_path / "source.parquet"
    output = tmp_path / "prepared"
    pq.write_table(
        _source(
            [
                _row(1, "A", 10, "a-old", 0),
                _row(2, "B", 10, "b", 0),
                _row(3, "A", 20, "a-new", 1),
                _row(4, "B", 20, "b", 1),
                _row(5, "A", 30, "a-new", 0),
                _row(6, "A", 30, "a-new", 0),
                _row(7, "C", 40, "c", 1),
                _row(8, "D", 40, "d", 1),
            ]
        ),
        source,
        row_group_size=3,
    )

    manifest = prepare(source, output)

    queries = pq.read_table(output / "queries.parquet").to_pylist()
    assert [row["prompt"] for row in queries] == ["A", "B", "C", "D"]
    assert queries[0]["query_sha256"] == hashlib.sha256(b"A").hexdigest()
    assert queries[0]["canonical_answer"] == "a-new"
    assert queries[0]["source_row_count"] == 4
    assert queries[0]["distinct_answer_count"] == 2
    assert queries[0]["has_answer_ambiguity"] is True

    pairs = pq.read_table(output / "pair_ground_truth.parquet").to_pylist()
    assert len(pairs) == 4
    assert pairs[0]["query_id_1"] == 0
    assert pairs[0]["query_id_2"] == 1
    assert pairs[2]["is_self_pair"] is True

    consensus = pq.read_table(output / "query_pair_consensus.parquet").to_pylist()
    by_status = {row["ground_truth_status"]: row for row in consensus}
    assert by_status["conflict"]["ground_truth_label"] is None
    assert by_status["conflict"]["evidence_pair_count"] == 2
    assert by_status["self_consensus_non_equivalent"]["is_primary_evaluable"] is False
    assert by_status["consensus_equivalent"]["ground_truth_label"] == 1
    assert by_status["consensus_equivalent"]["is_primary_evaluable"] is True

    assert manifest["counts"]["source_rows"] == 8
    assert manifest["counts"]["unique_queries"] == 4
    assert manifest["counts"]["primary_evaluable_query_pairs"] == 1
    assert manifest["ground_truth_status_counts"] == {
        "conflict": 1,
        "consensus_equivalent": 1,
        "self_consensus_non_equivalent": 1,
    }


def test_prepare_rejects_inconsistent_pair_labels(tmp_path: Path) -> None:
    source = tmp_path / "source.parquet"
    pq.write_table(
        _source([_row(1, "A", 10, "a", 0), _row(2, "B", 10, "b", 1)]),
        source,
    )

    with pytest.raises(ValueError, match="repeated binary"):
        prepare(source, tmp_path / "prepared")


def test_prepare_requires_overwrite_for_existing_outputs(tmp_path: Path) -> None:
    source = tmp_path / "source.parquet"
    output = tmp_path / "prepared"
    pq.write_table(
        _source([_row(1, "A", 10, "a", 0), _row(2, "B", 10, "b", 0)]),
        source,
    )
    prepare(source, output)

    with pytest.raises(FileExistsError, match="--overwrite"):
        prepare(source, output)
    prepare(source, output, overwrite=True)
