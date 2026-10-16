#!/usr/bin/env python3
"""Build a vCache-shaped dataset from LM Arena hard-negative pairs.

Each mined pair becomes one ``ID_Set`` containing exactly two rows.  The useful
vCache columns retain the Arrow types from ``data/vCache_SBLAClean/train.parquet``;
``query_sim`` and ``answer_sim`` are appended as float32 columns.  Empty
embedding/latency columns and the duplicate response column are intentionally
omitted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = REPO_ROOT / "data/lmarena_arena_human_preference_140k_qa/train.parquet"
DEFAULT_CANDIDATES = (
    REPO_ROOT
    / "data/lmarena_arena_human_preference_140k_qa"
    / "hard_negative_candidates_qwen3_embedding_8b"
)
DEFAULT_REFERENCE = REPO_ROOT / "data/vCache_SBLAClean/train.parquet"
DEFAULT_OUTPUT = REPO_ROOT / "data/vCache_LMArenaHardNegatives"
REFERENCE_COLUMNS = (
    "id",
    "prompt",
    "ID_Set",
    "dataset_name",
    "emb_text-embedding-3-large",
    "emb_text-embedding-3-large_lat",
    "emb_text-embedding-3-small",
    "emb_text-embedding-3-small_lat",
    "response_gpt-4o-mini",
    "response_gpt-4o-mini_lat",
    "response_gpt-4.1-nano",
    "response_gpt-4.1-nano_lat",
    "emb_gte",
    "emb_gte_lat",
    "emb_gte_ft",
    "emb_gte_ft_lat",
    "emb_e5_large_v2",
    "emb_e5_large_v2_lat",
    "emb_e5_large_v2_ft",
    "emb_e5_large_v2_ft_lat",
)
OUTPUT_REFERENCE_COLUMNS = (
    "id",
    "prompt",
    "ID_Set",
    "dataset_name",
    "response_gpt-4.1-nano",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _output_schema(reference_path: Path) -> pa.Schema:
    reference = pq.ParquetFile(reference_path).schema_arrow.remove_metadata()
    if tuple(reference.names) != REFERENCE_COLUMNS:
        raise ValueError(
            "reference schema columns do not match vCache_SBLAClean: "
            f"{reference.names}"
        )
    compact = pa.schema([reference.field(name) for name in OUTPUT_REFERENCE_COLUMNS])
    return compact.append(pa.field("query_sim", pa.float32())).append(
        pa.field("answer_sim", pa.float32())
    )


def _candidate_files(candidate_dir: Path) -> list[Path]:
    files: list[Path] = []
    for band in (80, 85, 90):
        files.extend(sorted((candidate_dir / f"band={band:03d}").glob("outer-*.parquet")))
    if not files:
        raise FileNotFoundError(f"no candidate Parquet shards found under {candidate_dir}")
    return files


def _pair_table(
    candidate: pa.Table,
    questions: pa.ChunkedArray,
    answers: pa.ChunkedArray,
    schema: pa.Schema,
    first_pair_id: int,
    dataset_name: str,
) -> pa.Table:
    pair_count = candidate.num_rows
    ids_1 = candidate["query_id_1"].to_numpy(zero_copy_only=False).astype(np.int64)
    ids_2 = candidate["query_id_2"].to_numpy(zero_copy_only=False).astype(np.int64)
    source_ids = np.column_stack((ids_1, ids_2)).reshape(-1)
    row_count = pair_count * 2
    pair_ids = np.repeat(
        np.arange(first_pair_id, first_pair_id + pair_count, dtype=np.int64), 2
    )
    query_sim = np.repeat(
        candidate["query_similarity"].to_numpy(zero_copy_only=False).astype(np.float32), 2
    )
    answer_sim = np.repeat(
        candidate["answer_similarity"].to_numpy(zero_copy_only=False).astype(np.float32), 2
    )
    prompts = pc.take(questions, pa.array(source_ids, type=pa.int64()))
    responses = pc.take(answers, pa.array(source_ids, type=pa.int64()))

    populated: dict[str, pa.Array | pa.ChunkedArray] = {
        "id": pa.array(
            np.arange(first_pair_id * 2 - 1, first_pair_id * 2 - 1 + row_count),
            type=pa.int64(),
        ),
        "prompt": prompts,
        "ID_Set": pa.array(pair_ids, type=pa.int64()),
        "dataset_name": pa.array([dataset_name] * row_count, type=pa.string()),
        "response_gpt-4.1-nano": responses,
        "query_sim": pa.array(query_sim, type=pa.float32()),
        "answer_sim": pa.array(answer_sim, type=pa.float32()),
    }
    arrays = [
        populated.get(field.name, pa.nulls(row_count, type=field.type)) for field in schema
    ]
    return pa.Table.from_arrays(arrays, schema=schema)


def build_dataset(
    source_path: Path,
    candidate_dir: Path,
    reference_path: Path,
    output_dir: Path,
    *,
    overwrite: bool = False,
    compression: str = "zstd",
) -> dict[str, Any]:
    for path in (source_path, reference_path, candidate_dir / "mining_manifest.json"):
        if not path.exists():
            raise FileNotFoundError(path)

    mining = _read_json(candidate_dir / "mining_manifest.json")
    if mining.get("status") != "complete":
        raise ValueError(f"candidate mining is not complete: {mining.get('status')!r}")
    if float(mining.get("query_min", -1)) != 0.8:
        raise ValueError("expected candidate mining query_min to equal 0.8")
    if float(mining.get("answer_max", 2)) != 0.8:
        raise ValueError("expected candidate mining answer_max to equal 0.8")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "train.parquet"
    manifest_path = output_dir / "dataset_manifest.json"
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"output already exists: {output_path}; pass --overwrite to replace it")

    schema = _output_schema(reference_path)
    source = pq.read_table(source_path, columns=["question", "answer"])
    source_rows = source.num_rows
    if source_rows != int(mining["source_rows"]):
        raise ValueError(
            f"source rows ({source_rows}) do not match mining manifest ({mining['source_rows']})"
        )
    questions = source["question"]
    answers = source["answer"]

    shards = _candidate_files(candidate_dir)
    tmp_path = output_dir / f".train.parquet.{os.getpid()}.tmp"
    if tmp_path.exists():
        tmp_path.unlink()
    writer = pq.ParquetWriter(
        tmp_path,
        schema=schema,
        compression=compression,
        use_dictionary=["dataset_name"],
        write_statistics=True,
    )
    next_pair_id = 1
    retained_by_band = {"80": 0, "85": 0, "90": 0}
    try:
        for index, shard in enumerate(shards, start=1):
            candidate = pq.read_table(shard)
            if candidate.num_rows == 0:
                continue
            ids_1 = candidate["query_id_1"].to_numpy(zero_copy_only=False)
            ids_2 = candidate["query_id_2"].to_numpy(zero_copy_only=False)
            query_sim = candidate["query_similarity"].to_numpy(zero_copy_only=False)
            answer_sim = candidate["answer_similarity"].to_numpy(zero_copy_only=False)
            if np.any(ids_1 >= source_rows) or np.any(ids_2 >= source_rows):
                raise ValueError(f"candidate source id is out of range in {shard}")
            if np.any(ids_1 >= ids_2):
                raise ValueError(f"candidate ids are not canonical (id_1 < id_2) in {shard}")
            if np.any(query_sim <= 0.8):
                raise ValueError(f"candidate violates query_sim > 0.8 in {shard}")
            if np.any(answer_sim >= 0.8):
                raise ValueError(f"candidate violates answer_sim < 0.8 in {shard}")

            table = _pair_table(
                candidate,
                questions,
                answers,
                schema,
                next_pair_id,
                "lm arena hard negative",
            )
            writer.write_table(table)
            band = str(int(candidate["query_band"][0].as_py()))
            retained_by_band[band] += candidate.num_rows
            next_pair_id += candidate.num_rows
            if index % 50 == 0 or index == len(shards):
                print(
                    f"processed {index}/{len(shards)} shards; "
                    f"pairs={next_pair_id - 1:,}",
                    flush=True,
                )
    except BaseException:
        writer.close()
        tmp_path.unlink(missing_ok=True)
        raise
    writer.close()
    os.replace(tmp_path, output_path)

    pair_count = next_pair_id - 1
    expected_pairs = int(mining["retained_total"])
    if pair_count != expected_pairs:
        raise ValueError(f"wrote {pair_count} pairs, expected {expected_pairs}")
    if retained_by_band != {key: int(value) for key, value in mining["retained_by_band"].items()}:
        raise ValueError("per-band output counts do not match mining manifest")

    result = {
        "schema_version": 2,
        "created_at": _utc_now(),
        "source": str(source_path),
        "source_sha256": mining.get("source_sha256"),
        "candidate_source": str(candidate_dir),
        "embedding_model": mining.get("model"),
        "selection": {"query_sim": "> 0.8", "answer_sim": "< 0.8"},
        "encoding": "two rows per ID_Set; each ID_Set is one hard-negative pair",
        "pair_count": pair_count,
        "row_count": pair_count * 2,
        "retained_by_band": retained_by_band,
        "columns": schema.names,
        "removed_redundant_columns": [
            name for name in REFERENCE_COLUMNS if name not in OUTPUT_REFERENCE_COLUMNS
        ],
        "output": str(output_path),
        "output_bytes": output_path.stat().st_size,
        "output_sha256": _sha256(output_path),
    }
    tmp_manifest = output_dir / f".dataset_manifest.json.{os.getpid()}.tmp"
    tmp_manifest.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(tmp_manifest, manifest_path)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--compression", default="zstd")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = build_dataset(
        args.source.resolve(),
        args.candidates.resolve(),
        args.reference.resolve(),
        args.output.resolve(),
        overwrite=args.overwrite,
        compression=args.compression,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
