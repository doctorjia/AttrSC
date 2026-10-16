#!/usr/bin/env python3
"""Prepare query-level inputs and pair-level ground truth for cache evaluation.

The labeled hard-negative parquet stores two rows per mined pair, so the same
exact prompt can occur hundreds or thousands of times.  Cache systems should
preprocess each exact prompt only once.  This script therefore emits a stable
query table and keeps the original occurrence-level judgments in separate
pair tables.

No majority vote is used when repeated occurrences of the same exact prompt
pair disagree.  Such relationships are marked ``conflict`` and excluded from
the primary TP/FN/FP/TN scoring set.  Exact-prompt self-pairs are retained for
audit but are also excluded because the query-level input contains each prompt
only once.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "vCache_LMArenaHardNegatives"
DEFAULT_INPUT = DATA_DIR / "train_with_equivalence.parquet"
DEFAULT_OUTPUT_DIR = DATA_DIR / "evaluation"
ANSWER_COLUMN = "response_gpt-4.1-nano"
REQUIRED_COLUMNS = (
    "id",
    "prompt",
    "ID_Set",
    ANSWER_COLUMN,
    "query_sim",
    "answer_sim",
    "is_equivalent",
)
OUTPUT_FILES = (
    "queries.parquet",
    "query_answer_variants.parquet",
    "pair_ground_truth.parquet",
    "query_pair_consensus.parquet",
    "manifest.json",
)


@dataclass
class AnswerStats:
    count: int
    first_source_row_id: int


@dataclass
class QueryStats:
    query_id: int
    prompt: str
    first_source_row_id: int
    source_row_count: int = 0
    answers: OrderedDict[str, AnswerStats] = field(default_factory=OrderedDict)


@dataclass
class PairConsensus:
    query_id_low: int
    query_id_high: int
    first_pair_id: int
    evidence_pair_count: int = 0
    non_equivalent_votes: int = 0
    equivalent_votes: int = 0
    query_sim_sum: float = 0.0
    query_sim_min: float = float("inf")
    query_sim_max: float = float("-inf")
    answer_sim_sum: float = 0.0
    answer_sim_min: float = float("inf")
    answer_sim_max: float = float("-inf")

    def add(self, *, label: int, query_sim: float, answer_sim: float) -> None:
        self.evidence_pair_count += 1
        if label == 0:
            self.non_equivalent_votes += 1
        else:
            self.equivalent_votes += 1
        self.query_sim_sum += query_sim
        self.query_sim_min = min(self.query_sim_min, query_sim)
        self.query_sim_max = max(self.query_sim_max, query_sim)
        self.answer_sim_sum += answer_sim
        self.answer_sim_min = min(self.answer_sim_min, answer_sim)
        self.answer_sim_max = max(self.answer_sim_max, answer_sim)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _write_parquet_atomic(table: pa.Table, path: Path, compression: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    pq.write_table(table, temporary, compression=compression)
    os.replace(temporary, path)


def _write_json_atomic(value: dict[str, Any], path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _canonical_answer(stats: QueryStats) -> tuple[str, AnswerStats]:
    # OrderedDict preserves first occurrence, which deterministically breaks ties.
    answer, answer_stats = max(stats.answers.items(), key=lambda item: item[1].count)
    return answer, answer_stats


def _consensus_status(item: PairConsensus) -> tuple[str, int | None, bool]:
    self_pair = item.query_id_low == item.query_id_high
    conflict = item.non_equivalent_votes > 0 and item.equivalent_votes > 0
    if conflict:
        return ("self_conflict" if self_pair else "conflict", None, False)
    label = 1 if item.equivalent_votes else 0
    if self_pair:
        suffix = "equivalent" if label else "non_equivalent"
        return f"self_consensus_{suffix}", label, False
    status = "consensus_equivalent" if label else "consensus_non_equivalent"
    return status, label, True


def prepare(
    input_path: Path,
    output_dir: Path,
    *,
    overwrite: bool = False,
    compression: str = "zstd",
) -> dict[str, Any]:
    if not input_path.exists():
        raise FileNotFoundError(input_path)
    schema = pq.ParquetFile(input_path).schema_arrow
    missing = sorted(set(REQUIRED_COLUMNS).difference(schema.names))
    if missing:
        raise ValueError(f"input is missing required columns: {missing}")

    output_dir.mkdir(parents=True, exist_ok=True)
    existing = [output_dir / name for name in OUTPUT_FILES if (output_dir / name).exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "prepared outputs already exist; pass --overwrite: "
            + ", ".join(str(path) for path in existing)
        )

    table = pq.read_table(input_path, columns=list(REQUIRED_COLUMNS)).combine_chunks()
    if table.num_rows % 2:
        raise ValueError(f"expected an even row count, found {table.num_rows}")
    values = table.to_pydict()

    query_by_prompt: dict[str, QueryStats] = {}
    query_ids_by_row: list[int] = []
    for index, (raw_prompt, raw_answer, raw_row_id) in enumerate(
        zip(values["prompt"], values[ANSWER_COLUMN], values["id"])
    ):
        if raw_prompt is None or str(raw_prompt) == "":
            raise ValueError(f"row {index} has an empty prompt")
        if raw_answer is None or str(raw_answer) == "":
            raise ValueError(f"row {index} has an empty answer")
        prompt = str(raw_prompt)
        answer = str(raw_answer)
        row_id = int(raw_row_id)
        query = query_by_prompt.get(prompt)
        if query is None:
            query = QueryStats(
                query_id=len(query_by_prompt),
                prompt=prompt,
                first_source_row_id=row_id,
            )
            query_by_prompt[prompt] = query
        query.source_row_count += 1
        answer_stats = query.answers.get(answer)
        if answer_stats is None:
            query.answers[answer] = AnswerStats(count=1, first_source_row_id=row_id)
        else:
            answer_stats.count += 1
        query_ids_by_row.append(query.query_id)

    query_hashes: set[str] = set()
    query_rows: list[dict[str, Any]] = []
    answer_rows: list[dict[str, Any]] = []
    for query in query_by_prompt.values():
        query_hash = _sha256_text(query.prompt)
        if query_hash in query_hashes:
            raise ValueError("SHA-256 collision between distinct exact prompts")
        query_hashes.add(query_hash)
        canonical_answer, canonical_stats = _canonical_answer(query)
        query_rows.append(
            {
                "query_id": query.query_id,
                "query_sha256": query_hash,
                "prompt": query.prompt,
                "canonical_answer": canonical_answer,
                "source_row_count": query.source_row_count,
                "distinct_answer_count": len(query.answers),
                "canonical_answer_count": canonical_stats.count,
                "has_answer_ambiguity": len(query.answers) > 1,
                "first_source_row_id": query.first_source_row_id,
            }
        )
        for answer_variant_id, (answer, answer_stats) in enumerate(query.answers.items()):
            answer_rows.append(
                {
                    "query_id": query.query_id,
                    "answer_variant_id": answer_variant_id,
                    "answer_sha256": _sha256_text(answer),
                    "answer": answer,
                    "source_row_count": answer_stats.count,
                    "first_source_row_id": answer_stats.first_source_row_id,
                    "is_canonical": answer == canonical_answer,
                }
            )

    pair_rows: list[dict[str, Any]] = []
    consensus: dict[tuple[int, int], PairConsensus] = {}
    seen_pair_ids: set[int] = set()
    for index in range(0, table.num_rows, 2):
        pair_id_1 = int(values["ID_Set"][index])
        pair_id_2 = int(values["ID_Set"][index + 1])
        if pair_id_1 != pair_id_2:
            raise ValueError(
                f"rows {index} and {index + 1} have different ID_Set values: "
                f"{pair_id_1} != {pair_id_2}"
            )
        if pair_id_1 in seen_pair_ids:
            raise ValueError(f"ID_Set {pair_id_1} occurs in more than one two-row group")
        seen_pair_ids.add(pair_id_1)

        label_1 = int(values["is_equivalent"][index])
        label_2 = int(values["is_equivalent"][index + 1])
        if label_1 not in (0, 1) or label_2 not in (0, 1) or label_1 != label_2:
            raise ValueError(
                f"ID_Set {pair_id_1} must have one repeated binary is_equivalent label"
            )
        query_sim_1 = float(values["query_sim"][index])
        query_sim_2 = float(values["query_sim"][index + 1])
        answer_sim_1 = float(values["answer_sim"][index])
        answer_sim_2 = float(values["answer_sim"][index + 1])
        if query_sim_1 != query_sim_2 or answer_sim_1 != answer_sim_2:
            raise ValueError(f"ID_Set {pair_id_1} has inconsistent repeated similarities")

        query_id_1 = query_ids_by_row[index]
        query_id_2 = query_ids_by_row[index + 1]
        pair_rows.append(
            {
                "pair_id": pair_id_1,
                "source_row_id_1": int(values["id"][index]),
                "source_row_id_2": int(values["id"][index + 1]),
                "query_id_1": query_id_1,
                "query_id_2": query_id_2,
                "query_sim": query_sim_1,
                "answer_sim": answer_sim_1,
                "is_equivalent": label_1,
                "is_self_pair": query_id_1 == query_id_2,
            }
        )
        key = (
            (query_id_1, query_id_2)
            if query_id_1 <= query_id_2
            else (query_id_2, query_id_1)
        )
        item = consensus.get(key)
        if item is None:
            item = PairConsensus(
                query_id_low=key[0],
                query_id_high=key[1],
                first_pair_id=pair_id_1,
            )
            consensus[key] = item
        item.add(label=label_1, query_sim=query_sim_1, answer_sim=answer_sim_1)

    consensus_rows: list[dict[str, Any]] = []
    status_counts: dict[str, int] = {}
    primary_labels = {0: 0, 1: 0}
    for item in consensus.values():
        status, ground_truth_label, is_primary_evaluable = _consensus_status(item)
        status_counts[status] = status_counts.get(status, 0) + 1
        if is_primary_evaluable:
            assert ground_truth_label is not None
            primary_labels[ground_truth_label] += 1
        count = item.evidence_pair_count
        consensus_rows.append(
            {
                "query_id_low": item.query_id_low,
                "query_id_high": item.query_id_high,
                "first_pair_id": item.first_pair_id,
                "evidence_pair_count": count,
                "non_equivalent_votes": item.non_equivalent_votes,
                "equivalent_votes": item.equivalent_votes,
                "ground_truth_label": ground_truth_label,
                "ground_truth_status": status,
                "is_self_pair": item.query_id_low == item.query_id_high,
                "is_primary_evaluable": is_primary_evaluable,
                "query_sim_min": item.query_sim_min,
                "query_sim_max": item.query_sim_max,
                "query_sim_mean": item.query_sim_sum / count,
                "answer_sim_min": item.answer_sim_min,
                "answer_sim_max": item.answer_sim_max,
                "answer_sim_mean": item.answer_sim_sum / count,
            }
        )

    query_table = pa.Table.from_pylist(query_rows)
    answer_table = pa.Table.from_pylist(answer_rows)
    pair_table = pa.Table.from_pylist(pair_rows)
    consensus_schema = pa.schema(
        [
            ("query_id_low", pa.int64()),
            ("query_id_high", pa.int64()),
            ("first_pair_id", pa.int64()),
            ("evidence_pair_count", pa.int64()),
            ("non_equivalent_votes", pa.int64()),
            ("equivalent_votes", pa.int64()),
            ("ground_truth_label", pa.int8()),
            ("ground_truth_status", pa.string()),
            ("is_self_pair", pa.bool_()),
            ("is_primary_evaluable", pa.bool_()),
            ("query_sim_min", pa.float32()),
            ("query_sim_max", pa.float32()),
            ("query_sim_mean", pa.float32()),
            ("answer_sim_min", pa.float32()),
            ("answer_sim_max", pa.float32()),
            ("answer_sim_mean", pa.float32()),
        ]
    )
    consensus_table = pa.Table.from_pylist(consensus_rows, schema=consensus_schema)

    output_tables = {
        "queries.parquet": query_table,
        "query_answer_variants.parquet": answer_table,
        "pair_ground_truth.parquet": pair_table,
        "query_pair_consensus.parquet": consensus_table,
    }
    for filename, output_table in output_tables.items():
        _write_parquet_atomic(output_table, output_dir / filename, compression)

    ambiguous_queries = sum(row["has_answer_ambiguity"] for row in query_rows)
    primary_query_ids = {
        query_id
        for row in consensus_rows
        if row["is_primary_evaluable"]
        for query_id in (row["query_id_low"], row["query_id_high"])
    }
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "source": str(input_path),
        "source_sha256": _sha256_file(input_path),
        "deduplication": {
            "key": "exact prompt bytes decoded as UTF-8; no stripping or normalization",
            "query_id": "zero-based first-occurrence order in source",
            "query_sha256": "SHA-256 of exact UTF-8 prompt",
            "canonical_answer": "most frequent exact answer; first occurrence breaks ties",
        },
        "counts": {
            "source_rows": table.num_rows,
            "source_pairs": len(pair_rows),
            "unique_queries": len(query_rows),
            "query_answer_variants": len(answer_rows),
            "queries_with_multiple_answers": ambiguous_queries,
            "unique_query_pairs": len(consensus_rows),
            "primary_evaluable_query_pairs": sum(primary_labels.values()),
            "primary_non_equivalent_pairs": primary_labels[0],
            "primary_equivalent_pairs": primary_labels[1],
            "queries_covered_by_primary_pairs": len(primary_query_ids),
        },
        "ground_truth_status_counts": dict(sorted(status_counts.items())),
        "primary_scoring": {
            "eligible_when": "is_primary_evaluable = true",
            "positive_label": "ground_truth_label = 1 (equivalent; HIT expected)",
            "negative_label": "ground_truth_label = 0 (non-equivalent; MISS expected)",
            "tp": "predicted HIT and ground_truth_label = 1",
            "fn": "predicted MISS and ground_truth_label = 1",
            "fp": "predicted HIT and ground_truth_label = 0",
            "tn": "predicted MISS and ground_truth_label = 0",
            "excluded": "conflicting exact-query pairs and exact-query self-pairs",
        },
        "outputs": {
            filename: {
                "rows": output_table.num_rows,
                "sha256": _sha256_file(output_dir / filename),
            }
            for filename, output_table in output_tables.items()
        },
    }
    _write_json_atomic(manifest, output_dir / "manifest.json")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--compression", default="zstd")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = prepare(
        args.input,
        args.output_dir,
        overwrite=args.overwrite,
        compression=args.compression,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
