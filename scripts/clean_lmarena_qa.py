#!/usr/bin/env python3
"""Convert LMSYS Arena preference battles into flat QA pairs.

Selection rules:
  * model_a -> side A
  * model_b -> side B
  * tie -> side A
  * both_bad -> emit both sides, each with quality="bad"

All other emitted rows have quality="good".  For multi-turn conversations,
the final user message and final assistant message form the QA pair because the
preference label applies to the response evaluated in the current battle.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

import pyarrow as pa
import pyarrow.parquet as pq


SOURCE_COLUMNS = [
    "id",
    "model_a",
    "model_b",
    "winner",
    "evaluation_session_id",
    "evaluation_order",
    "conversation_a",
    "conversation_b",
    "conv_metadata",
    "category_tag",
    "language",
    "is_code",
    "timestamp",
]

PRESERVED_COLUMNS = [
    "id",
    "model_a",
    "model_b",
    "winner",
    "evaluation_session_id",
    "evaluation_order",
    "conv_metadata",
    "category_tag",
    "language",
    "is_code",
    "timestamp",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/lmarena_arena_human_preference_140k/data"),
        help="Directory containing the source parquet shards.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/lmarena_arena_human_preference_140k_qa/train.parquet"),
        help="Output parquet path.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Cleaning report path (default: <output-dir>/cleaning_report.json).",
    )
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument(
        "--max-source-rows",
        type=int,
        default=None,
        help="Optional source-row limit for smoke tests.",
    )
    return parser.parse_args()


def text_content(message: dict[str, Any]) -> str:
    """Join all text blocks in a conversation message without losing content."""
    parts = [
        item.get("text")
        for item in (message.get("content") or [])
        if item.get("type") == "text" and item.get("text") is not None
    ]
    return "\n".join(parts)


def final_qa(conversation: list[dict[str, Any]] | None) -> tuple[str, str]:
    """Extract the final user prompt and final assistant response."""
    if not conversation:
        raise ValueError("empty conversation")

    assistant_index = next(
        (
            index
            for index in range(len(conversation) - 1, -1, -1)
            if conversation[index].get("role") == "assistant"
        ),
        None,
    )
    if assistant_index is None:
        raise ValueError("conversation has no assistant message")

    user_index = next(
        (
            index
            for index in range(assistant_index - 1, -1, -1)
            if conversation[index].get("role") == "user"
        ),
        None,
    )
    if user_index is None:
        raise ValueError("conversation has no user message before final answer")

    question = text_content(conversation[user_index])
    answer = text_content(conversation[assistant_index])
    if not question:
        raise ValueError("final user message has no text")
    if not answer:
        raise ValueError("final assistant message has no text")
    return question, answer


def selected_sides(winner: str) -> Iterable[tuple[str, str]]:
    if winner in {"model_a", "tie"}:
        return (("a", "good"),)
    if winner == "model_b":
        return (("b", "good"),)
    if winner == "both_bad":
        return (("a", "bad"), ("b", "bad"))
    raise ValueError(f"unknown winner label: {winner!r}")


def output_schema(source_schema: pa.Schema) -> pa.Schema:
    fields = [source_schema.field(name) for name in PRESERVED_COLUMNS[:6]]
    fields.extend(
        [
            pa.field("question", pa.string(), nullable=False),
            pa.field("answer", pa.string(), nullable=False),
            pa.field("selected_side", pa.string(), nullable=False),
            pa.field("selected_model", pa.string(), nullable=False),
        ]
    )
    fields.extend(source_schema.field(name) for name in PRESERVED_COLUMNS[6:])
    fields.append(pa.field("quality", pa.string(), nullable=False))
    return pa.schema(fields)


def convert_batch(
    batch: pa.RecordBatch,
    schema: pa.Schema,
) -> tuple[pa.Table, list[dict[str, str]]]:
    source = batch.to_pydict()
    rows: dict[str, list[Any]] = {name: [] for name in schema.names}
    skipped: list[dict[str, str]] = []
    batch_rows = batch.num_rows

    for index in range(batch_rows):
        winner = source["winner"][index]
        for side, quality in selected_sides(winner):
            try:
                question, answer = final_qa(source[f"conversation_{side}"][index])
            except ValueError as error:
                skipped.append(
                    {
                        "id": source["id"][index],
                        "winner": winner,
                        "selected_side": side,
                        "reason": str(error),
                    }
                )
                continue

            for name in PRESERVED_COLUMNS:
                rows[name].append(source[name][index])
            rows["question"].append(question)
            rows["answer"].append(answer)
            rows["selected_side"].append(side)
            rows["selected_model"].append(source[f"model_{side}"][index])
            rows["quality"].append(quality)

    return pa.Table.from_pydict(rows, schema=schema), skipped


def main() -> None:
    args = parse_args()
    files = sorted(args.input_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files found under {args.input_dir}")

    source_schema = pq.ParquetFile(files[0]).schema_arrow
    missing = sorted(set(SOURCE_COLUMNS) - set(source_schema.names))
    if missing:
        raise ValueError(f"source is missing required columns: {missing}")
    schema = output_schema(source_schema)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    report_path = args.report or args.output.parent / "cleaning_report.json"
    temp_output = args.output.with_suffix(args.output.suffix + ".tmp")
    writer: pq.ParquetWriter | None = None
    source_rows = 0
    output_rows = 0
    skipped_rows: list[dict[str, str]] = []

    try:
        writer = pq.ParquetWriter(
            temp_output,
            schema,
            compression="zstd",
            compression_level=3,
            use_dictionary=True,
        )
        stop = False
        for path in files:
            parquet_file = pq.ParquetFile(path)
            if parquet_file.schema_arrow != source_schema:
                raise ValueError(f"schema mismatch in {path}")

            for batch in parquet_file.iter_batches(
                batch_size=args.batch_size,
                columns=SOURCE_COLUMNS,
            ):
                if args.max_source_rows is not None:
                    remaining = args.max_source_rows - source_rows
                    if remaining <= 0:
                        stop = True
                        break
                    if batch.num_rows > remaining:
                        batch = batch.slice(0, remaining)

                table, skipped = convert_batch(batch, schema)
                if table.num_rows:
                    writer.write_table(table)
                source_rows += batch.num_rows
                output_rows += table.num_rows
                skipped_rows.extend(skipped)

                if source_rows % 10_000 < batch.num_rows:
                    print(f"processed source={source_rows:,} output={output_rows:,}")

                if (
                    args.max_source_rows is not None
                    and source_rows >= args.max_source_rows
                ):
                    stop = True
                    break
            if stop:
                break
    except Exception:
        if writer is not None:
            writer.close()
        temp_output.unlink(missing_ok=True)
        raise
    else:
        assert writer is not None
        writer.close()
        temp_output.replace(args.output)

    report = {
        "source_rows": source_rows,
        "output_qa_pairs": output_rows,
        "skipped_qa_pairs": len(skipped_rows),
        "selection_rules": {
            "model_a": ["a", "good"],
            "model_b": ["b", "good"],
            "tie": ["a", "good"],
            "both_bad": [["a", "bad"], ["b", "bad"]],
        },
        "multi_turn_rule": "final user message paired with final assistant message",
        "skipped": skipped_rows,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"wrote {output_rows:,} QA pairs from {source_rows:,} source rows")
    print(f"skipped {len(skipped_rows):,} pairs without non-empty QA text")
    print(args.output)
    print(report_path)


if __name__ == "__main__":
    main()
