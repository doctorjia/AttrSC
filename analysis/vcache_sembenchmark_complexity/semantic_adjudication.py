"""Semantically adjudicate canonical query complexity with local Ollama.

This is an independent cross-check for the transparent rule classifier in
``analyze_complexity.py``.  Results are checkpointed after every batch.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_DIR = Path(__file__).resolve().parent
INPUT = ANALYSIS_DIR / "outputs" / "classifications_by_class.csv"
OUTPUT = ANALYSIS_DIR / "outputs" / "semantic_adjudication.jsonl"
MODEL = "qwen3.5:9b"
OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"

SYSTEM_PROMPT = """You label whether a user query is semantically complex and decomposable.

Definition: COMPLEX means the answer can naturally be built from at least two
atomic subquestions/subtasks, OR the prompt contains at least two independently
checkable substantive conditions or requirements. Complex includes multiple
direct questions; multi-step requests; multiple requested outputs; comparisons,
rankings, or aggregations across items; code/writing/creation prompts with
multiple substantive requirements; and reasoning problems that combine several
stated conditions. SIMPLE means one atomic lookup, transformation, generation,
or calculation. Mere background prose, examples, politeness, or one formatting/
style constraint does not by itself make a query complex.

Choose exactly one category:
- multiple_asks: two or more answerable questions or requested outputs
- multi_step_requirements: two or more substantive tasks/features/requirements
- comparison_aggregation: comparison, ranking, or aggregate over multiple items
- multiple_conditions: one result depends on two or more stated conditions
- simple: none of the above

Judge the user task, not incidental questions or code found inside quoted input.
Return only valid JSON as one object with a `results` array. The array must have
exactly one object per supplied id, in the same order. Each result object must
have keys id (integer), complex (boolean), category (one allowed string), and
confidence (number from 0 to 1). Never omit an id."""


def compact_prompt(text: str, limit: int = 3000) -> str:
    text = re.sub(r"\s+", " ", str(text)).strip()
    if len(text) <= limit:
        return text
    # Preserve both instructions near the start and the final ask, which often
    # follows a long pasted source passage.
    return text[:2200] + " ... [middle truncated] ... " + text[-700:]


def batches(frame: pd.DataFrame, batch_size: int):
    for start in range(0, len(frame), batch_size):
        yield frame.iloc[start : start + batch_size]


def ollama_chat(items: list[dict[str, object]]) -> list[dict[str, object]]:
    user_payload = f"Classify all {len(items)} queries:\n" + "\n".join(
        f"ID {item['id']}: {item['prompt']}" for item in items
    )
    request_body = {
        "model": MODEL,
        "stream": False,
        "think": False,
        "format": "json",
        "options": {"temperature": 0, "num_predict": 2500},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_payload},
        ],
    }
    request = urllib.request.Request(
        OLLAMA_CHAT_URL,
        data=json.dumps(request_body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        payload = json.load(response)
    content = payload["message"]["content"]
    parsed = json.loads(content)
    if isinstance(parsed, dict):
        for key in ("results", "queries", "items", "classifications"):
            if isinstance(parsed.get(key), list):
                parsed = parsed[key]
                break
    if not isinstance(parsed, list):
        raise ValueError(f"Expected a JSON array, received: {content[:500]}")
    return parsed


def ollama_cli(items: list[dict[str, object]]) -> list[dict[str, object]]:
    user_payload = f"Classify all {len(items)} queries:\n" + "\n".join(
        f"ID {item['id']}: {item['prompt']}" for item in items
    )
    prompt = SYSTEM_PROMPT + "\n\n" + user_payload
    environment = os.environ.copy()
    environment["OLLAMA_NOHISTORY"] = "1"
    completed = subprocess.run(
        [
            "ollama",
            "run",
            MODEL,
            "--format",
            "json",
            "--think=false",
            "--hidethinking",
            "--nowordwrap",
            "--keepalive",
            "30m",
        ],
        input=prompt,
        text=True,
        capture_output=True,
        timeout=600,
        check=True,
        env=environment,
    )
    # The CLI writes terminal control sequences even when stdout is captured.
    content = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", completed.stdout).strip()
    starts = [position for position in (content.find("["), content.find("{")) if position >= 0]
    if starts:
        content = content[min(starts) :]
    parsed = json.loads(content)
    if isinstance(parsed, dict):
        for key in ("results", "queries", "items", "classifications"):
            if isinstance(parsed.get(key), list):
                parsed = parsed[key]
                break
    if not isinstance(parsed, list):
        raise ValueError(f"Expected a JSON array, received: {content[:500]}")
    return parsed


def validate_results(
    results: list[dict[str, object]], expected_ids: list[int]
) -> list[dict[str, object]]:
    allowed_categories = {
        "multiple_asks",
        "multi_step_requirements",
        "comparison_aggregation",
        "multiple_conditions",
        "simple",
    }
    if len(results) != len(expected_ids):
        raise ValueError(f"Expected {len(expected_ids)} rows; received {len(results)}")
    cleaned = []
    for result, expected_id in zip(results, expected_ids, strict=True):
        result_id = int(result["id"])
        if result_id != expected_id:
            raise ValueError(f"Expected id {expected_id}; received {result_id}")
        category = str(result["category"])
        if category not in allowed_categories:
            raise ValueError(f"Unexpected category for {result_id}: {category}")
        is_complex = bool(result["complex"])
        if is_complex != (category != "simple"):
            raise ValueError(f"Complex/category mismatch for {result_id}")
        confidence = min(1.0, max(0.0, float(result["confidence"])))
        cleaned.append(
            {
                "ID_Set": result_id,
                "semantic_complex": is_complex,
                "semantic_category": category,
                "semantic_confidence": confidence,
                "model": MODEL,
            }
        )
    return cleaned


def load_completed_ids() -> set[int]:
    if not OUTPUT.exists():
        return set()
    completed = set()
    for line in OUTPUT.read_text(encoding="utf-8").splitlines():
        if line.strip():
            completed.add(int(json.loads(line)["ID_Set"]))
    return completed


def append_results(results: list[dict[str, object]]) -> None:
    with OUTPUT.open("a", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--transport", choices=("cli", "http"), default="cli")
    args = parser.parse_args()

    frame = pd.read_csv(INPUT, usecols=["ID_Set", "prompt"]).sort_values("ID_Set")
    completed = load_completed_ids()
    pending = frame[~frame["ID_Set"].isin(completed)].copy()
    if args.limit is not None:
        pending = pending.head(args.limit)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    total = len(pending)
    processed = 0
    for batch_number, batch in enumerate(batches(pending, args.batch_size), start=1):
        items = [
            {"id": int(row.ID_Set), "prompt": compact_prompt(row.prompt)}
            for row in batch.itertuples(index=False)
        ]
        expected_ids = [int(item["id"]) for item in items]
        last_error = None
        for attempt in range(3):
            try:
                raw_results = (
                    ollama_cli(items) if args.transport == "cli" else ollama_chat(items)
                )
                results = validate_results(raw_results, expected_ids)
                append_results(results)
                last_error = None
                break
            except Exception as exc:  # checkpointed retry for malformed JSON
                last_error = exc
                time.sleep(1 + attempt)
        if last_error is not None:
            raise RuntimeError(
                f"Batch {batch_number} failed for ids {expected_ids}: {last_error}"
            )
        processed += len(items)
        print(f"processed {processed}/{total}; last ID_Set={expected_ids[-1]}", flush=True)


if __name__ == "__main__":
    main()
