"""Explain exact final-query duplication without exposing prompt contents."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
QA = ROOT / "data/lmarena_arena_human_preference_140k_qa/train.parquet"
RAW = ROOT / "data/lmarena_arena_human_preference_140k/data"


def text(message: dict) -> str:
    return "\n".join(x["text"] for x in (message.get("content") or [])
                     if x.get("type") == "text" and x.get("text") is not None)


def main() -> None:
    qa = pq.read_table(QA, columns=["id", "question", "winner", "selected_side", "evaluation_session_id"]).to_pandas()
    assert qa.groupby("id").question.nunique().max() == 1
    assert (qa.loc[qa.duplicated("id", keep=False), "winner"] == "both_bad").all()
    vote = qa.drop_duplicates("id")
    frequency = qa.question.value_counts()
    groups = vote.groupby("question").agg(votes=("id", "nunique"), sessions=("evaluation_session_id", "nunique"))
    repeated_questions = set(groups.index[groups.votes > 1])
    selected = vote[vote.question.isin(repeated_questions)].set_index("id")
    needed = selected[["question", "selected_side"]].to_dict("index")
    histories = []
    raw_rows = 0
    for path in sorted(RAW.glob("*.parquet")):
        file = pq.ParquetFile(path)
        raw_rows += file.metadata.num_rows
        for batch in file.iter_batches(batch_size=256, columns=["id", "conversation_a", "conversation_b"]):
            ids = batch.column(0).to_pylist()
            for index, ident in enumerate(ids):
                if ident not in needed:
                    continue
                record = needed[ident]
                conversation = batch.column(1 if record["selected_side"] == "a" else 2)[index].as_py()
                assistant_index = max(i for i, msg in enumerate(conversation) if msg.get("role") == "assistant")
                user_index = max(i for i in range(assistant_index) if conversation[i].get("role") == "user")
                assert text(conversation[user_index]) == record["question"]
                # Compare the text supplied before the final assistant response;
                # token-count metadata is not part of the model input.
                prefix = [(m.get("role"), text(m)) for m in conversation[:assistant_index]]
                digest = hashlib.sha256(json.dumps(prefix, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
                histories.append({"id": ident, "question": record["question"], "input_hash": digest,
                                  "has_history_before_final_user": user_index > 0})
        print(f"Read {path.name}: {len(histories):,}/{len(selected):,} repeated-query vote records", flush=True)
    history = pd.DataFrame(histories)
    assert len(history) == len(selected) and history.id.is_unique
    by_query = history.groupby("question").agg(votes=("id", "size"), inputs=("input_hash", "nunique"))
    repeated_identical_input_excess = int((by_query.votes - by_query.inputs).sum())
    final_text_context_collision_excess = int((by_query.inputs - 1).sum())
    mechanical_excess = len(qa) - len(vote)
    total_excess = len(qa) - qa.question.nunique()
    assert mechanical_excess + repeated_identical_input_excess + final_text_context_collision_excess == total_excess
    results = {
        "executed_at": datetime.now(timezone.utc).isoformat(),
        "raw_vote_rows": raw_rows,
        "retained_vote_rows": len(vote),
        "qa_rows": len(qa),
        "unique_final_query_texts": qa.question.nunique(),
        "repeated_final_query_texts": int((frequency > 1).sum()),
        "qa_rows_in_repeated_query_groups": int(frequency[frequency > 1].sum()),
        "duplicate_excess_rows": total_excess,
        "duplicate_excess_decomposition": {
            "both_bad_second_answer": mechanical_excess,
            "repeated_identical_selected_conversation_input_across_votes": repeated_identical_input_excess,
            "different_selected_conversation_inputs_sharing_final_query_text": final_text_context_collision_excess,
        },
        "multi_vote_query_groups": len(by_query),
        "multi_vote_groups_with_only_one_session": int(((groups.votes > 1) & (groups.sessions == 1)).sum()),
        "multi_vote_groups_with_multiple_sessions": int((groups.sessions > 1).sum()),
        "multi_vote_query_groups_with_different_contexts": int((by_query.inputs > 1).sum()),
        "multi_vote_records_with_prior_history": int(history.has_history_before_final_user.sum()),
        "definitions": {
            "duplicate_excess": "QA rows minus distinct exact final-user-message text; not all rows participating in duplicates.",
            "input_comparison": "For the first retained QA per vote, compare role/text messages from the selected conversation preceding its final assistant response, ignoring token metadata.",
            "context_collision": "Distinct compared inputs minus distinct final-query texts, after collapsing identical inputs and both_bad double emission.",
            "session_caveat": "Different evaluation_session_id values do not establish different users or why a query was repeated.",
        },
    }
    (OUT / "duplicate_query_causes.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
