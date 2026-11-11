"""Measure a full-QA label merge and recheck every existing semantic edge.

Run from the repository root with:
    python analysis/lmarena_full_qa_label_merge/analyze.py

Source data are read-only. The existing trusted Qdrant export helper supplies
normalized vectors; its temporary NumPy export is deleted on completion.
No new embeddings or model judgments are requested.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.mine_lmarena_hard_negatives import _export_collection_sqlite

OUT = Path(__file__).resolve().parent
SOURCE = ROOT / "data/lmarena_arena_human_preference_140k_qa"
BENCH = ROOT / "data/attrsc_LMArena"


def summary(flags: pd.DataFrame, columns: list[str]) -> dict:
    return {
        "denominator": len(flags),
        "metrics": {
            c: {"count": int(flags[c].sum()), "percent": float(flags[c].mean() * 100)}
            for c in columns
        },
    }


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_with_original_mining(flags: pd.DataFrame, bench: pd.DataFrame, pairs: pd.DataFrame) -> dict:
    """Independently recover positive degrees by subtracting stored negatives."""
    mining = SOURCE / "hard_negative_candidates_qwen3_embedding_8b"
    mining_manifest = json.loads((mining / "mining_manifest.json").read_text())
    counts = bench.source_occurrence_count.to_numpy()
    a = pairs.query_id_1.to_numpy()
    b = pairs.query_id_2.to_numpy()
    distinct_degree = np.zeros(len(bench), dtype=np.int64)
    np.add.at(distinct_degree, a, counts[b])
    np.add.at(distinct_degree, b, counts[a])
    qid = flags.benchmark_query_id.to_numpy()
    matched = qid >= 0
    total_distinct = np.zeros(len(flags), dtype=np.int64)
    total_duplicate = np.zeros(len(flags), dtype=np.int64)
    total_distinct[matched] = distinct_degree[qid[matched]]
    total_duplicate[matched] = counts[qid[matched]] - 1
    negative_distinct = np.zeros(len(flags), dtype=np.int64)
    negative_duplicate = np.zeros(len(flags), dtype=np.int64)
    negative_pairs = 0
    for path in sorted(mining.glob("band=*/*.parquet")):
        table = pq.ParquetFile(path).read(columns=["query_id_1", "query_id_2"])
        a = table["query_id_1"].to_numpy().astype(np.int64)
        b = table["query_id_2"].to_numpy().astype(np.int64)
        assert (qid[a] >= 0).all() and (qid[b] >= 0).all()
        duplicate = qid[a] == qid[b]
        for mask, degrees in [(duplicate, negative_duplicate), (~duplicate, negative_distinct)]:
            np.add.at(degrees, a[mask], 1)
            np.add.at(degrees, b[mask], 1)
        negative_pairs += len(a)
    assert negative_pairs == mining_manifest["retained_total"]
    positive_distinct = total_distinct - negative_distinct
    positive_duplicate = total_duplicate - negative_duplicate
    assert (positive_distinct >= 0).all() and (positive_duplicate >= 0).all()
    assert np.array_equal(positive_distinct > 0, flags.actual_equivalent_distinct_query)
    assert np.array_equal(positive_duplicate > 0, flags.actual_equivalent_exact_duplicate)
    assert np.array_equal(positive_distinct + positive_duplicate > 0, flags.actual_equivalent_including_exact_duplicates)
    return {"all_row_flags_match_original_mining": True, "original_negative_pairs": negative_pairs,
            "positive_pairs_from_degree_subtraction": int((positive_distinct.sum() + positive_duplicate.sum()) // 2)}


def main() -> None:
    manifest = json.loads((BENCH / "dataset_manifest.json").read_text())
    clean = json.loads((SOURCE / "cleaning_report.json").read_text())
    qa = pq.read_table(SOURCE / "train.parquet", columns=["question", "answer", "quality"]).to_pandas()
    bench = pq.read_table(BENCH / "train.parquet").to_pandas()
    pairs = pq.read_table(BENCH / "semantic_pairs.parquet").to_pandas()
    assert len(qa) == clean["output_qa_pairs"]
    assert bench.prompt.is_unique and np.array_equal(bench.id, np.arange(len(bench)))
    assert np.array_equal(qa.question.iloc[bench.source_row_id], bench.prompt)
    assert np.array_equal(qa.answer.iloc[bench.source_row_id], bench["response_gpt-4.1-nano"])
    assert (pairs.query_sim > 0.8).all()
    assert np.array_equal(pairs.is_equivalent, pairs.answer_sim >= 0.8)

    merged = qa.merge(bench, left_on="question", right_on="prompt", how="left", validate="many_to_one", sort=False)
    assert len(merged) == len(qa) and np.array_equal(merged.question, qa.question)
    flags = pd.DataFrame({
        "source_row_id": np.arange(len(qa)),
        "benchmark_query_id": merged.id.fillna(-1).astype(np.int64),
        "inherited_equivalent_label": merged.equivalent_neighbor_count > 0,
        "semantic_distinct_query": merged.semantic_neighbor_count > 0,
        "semantic_including_exact_duplicates": merged.id.notna(),
        "answer_matches_canonical": merged.answer == merged["response_gpt-4.1-nano"],
    })
    groups = qa.groupby("question", sort=False).indices
    members = [groups[prompt] for prompt in bench.prompt]
    sizes = np.array([len(g) for g in members])
    assert np.array_equal(sizes, bench.source_occurrence_count)
    left, right = [], []
    for a, b in zip(pairs.query_id_1, pairs.query_id_2):
        left.append(np.repeat(members[a], len(members[b])))
        right.append(np.tile(members[b], len(members[a])))
    distinct_count = sum(map(len, left))
    for g in members:
        if len(g) > 1:
            a, b = np.triu_indices(len(g), 1)
            left.append(g[a])
            right.append(g[b])
    left = np.concatenate(left)
    right = np.concatenate(right)
    assert len(left) == manifest["source_semantic_pair_count"]
    assert len(left) - distinct_count == manifest["self_pairs_removed_after_query_deduplication"]
    semantic_nodes = np.unique(np.concatenate((left, right)))
    assert len(semantic_nodes) == manifest["source_endpoint_count"]
    assert np.array_equal(semantic_nodes, np.flatnonzero(flags.semantic_including_exact_duplicates))
    distinct_nodes = np.unique(np.concatenate((left[:distinct_count], right[:distinct_count])))
    assert np.array_equal(distinct_nodes, np.flatnonzero(flags.semantic_distinct_query))

    print(f"Reconstructed {len(left):,} source pairs, matching the original scan.", flush=True)
    qdrant = SOURCE / "qdrant_qwen3_embedding_8b"
    import_manifest = json.loads((qdrant / "import_manifest.json").read_text())
    assert import_manifest["source_sha256"] == manifest["source_sha256"]
    assert import_manifest["source_rows"] == len(qa)
    dim = int(import_manifest["vector_dim"])
    with tempfile.TemporaryDirectory(prefix="attrsc_full_qa_vectors_") as temp:
        target = Path(temp) / "answers.npy"
        _export_collection_sqlite(qdrant, "lmarena_qa_answers_qwen3_embedding_8b", target, len(qa), dim, 256)
        vectors = np.load(target, mmap_mode="r")
        scores = np.empty(len(left), dtype=np.float32)
        for start in range(0, len(left), 2048):
            stop = min(start + 2048, len(left))
            scores[start:stop] = np.einsum("ij,ij->i", vectors[left[start:stop]], vectors[right[start:stop]], optimize=True)
        del vectors

    equivalent = scores >= 0.8
    for name, lo, hi in [
        ("actual_equivalent_distinct_query", 0, distinct_count),
        ("actual_equivalent_exact_duplicate", distinct_count, len(left)),
        ("actual_equivalent_including_exact_duplicates", 0, len(left)),
    ]:
        values = np.zeros(len(qa), dtype=bool)
        selected = equivalent[lo:hi]
        values[left[lo:hi][selected]] = True
        values[right[lo:hi][selected]] = True
        flags[name] = values

    # The canonical source edges must retain the original labels and scores.
    keys = left * len(qa) + right
    order = np.argsort(keys)
    canonical_keys = pairs.source_row_id_1.to_numpy() * len(qa) + pairs.source_row_id_2.to_numpy()
    positions = order[np.searchsorted(keys[order], canonical_keys)]
    assert np.array_equal(keys[positions], canonical_keys)
    max_score_error = float(np.max(np.abs(scores[positions] - pairs.answer_sim.to_numpy())))
    assert max_score_error < 1e-5
    assert np.array_equal(equivalent[positions], pairs.is_equivalent)
    assert not (flags.actual_equivalent_distinct_query & ~flags.semantic_distinct_query).any()

    columns = [c for c in flags if c not in ("source_row_id", "benchmark_query_id", "answer_matches_canonical")]
    unique_first = ~qa.question.duplicated()
    inherited = flags.inherited_equivalent_label
    actual = flags.actual_equivalent_distinct_query
    hashes = {str(p.relative_to(ROOT)): sha256(p) for p in [SOURCE / "train.parquet", BENCH / "train.parquet", BENCH / "semantic_pairs.parquet"]}
    assert hashes[str((SOURCE / "train.parquet").relative_to(ROOT))] == manifest["source_sha256"]
    for key, name in [("queries", "train.parquet"), ("semantic_pairs", "semantic_pairs.parquet")]:
        assert hashes[str((BENCH / name).relative_to(ROOT))] == manifest["outputs"][key]["sha256"]
    results = {
        "executed_at": datetime.now(timezone.utc).isoformat(),
        "definitions": {
            "population": "All cleaned QA rows; tie chooses A and both_bad emits A/B; no quality filter.",
            "semantic": "qwen3-embedding:8b query cosine > 0.8; self row excluded.",
            "equivalent": "Among semantic neighbors, answer cosine >= 0.8; embedding proxy, not human validation.",
            "inherited": "Existing canonical query label copied to every QA row with identical prompt text.",
            "actual": "Recomputed answer cosine for each row's actual selected answer over the reconstructed source semantic graph.",
            "unique": "Exact question text deduplication; canonical answer is the first source row.",
            "scope": "No search for equivalent answers outside the query-similarity graph.",
        },
        "source_raw_rows": clean["source_rows"],
        "qa_rows": summary(flags, columns),
        "unique_queries_canonical_answer": summary(flags.loc[unique_first], columns[:3]),
        "source_pair_counts": {"all": len(left), "distinct_query": distinct_count, "exact_duplicate": len(left) - distinct_count,
                               "equivalent_all": int(equivalent.sum()), "equivalent_distinct_query": int(equivalent[:distinct_count].sum()), "equivalent_exact_duplicate": int(equivalent[distinct_count:].sum())},
        "label_transfer": {
            "inherited_positive_changed_answer": int((inherited & ~flags.answer_matches_canonical).sum()),
            "inherited_positive_same_answer": int((inherited & flags.answer_matches_canonical).sum()),
            "both_positive": int((inherited & actual).sum()),
            "inherited_only": int((inherited & ~actual).sum()),
            "actual_only": int((~inherited & actual).sum()),
        },
        "validation": {"canonical_pair_labels_match": True, "canonical_max_answer_score_error": max_score_error, "source_pair_counts_match": True, "source_hashes_match_manifest": True,
                       **verify_with_original_mining(flags, bench, pairs)},
        "sha256": hashes,
    }
    flags.to_parquet(OUT / "row_flags.parquet", index=False)
    (OUT / "statistics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
