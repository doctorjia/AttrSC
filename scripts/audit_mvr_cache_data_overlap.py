#!/usr/bin/env python
"""Audit frozen MVR splits against target texts; scores nominate review candidates, not equivalence labels."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import sys
import time
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baseline.mvr_cache.common import sha256, write_json
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer
from difflib import SequenceMatcher


def normalized(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", re.sub(r"^\s*>\s*", "", text))).strip().casefold()


def punctuation_free(text):
    return re.sub(r"[^\w]", "", normalized(text))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    started = time.monotonic()
    data = ROOT / "data/mvr_cache_training"
    source_path = ROOT / "data/vCache_SemBenchmarkLmArena/train.parquet"
    target_path = ROOT / "data/AnswerReuse-Arena/train.parquet"
    manifest = json.loads((data / "manifest.json").read_text())
    target = pq.read_table(target_path, columns=["id", "prompt", "source_row_id", "semantic_neighbor_count"]).to_pylist()
    source = pq.read_table(source_path, columns=["id", "prompt", "ID_Set"]).to_pylist()
    splits = {s:pq.read_table(data / f"{s}.parquet").to_pylist() for s in ("train", "val", "test")}
    print("LOADED", len(source), len(target), flush=True)
    hashes = {"source": sha256(source_path), "target": sha256(target_path),
              "split_manifest": sha256(data / "manifest.json")}
    assert hashes["source"] == manifest["source_sha256"]
    assert hashes["target"] == manifest["target_sha256"]
    for name, digest in manifest["files"].items():
        assert sha256(data / name) == digest, name
    indexes = {}
    for name, function in (("raw", lambda x:x), ("normalized", normalized), ("punctuation_free", punctuation_free)):
        index = defaultdict(list)
        for row in target:
            index[function(row["prompt"])].append(row["id"])
        indexes[name] = index
    def exact_stats(rows):
        result = {}
        for name, function in (("raw", lambda x:x), ("normalized", normalized), ("punctuation_free", punctuation_free)):
            matched = [r for r in rows if function(r["prompt"]) in indexes[name]]
            ids = {i for r in matched for i in indexes[name][function(r["prompt"])]}
            result[name] = {"source_rows": len(matched), "source_groups": len({r["ID_Set"] for r in matched}),
                "target_queries": len(ids), "target_ids": sorted(ids)}
        return result
    exact = {"original_source":exact_stats(source), **{s:exact_stats(rows) for s,rows in splits.items()}}
    for s in splits:
        assert exact[s]["punctuation_free"]["source_rows"] == 0
    memberships = {s:{r["id"] for r in rows} for s, rows in splits.items()}
    pair_membership = {}
    for s in ("val", "test"):
        texts = {r["prompt"] for r in splits[s]}
        pairs = json.loads((data / f"{s}_pairs.json").read_text())
        pair_membership[s] = all(p[k] in texts for p in pairs for k in ("sentence_1", "sentence_2"))
        assert pair_membership[s]
    groups = {s:{r["ID_Set"] for r in rows} for s,rows in splits.items()}
    assert not groups["train"] & groups["val"]
    assert not groups["train"] & groups["test"]
    assert not groups["val"] & groups["test"]
    used = [dict(row, split=s) for s,rows in splits.items() for row in rows]
    target_text = [normalized(r["prompt"]) for r in target]
    used_text = [normalized(r["prompt"]) for r in used]
    # Fixed review-candidate method: no answer vectors, labels or model results.
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200000,
        sublinear_tf=True, dtype=np.float32, token_pattern=r"(?u)\b\w+\b")
    vectors = vectorizer.fit_transform([t[:12000] for t in target_text+used_text])
    target_matrix = vectors[:len(target)]
    source_matrix = vectors[len(target):]
    print("TFIDF_READY", vectors.shape, vectors.nnz, flush=True)
    try:
        from rapidfuzz.fuzz import ratio as edit_ratio
        edit = lambda a,b:edit_ratio(a,b)/100
        edit_method = "rapidfuzz normalized Indel similarity"
    except ImportError:
        edit = lambda a,b:SequenceMatcher(None,a,b,autojunk=False).ratio()
        edit_method = "difflib SequenceMatcher ratio; autojunk=False"
    candidates = []
    nearest = []
    for start in range(0, len(used), 128):
        scores = (source_matrix[start:start+128] @ target_matrix.T).toarray()
        for local, values in enumerate(scores):
            i = start+local
            top = np.argpartition(values, -10)[-10:]
            top = top[np.argsort(values[top])[::-1]]
            nearest.append({"source_id": used[i]["id"], "source_group":used[i]["ID_Set"],
                "split":used[i]["split"], "max_tfidf_cosine":float(values[top[0]]), "target_id":target[top[0]]["id"]})
            for j in top:
                score = float(values[j])
                if score < 0.45:
                    continue
                a,b = used_text[i],target_text[j]
                # Length bound keeps candidate inspection inexpensive and avoids
                # silently truncating texts for the actual edit comparison.
                length_ratio = min(len(a),len(b))/max(1,max(len(a),len(b)))
                ratio = edit(a,b) if length_ratio >= 0.5 else 0.0
                if score >= 0.7 or (ratio >= 0.85 and min(len(a),len(b)) >= 40):
                    candidates.append({"source_id":used[i]["id"], "source_group":used[i]["ID_Set"],
                        "split":used[i]["split"], "target_id":target[j]["id"],
                        "target_source_row_id":target[j]["source_row_id"],
                        "target_in_track_b":target[j]["semantic_neighbor_count"]>0,
                        "tfidf_cosine":score,"edit_similarity":ratio,
                        "source_text":used[i]["prompt"],"target_text":target[j]["prompt"]})
        if start % 1024 == 0:
            print(f"SCREENED {start}/{len(used)} candidates={len(candidates)}", flush=True)
    candidates.sort(key=lambda x:(x["edit_similarity"],x["tfidf_cosine"]), reverse=True)
    pq.write_table(pa.Table.from_pylist(candidates), out / "lexical_candidates.parquet")
    pq.write_table(pa.Table.from_pylist(nearest), out / "nearest_tfidf.parquet")
    thresholds = {}
    for name, predicate in (("tfidf_ge_0.7",lambda c:c["tfidf_cosine"]>=0.7),
                            ("tfidf_ge_0.8",lambda c:c["tfidf_cosine"]>=0.8),
                            ("edit_ge_0.9_min40",lambda c:c["edit_similarity"]>=0.9 and min(len(c["source_text"]),len(c["target_text"]))>=40),
                            ("edit_ge_0.95_min40",lambda c:c["edit_similarity"]>=0.95 and min(len(c["source_text"]),len(c["target_text"]))>=40)):
        thresholds[name] = {}
        for split in splits:
            cc = [c for c in candidates if c["split"]==split and predicate(c)]
            thresholds[name][split] = {"candidate_pairs":len(cc),"source_rows":len({c["source_id"] for c in cc}),
                "source_groups":len({c["source_group"] for c in cc}),"target_queries":len({c["target_id"] for c in cc}),
                "track_b_target_queries":len({c["target_id"] for c in cc if c["target_in_track_b"]})}
    rows_by_id = {r["id"]:r for r in source}
    assert all(rows_by_id[r["id"]]["prompt"]==r["prompt"] for r in used)
    report = {"created_unix":time.time(),"hashes":hashes,
        "rows":{"original_source":len(source),"target_all":len(target),"target_track_b":sum(r["semantic_neighbor_count"]>0 for r in target),
                **{s:len(rr) for s,rr in splits.items()}},
        "group_counts":{s:len(x) for s,x in groups.items()},"exact_overlap":exact,
        "source_pair_membership_passed":pair_membership,"split_source_group_disjoint":True,
        "candidate_method":{"tfidf":"word 1-2 grams; min_df=2; max_features=200000; sublinear_tf; normalized L2; top10 targets per source prompt",
            "screening_text_char_limit":12000,"edit_similarity":edit_method,
            "source_truncated_for_tfidf":sum(len(x)>12000 for x in used_text),"target_truncated_for_tfidf":sum(len(x)>12000 for x in target_text),
            "candidate_scores_are_not_semantic_equivalence_labels":True,"target_answers_or_labels_used":False},
        "candidate_threshold_counts":thresholds,"candidate_file":"lexical_candidates.parquet",
        "nearest_file":"nearest_tfidf.parquet","wall_seconds":time.monotonic()-started,
        "limitations":["Top10 lexical retrieval can miss semantic paraphrases and does not certify the unflagged complement clean",
            "High lexical overlap can include counterfactual differences; manual semantic review is required",
            "This audit does not identify original LM Arena seed IDs for every source equivalence group",
            "Training-free encoders may themselves have pretraining overlap, not measurable here"]}
    write_json(out / "overlap_summary.json", report)
    print(json.dumps({"exact_overlap":exact,"candidate_threshold_counts":thresholds,"wall_seconds":report["wall_seconds"]}))


if __name__ == "__main__":
    main()
