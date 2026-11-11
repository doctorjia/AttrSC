"""Exact offline extension of Arena query/answer pairs to query cosine >= .70.

Requires normalized source-row vectors in _vectors/{queries,answers}.npy,
exported read-only with scripts.mine_lmarena_hard_negatives._export_collection_sqlite.
No embedding calls, ANN search, or answer-similarity inclusion filter is used.
Each exact prompt uses its lowest source row, as in the existing benchmark.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SOURCE = ROOT / "data/lmarena_arena_human_preference_140k_qa/train.parquet"
OLD = ROOT / "data/AnswerReuse-Arena/semantic_pairs.parquet"
IMPORT = SOURCE.parent / "qdrant_qwen3_embedding_8b/import_manifest.json"
SCHEMA = pa.schema([
    ("source_row_id_1", pa.int64()), ("source_row_id_2", pa.int64()),
    ("query_sim", pa.float32()), ("answer_sim", pa.float32()),
    ("is_equivalent", pa.bool_()),
])


def atomic_json(path, data):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(temp, path)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def dot_rows(vectors, left, right):
    return np.einsum("ij,ij->i", vectors[left], vectors[right], optimize=True).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block-size", type=int, default=2048)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    start = time.monotonic()
    imported = json.loads(IMPORT.read_text())
    assert imported["status"] == "complete"
    source_hash = sha256(SOURCE)
    assert source_hash == imported["source_sha256"]
    prompts = pd.read_parquet(SOURCE, columns=["question"])
    assert not prompts.question.isna().any()
    canonical_ids = np.flatnonzero(~prompts.question.duplicated()).astype(np.int64)
    source_rows, unique_rows = len(prompts), len(canonical_ids)
    old_queries = pd.read_parquet(OLD.parent / "train.parquet", columns=["prompt", "source_row_id"])
    first = prompts.reset_index().drop_duplicates("question").set_index("question")["index"]
    assert np.array_equal(old_queries.prompt.map(first), old_queries.source_row_id)
    np.save(OUT / "canonical_source_row_ids.npy", canonical_ids, allow_pickle=False)
    del first, prompts, old_queries
    query_source = np.load(OUT / "_vectors/queries.npy", mmap_mode="r", allow_pickle=False)
    answer = np.load(OUT / "_vectors/answers.npy", mmap_mode="r", allow_pickle=False)
    assert query_source.shape == answer.shape == (source_rows, imported["vector_dim"])
    assert query_source.dtype == answer.dtype == np.float32
    query = np.ascontiguousarray(query_source[canonical_ids])
    del query_source
    for offset in range(0, unique_rows, 1024):
        qbatch = query[offset:offset + 1024]
        abatch = answer[canonical_ids[offset:offset + 1024]]
        assert np.isfinite(qbatch).all() and np.isfinite(abatch).all()
        assert np.max(np.abs(np.linalg.norm(qbatch, axis=1) - 1)) < 2e-6
        assert np.max(np.abs(np.linalg.norm(abatch, axis=1) - 1)) < 2e-6
    work = OUT / "_scan_0p7"
    work.mkdir(exist_ok=True)
    signature = {
        "version": 1, "source_sha256": source_hash,
        "import_manifest_sha256": sha256(IMPORT), "source_rows": source_rows,
        "unique_queries": unique_rows, "dim": query.shape[1], "block_size": args.block_size,
        "query_min_inclusive": .7, "candidate_margin": 1e-3,
        "final_score": "normalized float32 np.einsum ij,ij->i; float64 boundary comparison",
    }
    sig_path = work / "signature.json"
    if sig_path.exists():
        assert json.loads(sig_path.read_text()) == signature
    else:
        atomic_json(sig_path, signature)
    blocks = (unique_rows + args.block_size - 1) // args.block_size
    compared = stored = 0
    print(f"Exact scan: {unique_rows:,} unique queries, {unique_rows*(unique_rows-1)//2:,} unordered pairs, {blocks} outer blocks", flush=True)
    with threadpool_limits(args.threads):
        for outer in range(blocks):
            dest = work / f"pairs-{outer:04d}.parquet"
            marker = work / f"done-{outer:04d}.json"
            if marker.exists():
                info = json.loads(marker.read_text())
                assert dest.exists() and pq.ParquetFile(dest).metadata.num_rows == info["stored_pairs"]
                compared += info["compared_pairs"]
                stored += info["stored_pairs"]
                continue
            begin = time.monotonic()
            lo = outer * args.block_size
            hi = min(lo + args.block_size, unique_rows)
            columns = {field.name: [] for field in SCHEMA}
            outer_compared = (hi - lo) * lo + (hi - lo) * (hi - lo - 1) // 2
            max_matmul_einsum_difference = 0.0
            for inner in range(outer + 1):
                ilo = inner * args.block_size
                ihi = min(ilo + args.block_size, unique_rows)
                scores = query[lo:hi] @ query[ilo:ihi].T
                # For 4096 normalized float32 components, two dot products'
                # conservative combined rounding bound is below 0.00049.
                # A 0.001 guard band covers that bound; final inclusion uses
                # the same einsum reduction as the frozen benchmark.
                mask = scores >= np.float32(.7 - signature["candidate_margin"])
                if inner == outer:
                    mask[np.triu_indices(hi - lo)] = False
                right_offset, left_offset = np.nonzero(mask)
                left = left_offset.astype(np.int64) + ilo
                right = right_offset.astype(np.int64) + lo
                approximate = scores[right_offset, left_offset]
                for offset in range(0, len(left), 2048):
                    ll, rr = left[offset:offset + 2048], right[offset:offset + 2048]
                    qsim = dot_rows(query, ll, rr)
                    max_matmul_einsum_difference = max(max_matmul_einsum_difference,
                        float(np.max(np.abs(qsim - approximate[offset:offset + 2048]), initial=0)))
                    keep = qsim.astype(np.float64) >= .7
                    if not keep.any():
                        continue
                    sl, sr = canonical_ids[ll[keep]], canonical_ids[rr[keep]]
                    asim = dot_rows(answer, sl, sr)
                    columns["source_row_id_1"].append(sl)
                    columns["source_row_id_2"].append(sr)
                    columns["query_sim"].append(qsim[keep])
                    columns["answer_sim"].append(asim)
                    columns["is_equivalent"].append(asim.astype(np.float64) >= .8)
            arrays = [pa.array(np.concatenate(columns[f.name]) if columns[f.name] else [], type=f.type) for f in SCHEMA]
            table = pa.Table.from_arrays(arrays, schema=SCHEMA)
            temp = dest.with_suffix(".parquet.tmp")
            pq.write_table(table, temp, compression="zstd")
            os.replace(temp, dest)
            info = {"outer_block": outer, "compared_pairs": outer_compared,
                    "stored_pairs": len(table), "seconds": time.monotonic() - begin,
                    "max_matmul_einsum_difference": max_matmul_einsum_difference}
            atomic_json(marker, info)
            compared += outer_compared
            stored += len(table)
            print(f"block {outer+1}/{blocks}; compared={compared:,}; kept={stored:,}; block_seconds={info['seconds']:.1f}; elapsed={time.monotonic()-start:.1f}s", flush=True)
    assert compared == unique_rows * (unique_rows - 1) // 2
    all_pairs = pq.read_table([work / f"pairs-{block:04d}.parquet" for block in range(blocks)])
    q64 = pc.cast(all_pairs["query_sim"], pa.float64())
    lower = all_pairs.filter(pc.less_equal(q64, .8))
    upper = all_pairs.filter(pc.greater(q64, .8)).to_pandas()
    old = pd.read_parquet(OLD)
    new_keys = upper.source_row_id_1.to_numpy() * source_rows + upper.source_row_id_2.to_numpy()
    old_keys = old.source_row_id_1.to_numpy() * source_rows + old.source_row_id_2.to_numpy()
    assert len(np.unique(new_keys)) == len(new_keys)
    assert len(np.unique(old_keys)) == len(old_keys)
    missing = np.setdiff1d(old_keys, new_keys)
    extra = np.setdiff1d(new_keys, old_keys)
    matched = len(missing) == len(extra) == 0 and len(new_keys) == len(old_keys)
    validation = {"old_pairs": len(old), "rescanned_above_0p8": len(upper),
                  "same_pair_set": matched, "missing_count": len(missing), "extra_count": len(extra),
                  "pairs_equal_float32_0p8": int(pc.sum(pc.equal(q64, float(np.float32(.8)))).as_py()),
                  "missing_key_examples": missing[:10].tolist(), "extra_key_examples": extra[:10].tolist()}
    common = old.merge(upper, on=["source_row_id_1", "source_row_id_2"],
                       suffixes=("_old", "_new"), validate="one_to_one")
    for col in ["query_sim", "answer_sim"]:
        validation[f"max_{col}_difference"] = float(np.max(np.abs(
            common[f"{col}_old"].to_numpy() - common[f"{col}_new"].to_numpy())))
        assert validation[f"max_{col}_difference"] == 0
    validation["all_legacy_pairs_reproduced"] = len(common) == len(old) and len(missing) == 0
    extra_frame = upper.loc[np.isin(new_keys, extra)].copy()
    validation["all_extra_pairs_within_boundary_margin"] = bool(
        (np.abs(extra_frame.query_sim.to_numpy(dtype=np.float64) - .8) < 1e-6).all())
    validation["extra_pairs"] = []
    if len(extra_frame):
        original_query = np.load(OUT / "_vectors/queries.npy", mmap_mode="r", allow_pickle=False)
        for row in extra_frame.itertuples(index=False):
            left, right = row.source_row_id_1, row.source_row_id_2
            x, y = original_query[left].astype(np.float64), original_query[right].astype(np.float64)
            ilo, olo = left // 1024 * 1024, right // 1024 * 1024
            with threadpool_limits(args.threads):
                original_block = original_query[olo:olo+1024] @ original_query[ilo:ilo+1024].T
            old_score = float(original_block[right-olo, left-ilo])
            validation["extra_pairs"].append({
                "source_row_id_1": int(left), "source_row_id_2": int(right),
                "canonical_einsum_query_sim": float(row.query_sim),
                "answer_sim": float(row.answer_sim), "original_1024_block_matmul_query_sim": old_score,
                "float64_normalized_query_cosine": float(np.dot(x,y)/np.linalg.norm(x)/np.linalg.norm(y)),
                "reason": "The original strict matmul >0.8 prefilter excluded this rounding-boundary pair; the guard-band scan retains it under the common canonical einsum score.",
            })
            assert old_score <= float(np.float32(.8)), "extra pair is not explained by the old boundary prefilter"
    accepted = validation["all_legacy_pairs_reproduced"] and validation["all_extra_pairs_within_boundary_margin"]
    manifest = {
        **signature, "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "complete" if accepted else "validation_failed", "elapsed_seconds": time.monotonic()-start,
        "elapsed_scope": "current invocation including reused completed blocks",
        "scan_compute_seconds": sum(json.loads((work / f"done-{b:04d}.json").read_text())["seconds"] for b in range(blocks)),
        "compared_unordered_pairs": compared, "pairs_qsim_ge_0p7": len(all_pairs),
        "pairs_qsim_0p7_to_0p8": len(lower), "validation_above_0p8": validation,
        "raw_answers": "original selected Arena answers; lowest source row for exact duplicate prompt",
        "weighting": "one observation per distinct unordered exact-prompt pair",
        "answer_filter": "none",
    }
    atomic_json(OUT / "scan_manifest.json", manifest)
    assert accepted, f"Above-.8 pair-set validation failed: {validation}"
    target = OUT / "semantic_pairs_qsim_0p70_0p80.parquet"
    temp = target.with_suffix(".parquet.tmp")
    pq.write_table(lower, temp, compression="zstd")
    os.replace(temp, target)
    target = OUT / "semantic_pairs_qsim_gt_0p80_recomputed.parquet"
    temp = target.with_suffix(".parquet.tmp")
    pq.write_table(all_pairs.filter(pc.greater(q64, .8)), temp, compression="zstd")
    os.replace(temp, target)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
