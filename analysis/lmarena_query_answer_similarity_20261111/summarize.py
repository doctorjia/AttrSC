"""Summarize LMArena query/answer cosine pairs, without new embeddings.

Run: python analysis/lmarena_query_answer_similarity_20261111/summarize.py
The original outputs retain the AnswerReuse-Arena query_sim > .8 population.
When semantic_pairs_qsim_0p70_0p80.parquet is present, separate *_0p7_to_1
outputs combine its exhaustive [0.70,0.80] pairs with the recomputed >0.80
pair table when present, checking that all original pairs and scores survive.
"""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SOURCE = ROOT / "data/AnswerReuse-Arena/semantic_pairs.parquet"
QUERY_SOURCE = ROOT / "data/AnswerReuse-Arena/train.parquet"
EXTENSION_SOURCE = OUT / "semantic_pairs_qsim_0p70_0p80.parquet"
RECOMPUTED_UPPER_SOURCE = OUT / "semantic_pairs_qsim_gt_0p80_recomputed.parquet"
SCAN_MANIFEST = OUT / "scan_manifest.json"
QA_SOURCE = ROOT / "data/lmarena_arena_human_preference_140k_qa/train.parquet"
QUERY_EDGES = [.8, .85, .9, .95, .98, 1.00001]
QUERY_LABELS = ["(0.80,0.85)", "[0.85,0.90)", "[0.90,0.95)",
                "[0.95,0.98)", "[0.98,1.00]"]
ANSWER_EDGES = [-np.inf, 0, .1, .2, .3, .4, .5, .6, .7, .8, .9, np.inf]
ANSWER_LABELS = ["<0", "[0,0.1)", "[0.1,0.2)", "[0.2,0.3)",
                 "[0.3,0.4)", "[0.4,0.5)", "[0.5,0.6)", "[0.6,0.7)",
                 "[0.7,0.8)", "[0.8,0.9)", ">=0.9"]


def _summarize_answer_bin(answer, label):
    """Use the original statistics and histogram definitions for an added bin."""
    quantiles = answer.quantile([.05, .1, .25, .5, .75, .9, .95])
    summary = {
        "query_similarity_bin": label,
        "n_pairs": len(answer),
        "answer_mean": float(answer.mean()),
        "answer_std": float(answer.std()),
        "answer_min": float(answer.min()),
        **{f"answer_p{int(q * 100):02}": float(v) for q, v in quantiles.items()},
        "answer_max": float(answer.max()),
        "answer_ge_0_8_count": int(answer.ge(.8).sum()),
        "answer_ge_0_8_rate": float(answer.ge(.8).mean()),
    }
    counts, _ = np.histogram(answer, bins=ANSWER_EDGES)
    assert counts.sum() == len(answer)
    histogram = [
        {"query_similarity_bin": label,
         "answer_similarity_bin": answer_bin,
         "n_pairs": int(count),
         "within_query_bin_fraction": float(count / len(answer)) if len(answer) else 0.0}
        for answer_bin, count in zip(ANSWER_LABELS, counts)
    ]
    return summary, histogram


def _unordered_source_pairs(pairs):
    """Use source-row IDs shared by both files, never benchmark-local query IDs."""
    left = pairs.source_row_id_1.to_numpy()
    right = pairs.source_row_id_2.to_numpy()
    return pd.DataFrame({"source_low": np.minimum(left, right),
                         "source_high": np.maximum(left, right)})


def summarize_extension(legacy_pairs, legacy_summary, legacy_histograms):
    if not EXTENSION_SOURCE.exists():
        return

    required = ["source_row_id_1", "source_row_id_2", "query_sim", "answer_sim",
                "is_equivalent"]
    lower = pd.read_parquet(EXTENSION_SOURCE, columns=required)
    lower[["query_sim", "answer_sim"]] = lower[["query_sim", "answer_sim"]].astype("float64")
    upper_source = RECOMPUTED_UPPER_SOURCE if RECOMPUTED_UPPER_SOURCE.exists() else SOURCE
    upper = pd.read_parquet(upper_source, columns=required)
    upper[["query_sim", "answer_sim"]] = upper[["query_sim", "answer_sim"]].astype("float64")
    scan_metadata = json.loads(SCAN_MANIFEST.read_text()) if SCAN_MANIFEST.exists() else None
    assert len(lower), "the supplemental pair file is empty"
    assert not lower.isna().any().any(), "supplemental pairs contain nulls"
    assert np.isfinite(lower[["query_sim", "answer_sim"]].to_numpy()).all()
    assert (lower.query_sim.ge(.7) & lower.query_sim.le(.8)).all()
    assert (lower.is_equivalent == lower.answer_sim.ge(.8)).all()
    assert not upper.isna().any().any()
    assert np.isfinite(upper[["query_sim", "answer_sim"]].to_numpy()).all()
    assert upper.query_sim.gt(.8).all()
    assert (upper.is_equivalent == upper.answer_sim.ge(.8)).all()
    source_rows = pq.ParquetFile(QA_SOURCE).metadata.num_rows
    for frame in [lower, upper]:
        for name in ["source_row_id_1", "source_row_id_2"]:
            assert pd.api.types.is_integer_dtype(frame[name]), f"{name} must contain integers"
            assert (frame[name].ge(0) & frame[name].lt(source_rows)).all()

    lower_keys = _unordered_source_pairs(lower)
    upper_keys = _unordered_source_pairs(upper)
    legacy_keys = _unordered_source_pairs(legacy_pairs)
    assert (lower_keys.source_low < lower_keys.source_high).all(), "supplemental self-pair"
    assert not lower_keys.duplicated().any(), "duplicate supplemental unordered pairs"
    assert (legacy_keys.source_low < legacy_keys.source_high).all()
    assert not legacy_keys.duplicated().any()
    assert (upper_keys.source_low < upper_keys.source_high).all()
    assert not upper_keys.duplicated().any()
    assert lower_keys.merge(upper_keys, on=["source_low", "source_high"]).empty, (
        "lower and upper files overlap in canonical source-row pairs"
    )
    score_columns = ["query_sim", "answer_sim", "is_equivalent"]
    matched = pd.concat([legacy_keys, legacy_pairs[score_columns].reset_index(drop=True)], axis=1).merge(
        pd.concat([upper_keys, upper[score_columns].reset_index(drop=True)], axis=1),
        on=["source_low", "source_high"], how="outer", suffixes=("_legacy", "_upper"),
        indicator=True, validate="one_to_one",
    )
    assert not matched._merge.eq("left_only").any(), "a legacy canonical pair is missing"
    common = matched.loc[matched._merge.eq("both")]
    assert len(common) == len(legacy_pairs)
    for name in score_columns:
        assert np.array_equal(common[f"{name}_legacy"], common[f"{name}_upper"]), (
            f"legacy canonical-pair {name} changed"
        )
    extra = matched.loc[matched._merge.eq("right_only")]
    if len(extra):
        assert scan_metadata is not None, "new upper-band pairs require scan validation"
        margin = scan_metadata["candidate_margin"]
        assert extra.query_sim_upper.sub(.8).between(0, margin, inclusive="right").all()
        assert extra.query_sim_upper.lt(.85).all(), "changes extend beyond the 0.80 boundary bin"
    corrections = [
        {"source_row_id_1": int(row.source_low), "source_row_id_2": int(row.source_high),
         "query_sim": float(row.query_sim_upper), "answer_sim": float(row.answer_sim_upper)}
        for row in extra.itertuples(index=False)
    ]

    upper_summaries, upper_histograms = [], []
    for lo, hi, label in zip(QUERY_EDGES[:-1], QUERY_EDGES[1:], QUERY_LABELS):
        row, bins = _summarize_answer_bin(upper.loc[upper.query_sim.ge(lo) & upper.query_sim.lt(hi), "answer_sim"], label)
        upper_summaries.append(row)
        upper_histograms.extend(bins)
    upper_summary = pd.DataFrame(upper_summaries)
    pd.testing.assert_frame_equal(upper_summary.iloc[1:].reset_index(drop=True),
                                  legacy_summary.iloc[1:].reset_index(drop=True))
    assert upper_summary.n_pairs.iloc[0] == legacy_summary.n_pairs.iloc[0] + len(extra)
    assert upper_summary.answer_ge_0_8_count.iloc[0] == (
        legacy_summary.answer_ge_0_8_count.iloc[0] + extra.answer_sim_upper.ge(.8).sum()
    )

    lower_summary, lower_histogram = _summarize_answer_bin(lower.answer_sim, "[0.70,0.80]")
    summary = pd.concat([pd.DataFrame([lower_summary]), upper_summary], ignore_index=True)
    histogram = pd.concat([pd.DataFrame(lower_histogram),
                           pd.DataFrame(upper_histograms)], ignore_index=True)
    fine_summaries, fine_histograms = [], []
    for mask, label in [(lower.query_sim.lt(.75), "[0.70,0.75)"),
                        (lower.query_sim.ge(.75), "[0.75,0.80]")]:
        row, bins = _summarize_answer_bin(lower.loc[mask, "answer_sim"], label)
        fine_summaries.append(row)
        fine_histograms.extend(bins)
    fine_summary = pd.concat([pd.DataFrame(fine_summaries), upper_summary], ignore_index=True)
    fine_histogram = pd.concat([pd.DataFrame(fine_histograms),
                                pd.DataFrame(upper_histograms)], ignore_index=True)
    total_pairs = len(lower) + len(upper)
    positives = int(lower.answer_sim.ge(.8).sum() + upper.answer_sim.ge(.8).sum())
    for frame in [summary, fine_summary]:
        assert frame.n_pairs.sum() == total_pairs
        assert frame.answer_ge_0_8_count.sum() == positives
    assert histogram.n_pairs.sum() == fine_histogram.n_pairs.sum() == total_pairs
    pd.testing.assert_frame_equal(summary.iloc[1:].reset_index(drop=True), upper_summary)
    pd.testing.assert_frame_equal(fine_summary.iloc[2:].reset_index(drop=True), upper_summary)

    source_unique_questions = len(pq.read_table(QA_SOURCE, columns=["question"])["question"].unique())
    if scan_metadata is not None:
        assert scan_metadata["status"] == "complete", "supplemental scan did not complete validation"
        assert scan_metadata["source_rows"] == source_rows
        assert scan_metadata["unique_queries"] == source_unique_questions
        assert scan_metadata["pairs_qsim_0p7_to_0p8"] == len(lower)
        assert scan_metadata["pairs_qsim_ge_0p7"] == total_pairs
        assert scan_metadata["compared_unordered_pairs"] == source_unique_questions * (source_unique_questions - 1) // 2
        validation = scan_metadata["validation_above_0p8"]
        assert validation.get("all_legacy_pairs_reproduced", validation["same_pair_set"])
        assert validation["same_pair_set"] == (len(extra) == 0)
        assert validation["old_pairs"] == len(legacy_pairs)
        assert validation["rescanned_above_0p8"] == len(upper)
        assert validation["missing_count"] == 0
        assert validation["extra_count"] == len(extra)
        if len(extra):
            assert validation["all_extra_pairs_within_boundary_margin"]
        assert validation["max_query_sim_difference"] == validation["max_answer_sim_difference"] == 0
    all_query_sim = pd.concat([lower.query_sim, upper.query_sim], ignore_index=True)
    all_answer_sim = pd.concat([lower.answer_sim, upper.answer_sim], ignore_index=True)
    metadata = {
        "computed_at_utc": datetime.now(timezone.utc).isoformat(),
        "embedding_model": "qwen3-embedding:8b",
        "sources": [
            {"path": str(EXTENSION_SOURCE), "query_interval": "[0.70,0.80]",
             "pair_count": len(lower),
             "sha256": hashlib.sha256(EXTENSION_SOURCE.read_bytes()).hexdigest()},
            {"path": str(upper_source), "query_interval": ">0.80",
             "pair_count": len(upper),
             "sha256": hashlib.sha256(upper_source.read_bytes()).hexdigest()},
        ],
        "legacy_validation_source": {"path": str(SOURCE), "pair_count": len(legacy_pairs),
                                     "sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest()},
        "source_qa": str(QA_SOURCE),
        "source_qa_rows": source_rows,
        "source_unique_question_count": source_unique_questions,
        "population": "All exact-prompt-deduplicated source questions; the lowest source row ID supplies the canonical question and answer.",
        "scan_manifest_path": str(SCAN_MANIFEST) if scan_metadata is not None else None,
        "scan_manifest": scan_metadata,
        "pair_count": total_pairs,
        "supplemental_pair_count": len(lower),
        "upper_pair_count": len(upper),
        "legacy_pair_count": len(legacy_pairs),
        "boundary_corrections": corrections,
        "queries_in_pairs": int(np.unique(np.concatenate([
            lower_keys.to_numpy().ravel(), upper_keys.to_numpy().ravel()])).size),
        "answer_ge_0_8_count": positives,
        "answer_ge_0_8_rate": positives / total_pairs,
        "query_range": [float(all_query_sim.min()), float(all_query_sim.max())],
        "answer_range": [float(all_answer_sim.min()), float(all_answer_sim.max())],
        "answer_mean": float(all_answer_sim.mean()),
        "answer_median": float(all_answer_sim.median()),
        "query_similarity_bins": summary.query_similarity_bin.tolist(),
        "fine_query_similarity_bins": fine_summary.query_similarity_bin.tolist(),
        "checks": {
            "nulls": 0, "duplicate_unordered_pairs": 0, "self_pairs": 0,
            "overlap_between_lower_and_upper_pairs": 0,
            "supplemental_query_interval_verified": True,
            "answer_equivalence_labels_verified": True,
            "all_legacy_pairs_reproduced": True,
            "legacy_pair_scores_and_labels_identical": True,
            "legacy_original_outputs_unchanged": True,
            "upper_bins_unchanged_except_boundary_bin": True,
            "boundary_pairs_added": len(extra),
            "fine_bin_counts_reconcile": True,
            "scan_manifest_counts_and_legacy_validation_reconcile": scan_metadata is not None,
        },
        "caveats": [
            "The supplemental [0.70,0.80] interval was enumerated over the full source question population, not just the old >0.80 benchmark endpoints.",
            "Original answer_similarity_by_query_bin.csv, answer_similarity_histogram.csv, and summary.json retain their >0.80 scope; extended files use the _0p7_to_1 suffix.",
            "Each unique unordered question pair has equal weight; a question may contribute to many pairs.",
            "Answer cosine is a model-dependent similarity proxy, not an independent correctness or reusability judgment.",
            "Answers are selected original Arena answers; response_gpt-4.1-nano is a compatibility column name.",
            "Binning promotes stored float32 scores to float64 before comparison. Scores are not clipped; tiny roundoff values above 1 are included in the final bin.",
            f"The recomputed upper band adds {len(extra)} pair(s) near 0.80 missed by the original matrix-multiplication candidate cutoff. All {len(legacy_pairs)} legacy pairs and their canonical scores are reproduced exactly; extended outputs consistently use the canonical float32 einsum scores.",
        ],
    }
    summary.to_csv(OUT / "answer_similarity_by_query_bin_0p7_to_1.csv", index=False)
    histogram.to_csv(OUT / "answer_similarity_histogram_0p7_to_1.csv", index=False)
    fine_summary.to_csv(OUT / "answer_similarity_by_query_bin_0p7_to_1_fine.csv", index=False)
    fine_histogram.to_csv(OUT / "answer_similarity_histogram_0p7_to_1_fine.csv", index=False)
    (OUT / "summary_0p7_to_1.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print("Extended query similarity range [0.70,1.00]:")
    print(summary.to_string(index=False))


def main():
    pairs = pd.read_parquet(SOURCE)
    # Preserve stored float32 values exactly while comparing to float64 edges.
    # Otherwise a scalar .9 can be cast to float32, moving one 0.899999976 row.
    pairs[["query_sim", "answer_sim"]] = pairs[["query_sim", "answer_sim"]].astype("float64")
    assert not pairs.isna().any().any()
    assert np.isfinite(pairs[["query_sim", "answer_sim"]].to_numpy()).all()
    assert not pairs.duplicated(["query_id_1", "query_id_2"]).any()
    assert (pairs.query_id_1 < pairs.query_id_2).all()
    assert (pairs.query_sim > .8).all()
    assert (pairs.is_equivalent == pairs.answer_sim.ge(.8)).all()

    summaries, histograms = [], []
    for lo, hi, label in zip(QUERY_EDGES[:-1], QUERY_EDGES[1:], QUERY_LABELS):
        answer = pairs.loc[pairs.query_sim.ge(lo) & pairs.query_sim.lt(hi), "answer_sim"]
        quantiles = answer.quantile([.05, .1, .25, .5, .75, .9, .95])
        summaries.append({
            "query_similarity_bin": label,
            "n_pairs": len(answer),
            "answer_mean": float(answer.mean()),
            "answer_std": float(answer.std()),
            "answer_min": float(answer.min()),
            **{f"answer_p{int(q * 100):02}": float(v) for q, v in quantiles.items()},
            "answer_max": float(answer.max()),
            "answer_ge_0_8_count": int(answer.ge(.8).sum()),
            "answer_ge_0_8_rate": float(answer.ge(.8).mean()),
        })
        counts, _ = np.histogram(answer, bins=ANSWER_EDGES)
        assert counts.sum() == len(answer)
        for answer_bin, count in zip(ANSWER_LABELS, counts):
            histograms.append({"query_similarity_bin": label,
                               "answer_similarity_bin": answer_bin,
                               "n_pairs": int(count),
                               "within_query_bin_fraction": float(count / len(answer))})

    summary = pd.DataFrame(summaries)
    assert summary.n_pairs.sum() == len(pairs)
    # Reconcile against the pre-existing 2026-10-25 analysis.
    old = pd.read_csv(ROOT / "analysis/attrsc_lmarena_vcache_assumptions_20261025/pair_similarity_bins.csv")
    assert np.array_equal(summary.n_pairs, old.n)
    assert np.array_equal(summary.answer_ge_0_8_count, old.positives)
    summary.to_csv(OUT / "answer_similarity_by_query_bin.csv", index=False)
    pd.DataFrame(histograms).to_csv(OUT / "answer_similarity_histogram.csv", index=False)

    metadata = {
        "computed_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(SOURCE),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "source_manifest": str(SOURCE.parent / "dataset_manifest.json"),
        "embedding_model": "qwen3-embedding:8b",
        "query_count_in_benchmark": pq.ParquetFile(QUERY_SOURCE).metadata.num_rows,
        "queries_in_pairs": int(np.unique(pairs[["query_id_1", "query_id_2"]].to_numpy()).size),
        "pair_count": len(pairs),
        "answer_ge_0_8_count": int(pairs.answer_sim.ge(.8).sum()),
        "answer_ge_0_8_rate": float(pairs.answer_sim.ge(.8).mean()),
        "query_range": [float(pairs.query_sim.min()), float(pairs.query_sim.max())],
        "answer_range": [float(pairs.answer_sim.min()), float(pairs.answer_sim.max())],
        "answer_mean": float(pairs.answer_sim.mean()),
        "answer_median": float(pairs.answer_sim.median()),
        "pearson_correlation": float(pairs[["query_sim", "answer_sim"]].corr().iloc[0, 1]),
        "spearman_correlation": float(pairs[["query_sim", "answer_sim"]].corr(method="spearman").iloc[0, 1]),
        "checks": {"nulls": 0, "duplicate_unordered_pairs": 0, "self_pairs": 0,
                   "existing_bin_counts_and_positive_counts_match": True},
        "caveats": [
            "Only existing query_sim > 0.8 pairs are included; no estimate for 0.7-0.8 is made.",
            "Each unique unordered query pair has equal weight; queries with many neighbors contribute more pairs.",
            "Answer cosine is a model-dependent similarity proxy, not an independent correctness or reusability judgment.",
            "Answers are selected original Arena answers. response_gpt-4.1-nano is a compatibility column name, not their model provenance.",
            "Exact prompts are deduplicated; the lowest source row ID supplies the canonical answer.",
            "The source is a frozen derived subset of local Arena QA, not all possible pairs of the original corpus.",
            "117 stored answer cosine values slightly exceed 1 (maximum 1.000000715), consistent with float32 roundoff; scores are not clipped and high-end bins include them.",
            "Binning promotes stored float32 scores to float64 before comparison; this matches the existing pandas.cut analysis.",
        ],
    }
    (OUT / "summary.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print(summary.to_string(index=False))
    print(json.dumps({k: metadata[k] for k in ["pair_count", "query_count_in_benchmark", "queries_in_pairs", "answer_ge_0_8_rate"]}))
    summarize_extension(pairs, summary, histograms)


if __name__ == "__main__":
    main()
