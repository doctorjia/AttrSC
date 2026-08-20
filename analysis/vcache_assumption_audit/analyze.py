"""Audit vCache's IID and sigmoid assumptions on SemBenchmarkLMArena.

The script uses only the official local parquet plus the manual benchmark audit
in ``docs/bad_bench_data.xlsx``.  It writes bounded CSV/JSON evidence under
``analysis/vcache_assumption_audit/outputs``.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
PARQUET = ROOT / "data" / "vCache_SemBenchmarkLmArena" / "train.parquet"
WORKBOOK = ROOT / "docs" / "bad_bench_data.xlsx"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
EMBEDDING_COLUMN = "emb_text-embedding-3-small"


def load_sheet(workbook: openpyxl.Workbook, sheet: str) -> pd.DataFrame:
    rows = list(workbook[sheet].iter_rows(values_only=True))
    frame = pd.DataFrame(rows[1:], columns=rows[0])
    frame["sheet"] = sheet
    return frame


def normalize_prompt(value: str) -> str:
    text = unicodedata.normalize("NFKC", str(value)).lower()
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r'["“”‘’\']', "", text)


def parse_embedding(value: str) -> np.ndarray:
    vector = np.fromstring(value.strip()[1:-1], sep=",", dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if not vector.size or not math.isfinite(norm) or norm == 0:
        raise ValueError("Invalid embedding value")
    return vector / norm


def load_selected_embeddings(ids: set[int]) -> dict[int, np.ndarray]:
    vectors: dict[int, np.ndarray] = {}
    parquet = pq.ParquetFile(PARQUET)
    for batch in parquet.iter_batches(
        batch_size=512, columns=["id", EMBEDDING_COLUMN]
    ):
        values = batch.to_pydict()
        for prompt_id, raw_vector in zip(
            values["id"], values[EMBEDDING_COLUMN], strict=True
        ):
            prompt_id = int(prompt_id)
            if prompt_id in ids:
                vectors[prompt_id] = parse_embedding(raw_vector)
    missing = ids.difference(vectors)
    if missing:
        raise RuntimeError(f"Missing {len(missing)} requested embeddings")
    return vectors


def fit_sigmoid(similarity: np.ndarray, label: np.ndarray) -> dict[str, float]:
    """Fit Eq. 9 with t in [0,1] and gamma > 0 by BCE minimization."""

    def objective(theta: np.ndarray) -> float:
        threshold, log_gamma = theta
        gamma = math.exp(float(log_gamma))
        logits = np.clip(gamma * (similarity - threshold), -40, 40)
        probability = 1.0 / (1.0 + np.exp(-logits))
        return float(log_loss(label, probability, labels=[0, 1]))

    result = minimize(
        objective,
        x0=np.array([0.8, math.log(10.0)]),
        method="L-BFGS-B",
        bounds=[(0.0, 1.0), (math.log(1e-4), math.log(1e4))],
    )
    threshold = float(result.x[0])
    gamma = math.exp(float(result.x[1]))
    probability = 1.0 / (
        1.0 + np.exp(-np.clip(gamma * (similarity - threshold), -40, 40))
    )
    return {
        "success": bool(result.success),
        "threshold": threshold,
        "gamma": gamma,
        "log_loss": float(log_loss(label, probability, labels=[0, 1])),
        "brier": float(brier_score_loss(label, probability)),
        "auc": float(roc_auc_score(label, probability)),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    base = pq.read_table(PARQUET, columns=["id", "prompt", "ID_Set"]).to_pandas()
    base["id"] = base["id"].astype(int)
    base["ID_Set"] = base["ID_Set"].astype(int)
    base["slot"] = base["id"] - (base["ID_Set"] - 1) * 24
    base["role"] = np.where(base["slot"].eq(1), "original", "synthetic_variant")

    workbook = openpyxl.load_workbook(WORKBOOK, read_only=True, data_only=True)
    high_medium = load_sheet(workbook, "Bad_Bench_Data")
    low = load_sheet(workbook, "低严重度_L1_L9")
    for frame in (high_medium, low):
        frame["prompt ID"] = frame["prompt ID"].astype(int)
        frame["class ID"] = frame["class ID"].astype(int)

    n_rows = len(base)
    class_sizes = base.groupby("ID_Set").size()

    # Physical-order diagnostic.  This distinguishes a random-looking replay
    # order from the hierarchical dependence introduced during construction.
    physical_classes = base["ID_Set"].to_numpy()
    adjacent_same = int(np.sum(physical_classes[1:] == physical_classes[:-1]))
    expected_adjacent_probability = float(
        np.sum(class_sizes.to_numpy() * (class_sizes.to_numpy() - 1))
        / (n_rows * (n_rows - 1))
    )
    expected_adjacent_count = expected_adjacent_probability * (n_rows - 1)

    # Error-rate shift between real originals and GPT-generated variants.
    high_medium_joined = high_medium.merge(
        base[["id", "slot", "role"]], left_on="prompt ID", right_on="id", how="left"
    )
    role_table = []
    for role, role_rows in base.groupby("role"):
        role_bad = high_medium_joined[high_medium_joined["role"].eq(role)]
        role_table.append(
            {
                "role": role,
                "rows": int(len(role_rows)),
                "high_medium_errors": int(len(role_bad)),
                "error_rate": float(len(role_bad) / len(role_rows)),
                "high_errors": int(
                    role_bad["严重程度（低、中、高）"].eq("高").sum()
                ),
                "medium_errors": int(
                    role_bad["严重程度（低、中、高）"].eq("中").sum()
                ),
            }
        )
    role_rates = pd.DataFrame(role_table).sort_values("role")
    original = role_rates.set_index("role").loc["original"]
    synthetic = role_rates.set_index("role").loc["synthetic_variant"]
    contingency = [
        [
            int(original.high_medium_errors),
            int(original.rows - original.high_medium_errors),
        ],
        [
            int(synthetic.high_medium_errors),
            int(synthetic.rows - synthetic.high_medium_errors),
        ],
    ]
    _, role_fisher_p = fisher_exact(contingency)
    synthetic_vs_original_rr = float(synthetic.error_rate / original.error_rate)

    slot_profile = base.groupby("slot").size().rename("rows").to_frame()
    slot_profile = slot_profile.join(
        high_medium_joined.groupby("slot").size().rename("high_medium_errors")
    ).fillna(0)
    slot_profile["error_rate"] = (
        slot_profile["high_medium_errors"] / slot_profile["rows"]
    )
    slot_profile.reset_index().to_csv(OUTPUT_DIR / "slot_profile.csv", index=False)
    role_rates.to_csv(OUTPUT_DIR / "role_error_rates.csv", index=False)

    # Exact duplicate contradictions.  Identical text maps to identical vectors,
    # but the benchmark labels cross-class reuse as incorrect.
    exact_groups = base.groupby("prompt").agg(
        rows=("id", "size"), classes=("ID_Set", "nunique")
    )
    duplicate_rows = base[base["prompt"].isin(exact_groups[exact_groups.rows >= 2].index)]
    exact_pairs = duplicate_rows.merge(duplicate_rows, on="prompt", suffixes=("_a", "_b"))
    exact_pairs = exact_pairs[exact_pairs["id_a"] < exact_pairs["id_b"]]
    exact_pairs["same_class"] = exact_pairs["ID_Set_a"].eq(exact_pairs["ID_Set_b"])

    cross_groups = exact_groups[exact_groups.classes >= 2]
    cross_rows = base[base["prompt"].isin(cross_groups.index)].copy()
    original_cross_rows = cross_rows[cross_rows.role.eq("original")]
    duplicate_original_groups = original_cross_rows.groupby("prompt").filter(
        lambda frame: frame.ID_Set.nunique() >= 2
    )
    different_text_count = (
        base.groupby("ID_Set")["prompt"].nunique().sub(1).clip(lower=0).to_dict()
    )
    cross_rows["has_lower_similarity_positive"] = cross_rows["ID_Set"].map(
        lambda class_id: different_text_count[int(class_id)] > 0
    )

    # Count deterministic high-s negative / lower-s positive inversions at the
    # cached-entry level.  Different strings have observed cosine < 1 in the
    # embedding audit below; raw-identical strings have cosine exactly 1.
    group_class_counts = (
        cross_rows.groupby(["prompt", "ID_Set"]).size().rename("same_text_same_class")
    )
    group_totals = cross_rows.groupby("prompt").size().rename("same_text_all_classes")
    cross_entry_panel = cross_rows.join(group_class_counts, on=["prompt", "ID_Set"]).join(
        group_totals, on="prompt"
    )
    cross_entry_panel["exact_negative_observations"] = (
        cross_entry_panel["same_text_all_classes"]
        - cross_entry_panel["same_text_same_class"]
    )
    class_nonidentical_counts = (
        base.groupby(["ID_Set", "prompt"]).size().groupby(level=0).sum()
    )
    class_total_map = base.groupby("ID_Set").size().to_dict()
    same_text_class_map = group_class_counts.to_dict()
    cross_entry_panel["lower_similarity_positive_observations"] = cross_entry_panel.apply(
        lambda row: int(class_total_map[int(row["ID_Set"])] - same_text_class_map[(row["prompt"], int(row["ID_Set"]))]),
        axis=1,
    )
    cross_entry_panel["inversion_pairs"] = (
        cross_entry_panel["exact_negative_observations"]
        * cross_entry_panel["lower_similarity_positive_observations"]
    )

    cross_examples = (
        cross_rows.groupby("prompt")
        .agg(
            rows=("id", "size"),
            classes=("ID_Set", "nunique"),
            class_ids=("ID_Set", lambda values: ", ".join(map(str, sorted(set(values))))),
            prompt_ids=("id", lambda values: ", ".join(map(str, sorted(values)[:12]))),
        )
        .sort_values(["rows", "classes"], ascending=False)
        .reset_index()
        .head(25)
    )
    cross_examples.to_csv(OUTPUT_DIR / "cross_class_exact_examples.csv", index=False)

    # Manual-correction panel: choose one unflagged anchor per affected class,
    # then label each peer with the high/medium manual audit.
    bad_ids = set(high_medium["prompt ID"].tolist())
    affected_classes = sorted(high_medium["class ID"].unique().tolist())
    panel_rows = []
    all_bad_classes = []
    anchor_by_class: dict[int, int] = {}
    for class_id in affected_classes:
        class_rows = base[base["ID_Set"].eq(class_id)].sort_values("id")
        clean_rows = class_rows[~class_rows["id"].isin(bad_ids)]
        if clean_rows.empty:
            all_bad_classes.append(class_id)
            continue
        anchor_id = int(clean_rows.iloc[0]["id"])
        anchor_by_class[class_id] = anchor_id
        for row in class_rows.itertuples(index=False):
            if int(row.id) == anchor_id:
                continue
            audit = high_medium[high_medium["prompt ID"].eq(int(row.id))]
            panel_rows.append(
                {
                    "class_id": class_id,
                    "anchor_id": anchor_id,
                    "query_id": int(row.id),
                    "manual_correct": int(int(row.id) not in bad_ids),
                    "category": "unflagged" if audit.empty else str(audit.iloc[0]["类别总结"]),
                    "severity": "unflagged" if audit.empty else str(audit.iloc[0]["严重程度（低、中、高）"]),
                    "anchor_prompt": str(base.loc[base["id"].eq(anchor_id), "prompt"].iloc[0]),
                    "query_prompt": str(row.prompt),
                }
            )
    panel = pd.DataFrame(panel_rows)

    # For every cross-class exact duplicate occurrence, choose one same-class,
    # different-text peer.  This verifies with the released embeddings that the
    # benchmark contains s=1 negative outcomes above lower-s positive outcomes.
    positive_peer_by_entry: dict[int, int] = {}
    for row in cross_rows.itertuples(index=False):
        peers = base[
            base["ID_Set"].eq(int(row.ID_Set)) & base["prompt"].ne(str(row.prompt))
        ].sort_values("id")
        if not peers.empty:
            positive_peer_by_entry[int(row.id)] = int(peers.iloc[0]["id"])

    needed_ids = set(panel["anchor_id"]).union(panel["query_id"])
    needed_ids.update(cross_rows["id"].astype(int).tolist())
    needed_ids.update(positive_peer_by_entry.values())
    embeddings = load_selected_embeddings(needed_ids)
    panel["similarity"] = panel.apply(
        lambda row: float(
            np.dot(embeddings[int(row["anchor_id"])], embeddings[int(row["query_id"])])
        ),
        axis=1,
    )
    panel.to_parquet(OUTPUT_DIR / "manual_correction_similarity_panel.parquet", index=False)

    exact_cross_pair_rows = exact_pairs[~exact_pairs.same_class].copy()
    exact_cross_pair_rows["embedding_similarity"] = exact_cross_pair_rows.apply(
        lambda row: float(
            np.dot(embeddings[int(row["id_a"])], embeddings[int(row["id_b"])])
        ),
        axis=1,
    )
    exact_cross_pair_rows[
        ["id_a", "ID_Set_a", "id_b", "ID_Set_b", "embedding_similarity", "prompt"]
    ].to_csv(OUTPUT_DIR / "cross_class_exact_pair_similarities.csv", index=False)

    verified_inversions = []
    for entry_id, peer_id in positive_peer_by_entry.items():
        entry_row = base.loc[base.id.eq(entry_id)].iloc[0]
        exact_negative_rows = cross_rows[
            cross_rows.prompt.eq(entry_row.prompt)
            & cross_rows.ID_Set.ne(int(entry_row.ID_Set))
        ]
        exact_negative_similarity = max(
            float(np.dot(embeddings[entry_id], embeddings[int(negative_id)]))
            for negative_id in exact_negative_rows.id
        )
        positive_similarity = float(np.dot(embeddings[entry_id], embeddings[peer_id]))
        verified_inversions.append(
            {
                "entry_id": entry_id,
                "class_id": int(entry_row.ID_Set),
                "exact_negative_similarity": exact_negative_similarity,
                "lower_similarity_positive_id": peer_id,
                "lower_similarity_positive": positive_similarity,
                "strict_inversion": bool(exact_negative_similarity > positive_similarity),
            }
        )
    verified_inversions_frame = pd.DataFrame(verified_inversions)
    verified_inversions_frame.to_csv(
        OUTPUT_DIR / "verified_exact_negative_inversions.csv", index=False
    )

    correct_similarity = panel.loc[panel.manual_correct.eq(1), "similarity"].to_numpy()
    incorrect_similarity = panel.loc[panel.manual_correct.eq(0), "similarity"].to_numpy()
    mann_whitney = mannwhitneyu(
        correct_similarity, incorrect_similarity, alternative="two-sided"
    )
    overall_spearman = spearmanr(panel["similarity"], panel["manual_correct"])

    similarity = panel["similarity"].to_numpy(dtype=float)
    label = panel["manual_correct"].to_numpy(dtype=int)
    sigmoid_fit = fit_sigmoid(similarity, label)
    sigmoid_probability = 1.0 / (
        1.0
        + np.exp(
            -np.clip(
                sigmoid_fit["gamma"]
                * (similarity - sigmoid_fit["threshold"]),
                -40,
                40,
            )
        )
    )
    panel["eq9_probability"] = sigmoid_probability
    base_probability = float(label.mean())
    constant_probability = np.full_like(similarity, base_probability, dtype=float)
    constant_fit = {
        "probability": base_probability,
        "log_loss": float(log_loss(label, constant_probability, labels=[0, 1])),
        "brier": float(brier_score_loss(label, constant_probability)),
    }

    panel["similarity_bin"] = pd.qcut(
        panel["similarity"], q=10, duplicates="drop"
    )
    bins = (
        panel.groupby("similarity_bin", observed=True)
        .agg(
            min_similarity=("similarity", "min"),
            max_similarity=("similarity", "max"),
            mean_similarity=("similarity", "mean"),
            observations=("manual_correct", "size"),
            manually_correct=("manual_correct", "sum"),
            correctness_rate=("manual_correct", "mean"),
            eq9_predicted_rate=("eq9_probability", "mean"),
        )
        .reset_index(drop=True)
    )
    bins["bin"] = np.arange(1, len(bins) + 1)
    bins["calibration_residual"] = (
        bins["correctness_rate"] - bins["eq9_predicted_rate"]
    )
    bins.to_csv(OUTPUT_DIR / "sigmoid_quantile_bins.csv", index=False)
    bin_decreases = int(np.sum(np.diff(bins["correctness_rate"].to_numpy()) < 0))

    # Per-class overlap and direction diagnostics.
    class_diagnostics = []
    for class_id, group in panel.groupby("class_id"):
        good = group[group.manual_correct.eq(1)]["similarity"].to_numpy()
        bad = group[group.manual_correct.eq(0)]["similarity"].to_numpy()
        if not len(good) or not len(bad):
            continue
        inversion_count = int(np.sum(bad[:, None] > good[None, :]))
        ties = int(np.sum(bad[:, None] == good[None, :]))
        correlation = spearmanr(group["similarity"], group["manual_correct"]).statistic
        class_diagnostics.append(
            {
                "class_id": int(class_id),
                "observations": int(len(group)),
                "good": int(len(good)),
                "bad": int(len(bad)),
                "median_good_similarity": float(np.median(good)),
                "median_bad_similarity": float(np.median(bad)),
                "max_bad_similarity": float(np.max(bad)),
                "min_good_similarity": float(np.min(good)),
                "has_strict_inversion": bool(inversion_count > 0),
                "inversion_pairs": inversion_count,
                "tied_pairs": ties,
                "good_bad_pairs": int(len(good) * len(bad)),
                "spearman": None if pd.isna(correlation) else float(correlation),
            }
        )
    class_diagnostics_frame = pd.DataFrame(class_diagnostics)
    class_diagnostics_frame.to_csv(
        OUTPUT_DIR / "per_class_sigmoid_diagnostics.csv", index=False
    )

    category_similarity = (
        panel.groupby(["manual_correct", "category"])
        .agg(
            observations=("query_id", "size"),
            median_similarity=("similarity", "median"),
            mean_similarity=("similarity", "mean"),
            p90_similarity=("similarity", lambda values: values.quantile(0.9)),
        )
        .reset_index()
        .sort_values(["manual_correct", "observations"], ascending=[True, False])
    )
    category_similarity.to_csv(OUTPUT_DIR / "category_similarity.csv", index=False)

    high_similarity_bad_examples = (
        panel[panel.manual_correct.eq(0)]
        .sort_values("similarity", ascending=False)
        .assign(
            anchor_excerpt=lambda frame: frame.anchor_prompt.str.replace("\n", " ").str.slice(0, 320),
            query_excerpt=lambda frame: frame.query_prompt.str.replace("\n", " ").str.slice(0, 320),
        )[
            [
                "class_id",
                "anchor_id",
                "query_id",
                "category",
                "severity",
                "similarity",
                "anchor_excerpt",
                "query_excerpt",
            ]
        ]
        .head(50)
    )
    high_similarity_bad_examples.to_csv(
        OUTPUT_DIR / "high_similarity_bad_examples.csv", index=False
    )

    category_counts = (
        high_medium.groupby(["类别总结", "严重程度（低、中、高）"])
        .size()
        .rename("rows")
        .reset_index()
    )
    category_counts.to_csv(OUTPUT_DIR / "manual_audit_category_counts.csv", index=False)

    summary = {
        "sources": {
            "parquet": str(PARQUET.relative_to(ROOT)),
            "workbook": str(WORKBOOK.relative_to(ROOT)),
            "embedding_column": EMBEDDING_COLUMN,
        },
        "dataset": {
            "rows": n_rows,
            "classes": int(base.ID_Set.nunique()),
            "class_size_min": int(class_sizes.min()),
            "class_size_median": float(class_sizes.median()),
            "class_size_max": int(class_sizes.max()),
            "original_rows": int(base.role.eq("original").sum()),
            "synthetic_variant_rows": int(base.role.eq("synthetic_variant").sum()),
            "slot_24_rows": int(base.slot.eq(24).sum()),
        },
        "manual_audit": {
            "high_medium_rows": int(len(high_medium)),
            "high_rows": int(high_medium["严重程度（低、中、高）"].eq("高").sum()),
            "medium_rows": int(high_medium["严重程度（低、中、高）"].eq("中").sum()),
            "affected_classes": int(high_medium["class ID"].nunique()),
            "all_high_medium_flagged_classes": int(len(all_bad_classes)),
            "low_sheet_rows": int(len(low)),
        },
        "iid_evidence": {
            "physical_adjacent_same_class_observed": adjacent_same,
            "physical_adjacent_same_class_expected_under_random_permutation": expected_adjacent_count,
            "physical_adjacent_same_class_observed_rate": float(adjacent_same / (n_rows - 1)),
            "physical_adjacent_same_class_expected_rate": expected_adjacent_probability,
            "synthetic_vs_original_error_rate_ratio": synthetic_vs_original_rr,
            "original_high_medium_error_rate": float(original.error_rate),
            "synthetic_high_medium_error_rate": float(synthetic.error_rate),
            "role_error_rate_fisher_p": float(role_fisher_p),
        },
        "exact_duplicate_label_contradictions": {
            "raw_exact_duplicate_groups": int((exact_groups.rows >= 2).sum()),
            "raw_exact_duplicate_rows": int(exact_groups.loc[exact_groups.rows >= 2, "rows"].sum()),
            "raw_cross_class_duplicate_groups": int(len(cross_groups)),
            "raw_cross_class_duplicate_rows": int(cross_groups.rows.sum()),
            "cross_class_duplicate_original_groups": int(
                duplicate_original_groups.prompt.nunique()
            ),
            "cross_class_duplicate_original_rows": int(len(duplicate_original_groups)),
            "raw_exact_pairs": int(len(exact_pairs)),
            "within_class_exact_pairs_labeled_correct": int(exact_pairs.same_class.sum()),
            "cross_class_exact_pairs_labeled_incorrect": int((~exact_pairs.same_class).sum()),
            "cross_class_share_of_exact_pairs": float((~exact_pairs.same_class).mean()),
            "cross_class_exact_embedding_similarity_min": float(
                exact_cross_pair_rows.embedding_similarity.min()
            ),
            "cross_class_exact_embedding_similarity_median": float(
                exact_cross_pair_rows.embedding_similarity.median()
            ),
            "cached_entries_with_exact_negative_and_lower_similarity_positive": int(
                cross_entry_panel[
                    cross_entry_panel.exact_negative_observations.gt(0)
                    & cross_entry_panel.lower_similarity_positive_observations.gt(0)
                ]["id"].nunique()
            ),
            "deterministic_inversion_pairs": int(cross_entry_panel.inversion_pairs.sum()),
            "embedding_verified_strict_inversion_entries": int(
                verified_inversions_frame.strict_inversion.sum()
            ),
            "embedding_verified_entries": int(len(verified_inversions_frame)),
            "median_lower_similarity_positive": float(
                verified_inversions_frame.lower_similarity_positive.median()
            ),
        },
        "manual_correction_sigmoid_panel": {
            "classes_with_clean_anchor": int(panel.class_id.nunique()),
            "observations": int(len(panel)),
            "manually_incorrect": int(panel.manual_correct.eq(0).sum()),
            "manually_correct": int(panel.manual_correct.eq(1).sum()),
            "median_similarity_incorrect": float(np.median(incorrect_similarity)),
            "median_similarity_correct": float(np.median(correct_similarity)),
            "mann_whitney_p": float(mann_whitney.pvalue),
            "overall_spearman": float(overall_spearman.statistic),
            "overall_spearman_p": float(overall_spearman.pvalue),
            "sigmoid_eq9_fit": sigmoid_fit,
            "constant_fit": constant_fit,
            "quantile_bin_decreases": bin_decreases,
            "max_abs_quantile_calibration_residual": float(
                bins.calibration_residual.abs().max()
            ),
            "mixed_label_classes": int(len(class_diagnostics_frame)),
            "classes_with_strict_similarity_inversion": int(
                class_diagnostics_frame.has_strict_inversion.sum()
            ),
            "negative_spearman_classes": int(
                class_diagnostics_frame.spearman.dropna().lt(0).sum()
            ),
            "positive_spearman_classes": int(
                class_diagnostics_frame.spearman.dropna().gt(0).sum()
            ),
            "all_inversion_pairs": int(class_diagnostics_frame.inversion_pairs.sum()),
            "all_good_bad_pairs": int(class_diagnostics_frame.good_bad_pairs.sum()),
        },
    }
    with (OUTPUT_DIR / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
