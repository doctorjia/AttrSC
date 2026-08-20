"""Reconcile semantic and rule-based labels into final analysis tables."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = ANALYSIS_DIR / "outputs"
DATASET = ROOT / "data" / "vCache_SemBenchmarkLmArena" / "train.parquet"

CATEGORY_LABELS = {
    "multiple_asks": "Multiple asks",
    "multi_step_requirements": "Multi-step requirements",
    "comparison_aggregation": "Comparison / aggregation",
    "multiple_conditions": "Multiple conditions",
    "simple": "Single / non-decomposable",
}


def load_jsonl(path: Path) -> pd.DataFrame:
    return pd.DataFrame(
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )


def main() -> None:
    classes = pd.read_csv(OUTPUT_DIR / "classifications_by_class.csv")
    semantic = load_jsonl(OUTPUT_DIR / "semantic_adjudication.jsonl")

    if len(semantic) != 3500 or semantic["ID_Set"].nunique() != 3500:
        raise ValueError("Semantic adjudication must contain exactly 3,500 unique classes")
    expected_ids = set(classes["ID_Set"])
    actual_ids = set(semantic["ID_Set"])
    if actual_ids != expected_ids:
        raise ValueError(
            f"Semantic class ID mismatch: missing={sorted(expected_ids - actual_ids)[:10]}, "
            f"extra={sorted(actual_ids - expected_ids)[:10]}"
        )

    merged = classes.merge(semantic, on="ID_Set", validate="one_to_one")
    merged["semantic_category_label"] = merged["semantic_category"].map(CATEGORY_LABELS)
    if merged["semantic_category_label"].isna().any():
        raise ValueError("Unmapped semantic category")

    row_source = pq.read_table(DATASET, columns=["id", "ID_Set", "prompt"]).to_pandas()
    row_labels = row_source.merge(
        merged[
            [
                "ID_Set",
                "semantic_complex",
                "semantic_category",
                "semantic_category_label",
                "semantic_confidence",
            ]
        ],
        on="ID_Set",
        how="left",
        validate="many_to_one",
    )
    if row_labels["semantic_complex"].isna().any():
        raise ValueError("Some query rows did not receive a semantic label")

    category_order = [
        "Multi-step requirements",
        "Multiple conditions",
        "Multiple asks",
        "Comparison / aggregation",
        "Single / non-decomposable",
    ]
    category_summary = (
        merged.groupby(["semantic_category_label", "semantic_complex"], as_index=False)
        .agg(
            classes=("ID_Set", "size"),
            queries=("class_size", "sum"),
            mean_confidence=("semantic_confidence", "mean"),
        )
        .rename(columns={"semantic_category_label": "category"})
    )
    category_summary["query_share"] = category_summary["queries"] / len(row_labels)
    category_summary["class_share"] = category_summary["classes"] / len(merged)
    category_summary["sort_order"] = category_summary["category"].map(
        {label: index for index, label in enumerate(category_order)}
    )
    category_summary = category_summary.sort_values("sort_order").drop(columns="sort_order")

    methods = []
    for method, column, note in [
        (
            "Semantic adjudication (primary)",
            "semantic_complex",
            "Local qwen3.5:9b, temperature 0, canonical prompt per semantic class",
        ),
        (
            "Structural rules",
            "complex_structural",
            "Explicit multi-ask, multi-step, enumeration, comparison, or aggregation signals",
        ),
        (
            "Broad rules incl. typed conditions",
            "complex_primary",
            "Structural rules plus at least two spaCy-recognized entities/numeric/time/location conditions",
        ),
    ]:
        selected = merged[column].astype(bool)
        query_count = int(merged.loc[selected, "class_size"].sum())
        methods.append(
            {
                "method": method,
                "complex_classes": int(selected.sum()),
                "complex_class_share": float(selected.mean()),
                "complex_queries": query_count,
                "complex_query_share": float(query_count / len(row_labels)),
                "note": note,
            }
        )
    method_summary = pd.DataFrame(methods)

    primary_mask = merged["semantic_complex"].astype(bool)
    primary_queries = int(merged.loc[primary_mask, "class_size"].sum())
    low_confidence = merged["semantic_confidence"] < 0.8
    agreement_primary = (
        merged["semantic_complex"].astype(bool)
        == merged["complex_primary"].astype(bool)
    )
    agreement_structural = (
        merged["semantic_complex"].astype(bool)
        == merged["complex_structural"].astype(bool)
    )

    summary = {
        "source": str(DATASET.relative_to(ROOT)),
        "query_rows": int(len(row_labels)),
        "semantic_classes": int(len(merged)),
        "primary_complex_queries": primary_queries,
        "primary_complex_query_share": primary_queries / len(row_labels),
        "primary_simple_queries": int(len(row_labels) - primary_queries),
        "primary_complex_classes": int(primary_mask.sum()),
        "primary_complex_class_share": float(primary_mask.mean()),
        "low_confidence_classes_lt_0_8": int(low_confidence.sum()),
        "low_confidence_queries_lt_0_8": int(merged.loc[low_confidence, "class_size"].sum()),
        "semantic_vs_structural_class_agreement": float(agreement_structural.mean()),
        "semantic_vs_structural_query_weighted_agreement": float(
            merged.loc[agreement_structural, "class_size"].sum() / len(row_labels)
        ),
        "semantic_vs_broad_rule_class_agreement": float(agreement_primary.mean()),
        "semantic_vs_broad_rule_query_weighted_agreement": float(
            merged.loc[agreement_primary, "class_size"].sum() / len(row_labels)
        ),
        "classification_unit": (
            "minimum-id canonical prompt per ID_Set, with one semantic label propagated "
            "to every paraphrase in that class"
        ),
        "primary_method": (
            "local qwen3.5:9b semantic adjudication at temperature 0 with validated JSON; "
            "complex means at least two atomic asks/subtasks, two substantive conditions/"
            "requirements, or a comparison/ranking/aggregation"
        ),
        "important_caveat": (
            "model-assisted analytical labels, not human gold annotations; aggregate "
            "structural-rule estimate is reported as a sensitivity check"
        ),
    }

    disagreement = merged[
        merged["semantic_complex"].astype(bool)
        != merged["complex_structural"].astype(bool)
    ].copy()
    disagreement["direction"] = disagreement.apply(
        lambda row: (
            "semantic_complex_rule_simple"
            if bool(row["semantic_complex"])
            else "semantic_simple_rule_complex"
        ),
        axis=1,
    )
    disagreement_examples = (
        disagreement.groupby("direction", group_keys=False)
        .apply(lambda group: group.sample(n=min(25, len(group)), random_state=20260819), include_groups=False)
        .reset_index(drop=True)
    )

    merged.to_csv(OUTPUT_DIR / "final_classifications_by_class.csv", index=False)
    row_labels.to_parquet(OUTPUT_DIR / "final_classifications_by_query.parquet", index=False)
    category_summary.to_csv(OUTPUT_DIR / "final_category_summary.csv", index=False)
    method_summary.to_csv(OUTPUT_DIR / "method_sensitivity.csv", index=False)
    disagreement_examples.to_csv(OUTPUT_DIR / "disagreement_examples.csv", index=False)
    (OUTPUT_DIR / "final_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    print(json.dumps(summary, indent=2))
    print("\nSemantic category summary")
    print(category_summary.to_string(index=False))
    print("\nMethod sensitivity")
    print(method_summary.to_string(index=False))


if __name__ == "__main__":
    main()
