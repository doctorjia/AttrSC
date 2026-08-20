"""Profile SemBenchmarkLMArena and classify decomposable query complexity.

The dataset contains paraphrase classes.  We classify the canonical prompt
(the minimum ``id`` in each ``ID_Set``) and propagate that semantic label to
all variants in the class.  This avoids treating punctuation changes in a
paraphrase as a change in semantic complexity.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import spacy


ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data" / "vCache_SemBenchmarkLmArena" / "train.parquet"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

TYPED_ENTITY_LABELS = {
    "PERSON",
    "ORG",
    "PRODUCT",
    "EVENT",
    "WORK_OF_ART",
    "NORP",
    "FAC",
    "GPE",
    "LOC",
    "DATE",
    "TIME",
    "MONEY",
    "QUANTITY",
    "PERCENT",
    "CARDINAL",
    "ORDINAL",
}

REQUEST_LEMMAS = {
    "analyze",
    "answer",
    "assess",
    "calculate",
    "compare",
    "contrast",
    "create",
    "define",
    "describe",
    "design",
    "determine",
    "develop",
    "discuss",
    "evaluate",
    "explain",
    "find",
    "generate",
    "give",
    "identify",
    "implement",
    "include",
    "list",
    "make",
    "name",
    "outline",
    "provide",
    "recommend",
    "show",
    "state",
    "summarize",
    "tell",
    "write",
}

COMPARISON_RE = re.compile(
    r"\b(compare|contrast|versus|vs\.?|differences? between|"
    r"similarities? (?:and|between)|pros and cons|"
    r"advantages? and disadvantages?|better than|worse than)\b",
    re.IGNORECASE,
)
AGGREGATION_RE = re.compile(
    r"\b(total|sum|average|mean|median|aggregate|combined|overall|"
    r"all of|each of|rank(?:ing)?|top\s+\d+|bottom\s+\d+)\b",
    re.IGNORECASE,
)
INLINE_ENUM_RE = re.compile(
    r"(?m)(?:^|[\s;(])(?:\(?[1-9][0-9]?[.)]|\([a-z]\)|[a-z][.)])\s+"
)
LINE_ITEM_RE = re.compile(r"(?m)^\s*(?:[-*\u2022]|\d+[.)]|[a-zA-Z][.)])\s+")


def normalized_constraint_count(doc, is_enumerated: bool) -> int:
    """Count distinct typed conditions recognized by spaCy NER."""
    constraints: set[tuple[str, str]] = set()
    for entity in doc.ents:
        if entity.label_ not in TYPED_ENTITY_LABELS:
            continue
        value = re.sub(r"\s+", " ", entity.text.strip().lower())
        if not value:
            continue
        if is_enumerated and value in {
            "first",
            "second",
            "third",
            "fourth",
            "fifth",
        }:
            continue
        constraints.add((entity.label_, value))
    return len(constraints)


def classify_prompt(text: str, doc) -> dict[str, object]:
    """Return transparent semantic-complexity signals for one prompt."""
    is_enumerated = (
        len(INLINE_ENUM_RE.findall(text)) >= 2
        or len(LINE_ITEM_RE.findall(text)) >= 2
    )

    sentence_roots = []
    request_verbs = []
    for sentence in doc.sents:
        root = sentence.root
        if root.pos_ in {"VERB", "AUX"}:
            sentence_roots.append(root)
        for token in sentence:
            if (
                token.pos_ == "VERB"
                and token.lemma_.lower() in REQUEST_LEMMAS
                and (token.dep_ in {"ROOT", "conj"} or token.head.dep_ == "ROOT")
            ):
                request_verbs.append(token)

    question_or_request = "?" in text or bool(request_verbs)
    signals = {
        "multi_question": text.count("?") >= 2,
        "enumerated_parts": is_enumerated,
        "comparison": bool(COMPARISON_RE.search(text)),
        "aggregation": bool(AGGREGATION_RE.search(text)),
        "multi_request": len({token.i for token in request_verbs}) >= 2,
        "multi_sentence_request": len(sentence_roots) >= 2 and question_or_request,
        "typed_condition_count": normalized_constraint_count(doc, is_enumerated),
    }
    signals["multi_condition"] = signals["typed_condition_count"] >= 2

    structural_keys = (
        "multi_question",
        "enumerated_parts",
        "comparison",
        "aggregation",
        "multi_request",
        "multi_sentence_request",
    )
    structural = any(bool(signals[key]) for key in structural_keys)
    complex_primary = structural or bool(signals["multi_condition"])

    # Exclusive category for a clean part-to-whole visualization.  More
    # explicit decompositions take precedence over broad condition counts.
    if signals["multi_question"] or signals["multi_request"] or signals["multi_sentence_request"]:
        category = "Multiple asks / steps"
    elif signals["enumerated_parts"]:
        category = "Enumerated requirements"
    elif signals["comparison"] or signals["aggregation"]:
        category = "Comparison / aggregation"
    elif signals["multi_condition"]:
        category = "Multiple typed conditions"
    else:
        category = "Single / non-decomposable"

    return {
        **signals,
        "complex_structural": structural,
        "complex_primary": complex_primary,
        "category": category,
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    parquet = pq.ParquetFile(DATASET)
    columns = ["id", "ID_Set", "prompt", "dataset_name"]
    table = parquet.read(columns=columns)
    rows = table.to_pandas()

    canonical_indices = rows.groupby("ID_Set", sort=True)["id"].idxmin()
    canonical = rows.loc[canonical_indices].sort_values("ID_Set").copy()
    class_sizes = rows.groupby("ID_Set").size().rename("class_size")
    canonical = canonical.join(class_sizes, on="ID_Set")

    nlp = spacy.load("en_core_web_sm")
    prompt_text = canonical["prompt"].fillna("").astype(str)
    labels = [
        classify_prompt(text, doc)
        for text, doc in zip(
            prompt_text,
            nlp.pipe(prompt_text, batch_size=64),
            strict=True,
        )
    ]
    label_frame = pd.DataFrame(labels, index=canonical.index)
    canonical = pd.concat([canonical, label_frame], axis=1)

    row_labels = rows[["id", "ID_Set", "prompt"]].merge(
        canonical[
            [
                "ID_Set",
                "complex_primary",
                "complex_structural",
                "category",
            ]
        ],
        on="ID_Set",
        how="left",
        validate="many_to_one",
    )

    class_category = (
        canonical.groupby(["category", "complex_primary"], as_index=False)
        .agg(classes=("ID_Set", "size"), queries=("class_size", "sum"))
        .sort_values(["complex_primary", "queries"], ascending=[False, False])
    )
    class_category["query_share"] = class_category["queries"] / len(rows)
    class_category["class_share"] = class_category["classes"] / len(canonical)

    signal_rows = []
    signal_columns = [
        "multi_question",
        "enumerated_parts",
        "comparison",
        "aggregation",
        "multi_request",
        "multi_sentence_request",
        "multi_condition",
    ]
    for signal in signal_columns:
        selected = canonical[signal].astype(bool)
        signal_rows.append(
            {
                "signal": signal,
                "classes": int(selected.sum()),
                "queries": int(canonical.loc[selected, "class_size"].sum()),
                "query_share": float(canonical.loc[selected, "class_size"].sum() / len(rows)),
            }
        )
    signal_summary = pd.DataFrame(signal_rows).sort_values("queries", ascending=False)

    primary_classes = int(canonical["complex_primary"].sum())
    primary_queries = int(canonical.loc[canonical["complex_primary"], "class_size"].sum())
    structural_classes = int(canonical["complex_structural"].sum())
    structural_queries = int(canonical.loc[canonical["complex_structural"], "class_size"].sum())

    prompt_normalized = rows["prompt"].fillna("").str.strip().str.replace(r"\s+", " ", regex=True)
    summary = {
        "source": str(DATASET.relative_to(ROOT)),
        "parquet_rows": int(parquet.metadata.num_rows),
        "loaded_rows": int(len(rows)),
        "columns_in_parquet": int(parquet.metadata.num_columns),
        "semantic_classes": int(rows["ID_Set"].nunique()),
        "unique_ids": int(rows["id"].nunique()),
        "unique_prompt_strings": int(rows["prompt"].nunique(dropna=True)),
        "normalized_unique_prompt_strings": int(prompt_normalized.nunique()),
        "null_prompts": int(rows["prompt"].isna().sum()),
        "duplicate_ids": int(rows["id"].duplicated().sum()),
        "class_size_min": int(class_sizes.min()),
        "class_size_median": float(class_sizes.median()),
        "class_size_max": int(class_sizes.max()),
        "primary_complex_classes": primary_classes,
        "primary_complex_class_share": primary_classes / len(canonical),
        "primary_complex_queries": primary_queries,
        "primary_complex_query_share": primary_queries / len(rows),
        "structural_complex_classes": structural_classes,
        "structural_complex_class_share": structural_classes / len(canonical),
        "structural_complex_queries": structural_queries,
        "structural_complex_query_share": structural_queries / len(rows),
        "classification_unit": "minimum-id canonical prompt per ID_Set, propagated to all class variants",
        "primary_definition": (
            "at least one explicit multi-ask, multi-step, enumeration, comparison, "
            "aggregation, or at least two distinct spaCy-recognized typed conditions"
        ),
        "structural_definition": (
            "at least one explicit multi-ask, multi-step, enumeration, comparison, or aggregation"
        ),
    }

    canonical.to_csv(OUTPUT_DIR / "classifications_by_class.csv", index=False)
    row_labels.to_parquet(OUTPUT_DIR / "classifications_by_query.parquet", index=False)
    class_category.to_csv(OUTPUT_DIR / "category_summary.csv", index=False)
    signal_summary.to_csv(OUTPUT_DIR / "signal_summary.csv", index=False)
    (OUTPUT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    print(json.dumps(summary, indent=2))
    print("\nExclusive category summary")
    print(class_category.to_string(index=False))
    print("\nOverlapping signal summary")
    print(signal_summary.to_string(index=False))


if __name__ == "__main__":
    main()
