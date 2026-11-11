"""Audit neighbor counts and answer cosine >= 0.8 for the full AttrSC_LMArena.

Run with Python from any directory. Only aggregate data enter chart payloads.
Each undirected pair contributes one incidence to each endpoint's degree group.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
DATA = ROOT / "data/attrsc_LMArena"
ANSWER_THRESHOLD = 0.8


def dump(name, value):
    (OUT / name).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def records(frame):
    return json.loads(frame.to_json(orient="records"))


def aggregate(frame, group, all_groups):
    result = frame.groupby(group, observed=True).agg(
        query_count=("query_id", "size"),
        neighbor_incidences=("N", "sum"),
        answer_ge_08_count=("answer_ge_08_count", "sum"),
        answer_lt_08_count=("answer_lt_08_count", "sum"),
        query_mean_answer_ge_08_rate=("answer_ge_08_rate", "mean"),
    ).reindex(all_groups)
    count_cols = ["query_count", "neighbor_incidences", "answer_ge_08_count", "answer_lt_08_count"]
    result[count_cols] = result[count_cols].fillna(0).astype(np.int64)
    result["query_share"] = result.query_count / len(frame)
    denominator = result.neighbor_incidences.replace(0, np.nan)
    result["answer_ge_08_rate"] = result.answer_ge_08_count / denominator
    result["answer_lt_08_rate"] = result.answer_lt_08_count / denominator
    result.index.name = group
    return result.reset_index()


def main():
    started = datetime.now(timezone.utc).isoformat()
    manifest = json.loads((DATA / "dataset_manifest.json").read_text())
    paths = [DATA / "train.parquet", DATA / "semantic_pairs.parquet"]
    checksums = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    assert checksums["train.parquet"] == manifest["outputs"]["queries"]["sha256"]
    assert checksums["semantic_pairs.parquet"] == manifest["outputs"]["semantic_pairs"]["sha256"]
    q = pd.read_parquet(paths[0], columns=[
        "id", "semantic_neighbor_count", "equivalent_neighbor_count", "non_equivalent_neighbor_count"
    ])
    p = pd.read_parquet(paths[1])
    assert q.id.tolist() == list(range(len(q)))
    assert not q.isna().any().any() and not p.isna().any().any()
    assert p.pair_id.is_unique and not p.duplicated(["query_id_1", "query_id_2"]).any()
    left, right = p.query_id_1.to_numpy(), p.query_id_2.to_numpy()
    assert ((0 <= left) & (left < right) & (right < len(q))).all()
    assert (p.query_sim.to_numpy().astype(np.float64) > 0.8).all()
    answer = p.answer_sim.to_numpy().astype(np.float64)
    assert np.isfinite(answer).all()
    high = answer >= ANSWER_THRESHOLD
    low = answer < ANSWER_THRESHOLD
    assert np.array_equal(high, p.is_equivalent)
    degree = np.bincount(np.r_[left, right], minlength=len(q))
    high_count = np.bincount(np.r_[left[high], right[high]], minlength=len(q))
    low_count = np.bincount(np.r_[left[low], right[low]], minlength=len(q))
    assert np.array_equal(degree, q.semantic_neighbor_count)
    assert np.array_equal(high_count, q.equivalent_neighbor_count)
    assert np.array_equal(low_count, q.non_equivalent_neighbor_count)
    assert np.array_equal(high_count + low_count, degree)
    assert degree.sum() == 2 * len(p)
    per_query = pd.DataFrame({
        "query_id": q.id, "N": degree,
        "answer_ge_08_count": high_count, "answer_lt_08_count": low_count,
    })
    per_query["answer_ge_08_rate"] = per_query.answer_ge_08_count / per_query.N.replace(0, np.nan)
    per_query["answer_lt_08_rate"] = per_query.answer_lt_08_count / per_query.N.replace(0, np.nan)
    labels = ["0", "1", "2", "3", "4", "5", "6–10", "11–20", "21–50", "51–100", "101–200", f"201–{degree.max()}"]
    cuts = [-1, 0, 1, 2, 3, 4, 5, 10, 20, 50, 100, 200, int(degree.max())]
    per_query["N_group"] = pd.cut(per_query.N, bins=cuts, labels=labels)
    exact = aggregate(per_query, "N", range(int(degree.max()) + 1))
    grouped = aggregate(per_query, "N_group", labels)
    for frame in [exact, grouped]:
        assert frame.query_count.sum() == len(q)
        assert frame.neighbor_incidences.sum() == 2 * len(p)
        assert frame.answer_ge_08_count.sum() == 2 * high.sum()
        assert frame.answer_lt_08_count.sum() == 2 * low.sum()
        valid = frame.neighbor_incidences > 0
        assert np.allclose(frame.loc[valid, "answer_ge_08_rate"] + frame.loc[valid, "answer_lt_08_rate"], 1)
    # At an exact N, the pooled incidence ratio equals the mean query ratio.
    valid = exact.neighbor_incidences > 0
    assert np.allclose(exact.loc[valid, "answer_ge_08_rate"], exact.loc[valid, "query_mean_answer_ge_08_rate"])
    per_query.to_csv(OUT / "per_query.csv", index=False)
    exact.to_csv(OUT / "by_exact_N.csv", index=False)
    grouped.to_csv(OUT / "by_N_group.csv", index=False)
    summary = {
        "analysis_started_at": started,
        "dataset_created_at": manifest["created_at"],
        "source_sha256": checksums,
        "query_similarity_rule": "query_sim > 0.8",
        "answer_similarity_rule": "answer_sim >= 0.8 versus answer_sim < 0.8",
        "query_count": len(q), "unique_undirected_pairs": len(p),
        "zero_neighbor_queries": int((degree == 0).sum()),
        "zero_neighbor_share": float((degree == 0).mean()),
        "one_neighbor_queries": int((degree == 1).sum()),
        "one_neighbor_share": float((degree == 1).mean()),
        "N_le_5_share": float((degree <= 5).mean()),
        "N_mean": float(degree.mean()), "N_max": int(degree.max()),
        "N_quantiles": {str(k): float(np.quantile(degree, k)) for k in [0.25, 0.5, 0.75, 0.9, 0.95, 0.99]},
        "observed_N_categories": int(len(np.unique(degree))),
        "answer_ge_08_unique_pairs": int(high.sum()),
        "answer_lt_08_unique_pairs": int(low.sum()),
        "answer_eq_08_unique_pairs": int((answer == ANSWER_THRESHOLD).sum()),
        "answer_ge_08_pair_rate": float(high.mean()),
        "answer_lt_08_pair_rate": float(low.mean()),
        "query_mean_answer_ge_08_rate_active": float(per_query.answer_ge_08_rate.mean()),
        "validation": {
            "manifest_checksums_match": True, "unique_pairs_no_self_edges": True,
            "all_endpoints_in_query_table": True, "no_missing_scores": True,
            "recomputed_counts_match_all_three_stored_count_columns": True,
            "threshold_matches_stored_is_equivalent": True,
            "degree_sum_equals_twice_pairs": True,
            "group_totals_reconcile": True,
        },
        "denominator": "For a group G, sum_i_in_G N_i. Each undirected pair contributes once per endpoint; both endpoints can be in different groups. N=0 ratios are null.",
    }
    dump("summary.json", summary)
    source = {
        "label": "AttrSC_LMArena",
        "files": [{"label": x} for x in ["train.parquet", "semantic_pairs.parquet", "dataset_manifest.json", "README.md"]],
        "executedAt": started,
        "filters": ["完整数据集，42,580 条去重 query", "语义相似条件：query_sim > 0.8"],
        "caveats": [
            "N=0 的 query 仅曾与原始数据中的重复文本配对；去重后没有其他相似 query。",
            "未列入相似配对表的 query 对不作为低 answer similarity 样本。",
            "相似度来自 qwen3-embedding:8b 的余弦分数，不是人工判断的答案可复用率。",
        ],
        "evidenceFlow": [
            {"kind": "validation", "title": "一致性检查", "detail": "两份 Parquet 的 SHA-256 与 manifest 一致；配对无重复、自环或缺失分数；逐 query 重算的三个邻居计数均与 train.parquet 一致。"},
        ],
    }
    distribution_source = dict(source, metricDefinitions=[{
        "label": "相似邻居数 N", "definition": "N 是与当前 query 的 query_sim > 0.8 的其他去重 query 数量；自身不计入。分布以全部 42,580 条 query 为分母。"
    }])
    rate_source = dict(source, metricDefinitions=[{
        "label": "组内答案相似度比例", "definition": "每个 N 组内，满足 answer_sim ≥ 0.8 或 < 0.8 的 query—邻居关系数除以该组全部 query—邻居关系数。",
        "calculationSummary": "无向 pair 对两个端点各计一次；区间组内按邻居数加权。N=0 没有分母，比例不适用。"
    }], caveats=source["caveats"] + ["本数据没有 answer_sim 恰等于 0.8 的 pair；≥0.8 与 >0.8 的统计相同。"])
    common = {"schemaVersion": 1, "theme": "codex-classic", "generatedAt": datetime.now(timezone.utc).isoformat(), "height": 470}
    chart1 = dict(common, id="lmarena-neighbor-distribution", title="每条 query 有多少个相似邻居？", description="完整 42,580 条 query · N 较大的部分合并为区间", rows=records(grouped[["N_group", "query_count", "query_share"]]), source=distribution_source,
        chart={"type": "horizontalBar", "x": "N_group", "y": "query_count", "xLabel": "相似邻居数 N", "yLabel": "Query 数量（条）", "showValues": True, "showLegend": False, "sortOrder": "original", "categoryOrder": labels, "startAtZero": True, "valueDecimals": 0, "tooltipFields": [{"field": "query_share", "label": "占全部 query 比例"}]})
    rate_rows = []
    for row in records(grouped):
        if row["neighbor_incidences"] == 0:
            continue
        for name, field in [("answer_sim ≥ 0.8", "answer_ge_08_count"), ("answer_sim < 0.8", "answer_lt_08_count")]:
            rate_rows.append({"N_group": row["N_group"], "answer_class": name, "neighbor_count": row[field], "query_count": row["query_count"], "neighbor_total": row["neighbor_incidences"]})
    chart2 = dict(common, id="lmarena-answer-composition", title="各 N 组的 answer similarity 比例", description="每组按 query—邻居关系统计 · N=0 无相似邻居，比例不适用", rows=rate_rows, source=rate_source,
        chart={"type": "horizontalStackedBar100", "x": "N_group", "y": "neighbor_count", "series": "answer_class", "seriesOrder": ["answer_sim ≥ 0.8", "answer_sim < 0.8"], "xLabel": "相似邻居数 N", "yLabel": "组内 query—邻居关系占比", "showValues": True, "showLegend": True, "sortOrder": "original", "categoryOrder": labels[1:], "axisPercentDigits": 0, "valueDecimals": 1})
    for name, chart, evidence in [("distribution", chart1, distribution_source), ("answer-composition", chart2, rate_source)]:
        dump(name + ".json", chart)
        preview_cols = ["N_group", "query_count", "query_share"] if name == "distribution" else ["N_group", "query_count", "neighbor_incidences", "answer_ge_08_count", "answer_lt_08_count", "answer_ge_08_rate", "answer_lt_08_rate"]
        dump(name + "-sources.json", {"schemaVersion": 1, "items": [{
            "id": chart["id"], "title": chart["title"], "queries": [{
                "id": name, "source": evidence, "columns": preview_cols,
                "rows": records(grouped[preview_cols]),
                "preview": {"kind": "aggregate", "note": "完整数据按 N 分组后的汇总；逐个 N 的完整结果见 by_exact_N.csv。", "totalRows": len(grouped)},
            }]
        }]})
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(grouped.to_string(index=False, float_format=lambda x: f"{x:.6f}"))


if __name__ == "__main__":
    main()
