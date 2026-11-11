"""Create bounded chart/source payloads from the recorded similarity statistics."""
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
s = json.loads((OUT / "statistics.json").read_text())
rows = []
distributions = [("Combo 全部跨集合配对", s["combo_pairwise"]["all"]),
                 ("最近邻 · Combo 3,500 条", s["combo_classification_nearest"]["all"])]
if "full_lmarena_classification_nearest" in s:
    distributions.append(("最近邻 · 完整 LM Arena", s["full_lmarena_classification_nearest"]["all"]))
for label, d in distributions:
    for bin in d["histogram"]:
        # Omit only the known empty tails, preserving all observations.
        if bin["left"] < -.001 or bin["left"] >= .901:
            assert bin["count"] == 0
            continue
        rows.append({"cosine_bin_center": round((bin["left"] + bin["right"]) / 2, 4),
                     "distribution": label, "占比 (%)": 100 * bin["fraction"],
                     "count": bin["count"], "denominator": d["count"],
                     "bin_left": round(bin["left"], 4), "bin_right": round(bin["right"], 4)})
for label in set(r["distribution"] for r in rows):
    selected = [r for r in rows if r["distribution"] == label]
    assert abs(sum(r["占比 (%)"] for r in selected) - 100) < 1e-8
    assert sum(r["count"] for r in selected) == selected[0]["denominator"]

source = {
    "label": "本地 SemBenchmarkCombo 快照",
    "files": [{"label": "vCache_SemBenchmarkCombo/train.parquet"},
              {"label": "analyze.py"}, {"label": "outputs/statistics.json"}],
    "metricDefinitions": [
        {"label": "跨集合相似度", "definition": "Classification 与 LM Arena query 的自带 1024 维 emb_gte 向量经 L2 归一化后的余弦相似度。"},
        {"label": "全部跨集合 query 对", "definition": "穷举 Combo 内 24,000 条 Classification 与 3,500 条 LM Arena queries，得到 84,000,000 个余弦值。"},
        {"label": "最近邻相似度", "definition": "每条 Classification query 对 Combo 内 3,500 条 LM Arena queries 的余弦最大值，共 24,000 个。"}],
    "filters": ["参照集合为 Combo 内的 3,500 条 LM Arena queries。", "按数据行统计，保留重复 prompt。",
                "Classification 包含 19,173 条 Amazon 评论与 4,827 条 CommonsenseQA，没有电商分类样本。"],
    "caveats": ["两条分布分别归一化，分母分别是 84,000,000 和 24,000。",
                "余弦相似度不直接判断两条 query 是否可共用答案。"],
    "executedAt": s["executed_at_utc"],
    "evidenceFlow": [{"kind": "calculation", "title": "计算", "description": "矩阵乘法穷举全部跨集合余弦值；每条 Classification query 取最大值。统计为全量计算，并非抽样估计。"},
                     {"kind": "validation", "title": "核对", "description": f"全部 24,000 条 Classification 与 3,500 条 LM Arena queries 已在各自源数据中找到。64 对独立 float64 点积核对的最大绝对误差为 {s['audit']['sample64_float64_max_abs_error']:.3g}。"}],
}
chart_source = deepcopy(source)
if "full_lmarena_classification_nearest" in s:
    chart_source["files"].append({"label": "vCache_SemBenchmarkLmArena/train.parquet"})
    chart_source["metricDefinitions"].append({"label": "完整源集合最近邻", "definition": "每条 Combo Classification query 对完整 63,796 条 LM Arena queries 的最大余弦相似度。"})
    chart_source["filters"][0] = "全部配对仅限 Combo；最近邻分别以 Combo 内 3,500 条和完整 63,796 条 LM Arena 为参照。"
    chart_source["caveats"][0] = "全部配对的分母为 84,000,000；两种最近邻分布的分母各为 24,000。各分布分别归一化。"
chart = {"schemaVersion": 1, "id": "combo-cross-source-distributions",
         "title": "Classification 与 LM Arena 的 GTE 相似度分布",
         "description": "全部配对仅限 Combo；最近邻分别以 Combo 内 3,500 条或完整 63,796 条 LM Arena 为参照。各分布分别归一化。",
         "chart": {"type": "line", "x": "cosine_bin_center", "y": "占比 (%)", "series": "distribution",
                   "xLabel": "余弦相似度（组距 0.025）", "yLabel": "各分布内占比", "valueDecimals": 2,
                   "showLegend": True, "showValues": False, "startAtZero": True,
                   "sortOrder": "original"},
         "rows": rows, "columns": ["cosine_bin_center", "distribution", "占比 (%)", "count", "denominator", "bin_left", "bin_right"],
         "source": chart_source, "height": 290, "theme": "codex-classic",
         "generatedAt": datetime.now(timezone.utc).isoformat()}
(OUT / "chart.json").write_text(json.dumps(chart, ensure_ascii=False, indent=2) + "\n")

summary_rows = []
for family, group in [("全部跨集合 query 对", "combo_pairwise"), ("Classification 最近邻", "combo_classification_nearest")]:
    for name, d in s[group].items():
        summary_rows.append({"metric": family, "group": name, "count": d["count"], "mean": d["mean"],
                             "std": d["std_population"], **d["quantiles"]})
receipt = {"schemaVersion": 1, "items": [{"id": "combo-cross-source-similarity",
    "title": "Combo 内的跨集合余弦分布与最近邻分布",
    "queries": [{"id": "combo-statistics", "source": source,
                 "rows": summary_rows, "columns": list(summary_rows[0]),
                 "preview": {"kind": "aggregate", "note": "全量相似度的统计摘要，包含整体与各 Classification 来源。"}}]}]}
receipt["items"][0]["queries"].append({"id": "combo-threshold-counts", "source": source,
    "rows": [{"threshold_ge": float(t), "cross_source_pairs": values["count"],
              "classification_queries": s["combo_classification_nearest"]["all"]["thresholds_ge"][t]["count"]}
             for t, values in s["combo_pairwise"]["all"]["thresholds_ge"].items()],
    "columns": ["threshold_ge", "cross_source_pairs", "classification_queries"],
    "preview": {"kind": "aggregate", "note": "达到各余弦阈值的跨集合 query 对数及 Classification query 数。"}})
if "full_lmarena_classification_nearest" in s:
    full = s["full_lmarena_classification_nearest"]["all"]
    receipt["items"].append({"id": "full-source-nearest", "title": "以完整 63,796 条 LM Arena queries 为参照",
        "queries": [{"id": "full-source-statistics", "source": {
            "label": "完整 SemBenchmarkLmArena 与 Combo Classification",
            "files": [{"label": "vCache_SemBenchmarkLmArena/train.parquet"},
                      {"label": "vCache_SemBenchmarkCombo/train.parquet"}, {"label": "outputs/statistics.json"}],
            "metricDefinitions": [{"label": "完整源集合最近邻", "definition": "每条 Combo Classification query 与完整 63,796 条 LM Arena queries 的最大 GTE 余弦相似度。"}],
            "caveats": ["完整源集合包含未选入 Combo 的 LM Arena queries，不能替代 Combo 内的比较。"],
            "executedAt": s["executed_at_utc"]},
            "rows": [{"count": full["count"], "mean": full["mean"], **full["quantiles"],
                      "nearest_ge_0_8": full["thresholds_ge"]["0.8"]["count"]}],
            "columns": ["count", "mean", "p5", "p50", "p95", "p99", "p100", "nearest_ge_0_8"],
            "preview": {"kind": "aggregate", "note": "24,000 条 Classification queries 的最近邻分布摘要。"}}]})
(OUT / "sources.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
print("Recorded chart and Sources payloads.")
