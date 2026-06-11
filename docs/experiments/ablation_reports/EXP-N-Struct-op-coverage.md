# EXP-N-Struct — StructuralSubGoal Op 检测覆盖率

**实验日期：** 2026-06-11  
**数据集：** CRAG balanced（warmup=200 + test: para=362 / hn=119 / novel=200 / hchn=273）  
**评估方式：** 自动分类（无人工标注；分析 `detect_query_op()` 输出分布）  
**脚本：** `experiments/exp_struct_coverage.py`

---

## 目标

量化 `detect_query_op()` 在 CRAG balanced 数据集上的输出分布（LOOKUP / RANKING / COMPARISON / AGGREGATION），评估 C1.6 gate 能影响的查询比例。

---

## 结果

### 各 stratum 分布

| Stratum | n | LOOKUP | RANKING | COMPARISON | AGGREGATION |
|---------|---|--------|---------|------------|-------------|
| paraphrase | 362 | 192 (53.0%) | **112 (30.9%)** | 1 (0.3%) | 57 (15.7%) |
| hard_neg | 119 | 77 (64.7%) | 25 (21.0%) | 1 (0.8%) | 16 (13.4%) |
| novel | 200 | **192 (96.0%)** | 7 (3.5%) | 0 (0.0%) | 1 (0.5%) |
| high_cos_hn | 273 | 131 (48.0%) | **118 (43.2%)** | 1 (0.4%) | 23 (8.4%) |
| warmup | 200 | 110 (55.0%) | 69 (34.5%) | 0 (0.0%) | 21 (10.5%) |

### 测试集汇总（n=954，不含 warmup）

| Op 类型 | 数量 | 占比 |
|---------|------|------|
| LOOKUP | 592 | 62.1% |
| RANKING | 262 | 27.5% |
| COMPARISON | 3 | 0.3% |
| AGGREGATION | 97 | 10.2% |
| **Non-LOOKUP (total)** | **362** | **37.9%** |

---

## 分析

### RANKING 在 hchn 中占比高达 43.2%

高余弦硬负例中 RANKING 类查询占 43.2%（118/273），远高于其他 stratum：
- 这符合 v7 test 的构建方式：financial/time-sensitive 查询中"highest"/"latest"/"first"等词频率高
- CRAG hchn FP 的主要来源（financial entries）本身多是 RANKING 类查询

### warmup 和 test 分布基本一致

warmup RANKING=34.5% ≈ paraphrase RANKING=30.9% ≈ hchn RANKING=43.2%（hchn 略高是因为 v7 candidates 筛选过程）

### C1.6 gate 的覆盖范围

- 37.9% 的测试查询是 non-LOOKUP 类
- C1.6 gate 只在**两个条件都满足**时才触发：(1) entry 有 query_op 且非 LOOKUP，(2) test query 也是 non-LOOKUP 且与 entry op 不同
- 在实际的 A14 实验中，γ=0.06 对 4 个 hchn FP 产生效果（而非 118 个 RANKING FP），说明 C1.6 覆盖率远低于简单的"non-LOOKUP 占比 37.9%"

### 为何 COMPARISON 类极少（0.3%）

CRAG balanced 数据集主要是事实查询（"who", "when", "what"类），结构性比较查询（"A vs B", "which is better"类）本身在 CRAG 数据中就很少。

---

## 关键结论

1. **RANKING 是最大的非 LOOKUP 类**（27.5%），主要由 CRAG finance/sports 中的"highest/latest/first"类 query 构成。
2. **hchn 中 RANKING 占比最高**（43.2%）：high-cos FP 主要是时效性 RANKING 查询，但这类 FP 应由 β（volatility）而非 C1.6（structural）处理。
3. **COMPARISON 极少**（0.3%）：CRAG 数据集本身缺少结构性比较查询，C1.6 比较类 gate 在此数据集无实质作用。
4. **`detect_query_op()` 的 RANKING 过度激活**：CRAG 查询中大量 "first/last/latest" 出现在 paraphrase 中（30.9%），这些实际上是 LOOKUP 查询（"who was the first..."），但被 detect_query_op 分类为 RANKING。这是 A14 中 full (γ=0.06) 损失 10 个 paraphrase 的根本原因。

---

## 实现状态

- `detect_query_op()` 已在 `attrhc/decompose/rule_based.py` 实现
- 4 类：LOOKUP / RANKING / COMPARISON / AGGREGATION
- 正则表达式，约 1μs per call
- 分布统计脚本：`experiments/exp_struct_coverage.py`

---

## 数据来源

- `cache/crag_balanced_v2/test/` + `cache/crag_balanced/v7_test.jsonl` + `cache/crag_balanced/warmup.jsonl`
- 全部 954 test + 200 warmup 查询
