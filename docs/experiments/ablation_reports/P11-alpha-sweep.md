# P11 — τ(e,q) α 权重扫描（Explicit Conflict Term Sensitivity）

**实验日期：** 2026-06-11（修订；原版 2026-06-10 warmup 未填充 attribute bucket）  
**数据集：** CRAG balanced（200 warmup + test: para=362 / hn=119 / novel=200 / hchn=273）  
**评估方式：** No-LLM（纯 cache lookup，EHR/hit_rate/FP_rate）  
**脚本：** `scripts/run_ablations_v5.py --ablation P11`  
**固定参数：** β=0.07, τ_base=0.85, τ_min=0.75, τ_max=0.97

---

## 目标

验证 v5 默认 α=0.07 是否最优；测试 Explicit Conflict 项（α·Ψ_exp）的灵敏度曲线。

α 范围：{0, 0.03, 0.05, 0.07, 0.10, 0.15}，固定 β=0.07。

---

## 结果

| α | EHR | para_hit | hchn_FP | hn_FP |
|---|-----|----------|---------|-------|
| 0.00 | +0.1688 | 0.934 | 0.509 | 0.319 |
| 0.03 | +0.1688 | 0.934 | 0.509 | 0.319 |
| 0.05 | +0.1688 | 0.934 | 0.509 | 0.319 |
| **0.07** | **+0.1688** | 0.934 | 0.509 | 0.319 |
| 0.10 | +0.1688 | 0.934 | 0.509 | 0.319 |
| 0.15 | +0.1688 | 0.934 | 0.509 | 0.319 |

---

## 分析

**完全平坦（α 在 0–0.15 范围内无差异）**

所有 α 值产生完全相同的 EHR=+0.1688、para=0.934、hchn_FP=0.509、hn_FP=0.319。

与原版报告（EHR=0.0671）相比，修正后 EHR 数值变化，但 α 的平坦性结论不变。

**原因（来自 A13 消融）：**

在 CRAG balanced hchn 数据上，`Ψ_exp(e,q) ≈ 0`，explicit conflict score 基本不激活：
- hchn FP 主要是 financial/time-sensitive entries（e.g., stock price queries），它们的 entity 往往与测试查询**相同**（只是 content/时效性不同）
- entity/year 匹配 → entity conflict = 0，numeric conflict = 0，geo conflict = 0 → Ψ_exp ≈ 0
- 因此 α·Ψ_exp ≈ 0，α 的绝对值无论取多少都不影响 τ 计算

**何时 α 会有效？**
- Entity-swap hard negatives（CRAG typed_hard_neg 的 condition_swap 类型）：entity 明确不同时 Ψ_exp 会激活
- 跨实体查询（"Apple股价" vs "Google股价"）：entity bucket 不匹配，Ψ_exp=1/4，α·Ψ_exp=0.07×0.25=0.0175，使 τ 从 0.85→0.868

---

## 关键结论

1. **α 在 CRAG balanced hchn 上完全不敏感**（0–0.15 范围内 EHR/FP 无变化）。
2. **原因是 Ψ_exp ≈ 0**：hchn FP 主要由 β 项（implicit volatility）控制，而非 explicit conflict。
3. **α=0.07 默认值合理但在此数据集无效**：在 entity-swap 场景下会提供防护（不会引入误报），当前数据不激活。
4. **论文应明确说明 α 的激活条件**：需要 entity 不匹配的 hard negative 才能体现，建议在 §III.D.2 补充说明。

---

## 数据来源

- warmup: `cache/crag_balanced/warmup.jsonl`（200 entries，`_build_attrhc_entry_v5`）
- 测试集: v7_test.jsonl（hchn, n=273）+ test_{paraphrase,hn,novel}.jsonl
