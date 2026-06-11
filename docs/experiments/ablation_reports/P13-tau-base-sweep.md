# P13 — τ_base 扫描（v5 Prior Threshold Sensitivity）

**实验日期：** 2026-06-11  
**数据集：** CRAG balanced（200 warmup + test: para=362 / hn=119 / novel=200 / hchn=273）  
**评估方式：** No-LLM（纯 cache lookup，EHR/hit_rate/FP_rate）  
**脚本：** `scripts/run_ablations_v5.py --ablation P13`  
**固定参数：** α=0.07, β=0.07, τ_min=0.75, τ_max=0.97

---

## 目标

验证 v5 默认 τ_base=0.85 是否最优；τ_base 对应 Strategy A 的静态阈值 τ_0，是 v5 闭式公式的 prior 基点。

τ_base 范围：{0.75, 0.80, 0.85, 0.90}，固定 (α, β)=(0.07, 0.07)。

---

## 结果

| τ_base | EHR | para_hit | hchn_FP | hn_FP |
|--------|-----|----------|---------|-------|
| 0.75 | +0.1195 | **0.950** | 0.590 | 0.563 |
| 0.80 | +0.1300 | **0.950** | 0.575 | 0.513 |
| **0.85** | **+0.1688** | 0.934 | **0.509** | **0.319** |
| 0.90 | **+0.2128** | 0.790 | 0.231 | 0.168 |

### 分层命中细节

| τ_base | para (362) hits | hn (119) FP | hchn (273) FP | novel (200) FP |
|--------|----------------|------------|--------------|---------------|
| 0.75 | 344 | 67 | 161 | 0 |
| 0.80 | 344 | 61 | 157 | 0 |
| 0.85 | 338 | 38 | 139 | 0 |
| 0.90 | 286 | 20 | 63 | 0 |

---

## 分析

### τ_base=0.85 是 EHR/recall 的最佳 tradeoff 点

**τ_base=0.75 和 0.80（低 prior）：**
- para hit 最高（344/362 = 0.950），但代价是大量 FP
- hchn_FP=0.590/0.575，hn_FP=0.563/0.513 — 接近随机命中
- EHR 仅 +0.1195 / +0.1300，因为 FP 数量大幅抵消 para 命中

**τ_base=0.85（默认）：**
- EHR=+0.1688，FP 大幅下降（hchn_FP 0.509，hn_FP 0.319）
- para hit 仍有 338/362=0.934，下降 6 个（0.950→0.934）
- β·V(e) 叠加在 τ_base=0.85 上有效范围：[0.85, 0.906]，financial entry τ 提升到 0.906

**τ_base=0.90（高 prior）：**
- EHR 峰值 +0.2128，但代价极大
- para hit 急跌到 286/362=0.790（−52 hits），这意味着 52 个本应命中的 paraphrase 被拒绝
- hchn_FP=0.231，hn_FP=0.168 — FP 接近极低水平
- τ_base=0.90 + β·0.8·1 = 0.956 ≈ τ_max，几乎所有 financial entry 都被推到 τ_max 附近
- 这导致大量非 financial 的 paraphrase（cos ∈ [0.85, 0.90)）也被拒绝

### τ_base=0.85 等价关系验证

τ_base=0.85 + α=0, β=0 = static-0.85（EHR=+0.1551）
τ_base=0.85 + α=0.07, β=0.07 = EHR=+0.1688 → v5 dynamic τ 在 prior 0.85 基础上净收益 +0.0137

这与 A13 的 no-both 对照 (+0.1551) 完全一致，确认了 τ_base=0.85 在 v5 闭式 τ 中的正确定位。

### τ_base=0.90 的论文含义

虽然 τ_base=0.90 的 EHR 更高（+0.2128），但：
1. para recall 从 0.934 跌至 0.790，意味着系统在"正确"查询上失败率上升 14.4pp
2. 实际场景中 para recall 代表合法缓存命中 — 用户会感知到显著的缓存失效
3. τ_base=0.85 是 EHR 和 recall 的 Pareto 优选点

---

## 关键结论

1. **τ_base=0.85 是默认值正确**：在 EHR/para_recall 的 tradeoff 曲线上是最优点（EHR=+0.1688，para=0.934）。
2. **τ_base=0.90 给出更高 EHR 但 para recall 跌 14.4pp**：论文在报告 EHR 时必须同时报告 para_hit，防止误导。
3. **低 τ_base (0.75/0.80) 显著劣化**：FP 远高于收益，EHR 仅 +0.12–0.13。
4. **与 P1 (Strategy A θ_ω 扫描) 的对照**：τ_base=0.85 等价于 P1 中的 θ_ω=0.85（当 α=β=0 时），两者 EHR 一致（+0.1551 vs +0.1551），验证了公式退化的正确性。

---

## 数据来源

- warmup: `cache/crag_balanced/warmup.jsonl`（200 entries，`_build_attrhc_entry_v5`）
- 测试集: v7_test.jsonl（hchn, n=273）+ test_{paraphrase,hn,novel}.jsonl
