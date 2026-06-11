# A12 — Threshold 策略对比（adaptive_v5 / static / legacy）

**实验日期：** 2026-06-11（修订；原版 2026-06-10 使用了错误的 warmup 构建方式）  
**数据集：** CRAG balanced（200 warmup + test: para=362 / hn=119 / novel=200 / hchn=273）  
**评估方式：** No-LLM（纯 cache lookup，EHR/hit_rate/FP_rate）  
**脚本：** `scripts/run_ablations_v5.py --ablation A12`  
**warmup：** `cache/crag_balanced/warmup.jsonl`（200 entries，完整 attribute bucket 注入）

---

## 修订说明

原版报告（2026-06-10）使用了错误的 `build_entry`，该函数未填充 entity/time/numeric/geo attribute bucket，导致 Tier-1 hard gate 被绕过（所有 entry 都因"无 bucket → skip"而通过 Tier-1），实际测量的是一个无 Tier-1 的退化系统。

本版修正为使用 `_build_attrhc_entry_v5`，与生产代码 `_build_attrhc_entry` 一致（填充完整 attribute bucket），EHR 基线从 0.0671 → 0.1688，与 v7_main_v5 结果（EHR=0.1604）对齐。

---

## 目标

对比三种 τ 策略：
- **adaptive_v5**：闭合式 τ(e,q) = τ_base + α·Ψ_exp + β·V(e)·(1−A_exp)，α=0.07, β=0.07
- **static-0.85**：固定 cosine 阈值 0.85
- **adaptive-legacy**：PerEntryOnlineLearner（无 fit = 使用 pop-prior，等价于 static）

---

## 结果

| Variant | EHR | para_hit | hchn_FP | hn_FP |
|---------|-----|----------|---------|-------|
| **adaptive_v5** | **+0.1688** | 0.934 | **0.509** | **0.319** |
| static-0.85 | +0.1551 | **0.945** | 0.557 | 0.353 |
| adaptive-legacy | +0.1551 | **0.945** | 0.557 | 0.353 |

### 分层命中细节

| Variant | para (362) hits | hn (119) FP | hchn (273) FP |
|---------|----------------|------------|--------------|
| adaptive_v5 | 338 | 38 | 139 |
| static-0.85 | 342 | 42 | 152 |
| adaptive-legacy | 342 | 42 | 152 |

---

## 分析

### adaptive_v5 优于 static 的机制

- adaptive_v5 的 τ(e,q) 通过 β·V(e)·(1−A_exp) 项对 financial/time-sensitive entry 提升阈值，使 hchn FP 从 152 降至 139（减少 13 个）
- 代价是 para 从 342 降至 338（损失 4 个），净 EHR 从 +0.1551 → +0.1688（+0.0137）
- **adaptive_v5 是三者中唯一能提升 EHR 的策略**

### static = legacy（数学等价）

- `adaptive-legacy`（PerEntryOnlineLearner without fit）等价于 static-0.85：在没有 warmup calibration observations 的情况下，learner 退化为 population prior（τ≈0.85）
- 二者结果完全一致，验证了"无 calibration 的 online learner = static"的理论预测

### 与 v7_main_v5 对比

- 本 ablation（no-LLM）：adaptive_v5 EHR=+0.1688，para=0.934，hchn_FP=0.509
- v7_main_v5（含 LLM 验证）：EHR=0.1604，para=0.953，hchn_FP=0.8831（注：v7_main 的 FP_rate 定义含 LLM 拒绝后的结果）
- ablation no-LLM 模式下 para 略低（0.934 vs 0.953）因为 ablation warmup 不含 calibration_paras

---

## 关键结论

1. **adaptive_v5 > static = legacy**：闭合式 τ 在 EHR 上带来 +0.0137 的提升。
2. **β 项是 adaptive_v5 胜出的来源**：通过隐式波动性检测（financial entry 提高 τ）减少 13 个 hchn FP。
3. **α 项在当前数据上无效**：Ψ_exp ≈ 0（entity 往往与测试查询一致），P11 sweep 确认 α 在 0–0.15 范围完全平坦。
4. **Tier-1 hard gate 对 EHR 至关重要**：修正 warmup（填充 attribute bucket）后 EHR 从 0.0671 → 0.1688，证明 Tier-1 是系统性能的核心组件。

---

## 数据来源

- warmup: `cache/crag_balanced/warmup.jsonl`（200 entries，`_build_attrhc_entry_v5` 填充完整 attribute bucket）
- 测试集: `cache/crag_balanced/v7_test.jsonl`（hchn, n=273）+ `cache/crag_balanced_v2/test/test_{paraphrase,hn,novel}.jsonl`
- 默认参数：α=0.07, β=0.07, τ_base=0.85, τ_min=0.75, τ_max=0.97
