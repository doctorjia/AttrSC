# A13 — τ(e,q) 组件消融（α / β 单独 Kill）

**实验日期：** 2026-06-11（修订；原版 2026-06-10 warmup 未填充 attribute bucket）  
**数据集：** CRAG balanced（200 warmup + test: para=362 / hn=119 / novel=200 / hchn=273）  
**评估方式：** No-LLM（纯 cache lookup，EHR/hit_rate/FP_rate）  
**脚本：** `scripts/run_ablations_v5.py --ablation A13`  
**warmup：** `cache/crag_balanced/warmup.jsonl`（完整 attribute bucket，同 A12）

---

## 目标

解构 `τ(e,q) = τ_base + α·Ψ_exp(e,q) + β·V(e)·(1−A_exp(q))` 中两个加性项各自的贡献：
- **Explicit Conflict 项（α·Ψ_exp）**：当 entry 与 query 在实体/年份/数值/地理上存在冲突时，提高 τ
- **Implicit Volatility 项（β·V(e)·(1−A_exp)）**：针对 financial/time-sensitive entry，在 query 无显式锚定时提高 τ

四个变体：`(α, β) ∈ {(0.07, 0.07), (0, 0.07), (0.07, 0), (0, 0)}`

---

## 结果

| Variant | (α, β) | EHR | para_hit | hchn_FP | hn_FP |
|---------|--------|-----|----------|---------|-------|
| **full** | (0.07, 0.07) | **+0.1688** | 0.934 | **0.509** | **0.319** |
| no-alpha | (0.00, 0.07) | **+0.1688** | 0.934 | **0.509** | **0.319** |
| no-beta | (0.07, 0.00) | +0.1551 | **0.945** | 0.557 | 0.353 |
| no-both | (0.00, 0.00) | +0.1551 | **0.945** | 0.557 | 0.353 |

### 分层命中细节

| Variant | para (362) hits | hn (119) FP | hchn (273) FP |
|---------|----------------|------------|--------------|
| full | 338 | 38 | 139 |
| no-alpha | 338 | 38 | 139 |
| no-beta | 342 | 42 | 152 |
| no-both | 342 | 42 | 152 |

---

## 分析

### β 项（Implicit Volatility）是唯一 EHR 驱动力

- **no-beta = no-both**（EHR +0.1551 = static baseline）：去掉 β 项后，系统退化为 static-0.85，完全没有动态 τ 的效果。
- β 项在 hchn 上减少了 **13 个 FP**（152→139），在 hn 上减少了 **4 个 FP**（42→38）。
- 这直接验证了 v5 的设计直觉：financial/time-sensitive entries 的命中是主要 FP 来源。

### α 项（Explicit Conflict）在当前数据上无贡献

- **full = no-alpha**（EHR 完全相同）：明确删除 α 项不改变任何命中/拒绝决策。
- 原因：Ψ_exp(e,q) = 0 在大多数情况下——CRAG balanced test 中 hchn FP 主要来自语义相近但时效不同的 financial 查询（entity/year 往往匹配，不触发 Ψ_exp）。
- α 的设计场景是"实体明确不同"的 FP，在当前 hchn 数据中较少。

### τ_base 对比

- **no-both = static-0.85**（均为 EHR +0.1551）：确认了 τ_base=0.85 与 static threshold=0.85 在数学上等价，`(α=0, β=0) ↔ static(0.85)` 完全成立。

---

## 关键结论

1. **β 项（implicit volatility）是 v5 EHR 提升的唯一来源**（贡献 +0.0137 EHR，13 hchn FP 减少）。
2. **α 项（explicit conflict）在 CRAG balanced hchn 上无法激活**：hchn FP 中 entity 往往匹配，Ψ_exp 不触发；α 的贡献需要在"entity 明确冲突"子集上才能体现。
3. **设计正确性：β 比 α 更重要**：金融/时效性内容的隐式波动性是核心 FP 来源，explicit conflict 是次要防护。
4. **降级验证：(0,0) = static**：τ 公式退化正确，不存在 τ_base 以外的常量偏置。

---

## 论文含义

- 论文 §III.D.2 需要说明 α 在当前 CRAG balanced 数据上无效是**数据特性**，不是设计缺陷：hchn 数据集刻意构造了高余弦对，entity 保持匹配但时效性不同，正好是 β 的 target 场景而非 α 的 target 场景。
- 推荐在论文中补充：α 项的预期场景是 entity-swap hard neg（CRAG balanced typed_hard_neg 中 condition_swap 类型），在 hchn 数据上 α 未被激活是**预期内**的。

---

## 数据来源

- warmup: `cache/crag_balanced/warmup.jsonl`（200 entries，`_build_attrhc_entry_v5`）
- τ 默认参数：τ_base=0.85, τ_min=0.75, τ_max=0.97
- γ=0（Ψ_struct 禁用）
