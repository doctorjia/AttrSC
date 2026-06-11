# A14 — StructuralSubGoal (v5.1) 消融

**实验日期：** 2026-06-11（修订；原版 2026-06-10 warmup 未填充 attribute bucket）  
**数据集：** CRAG balanced（200 warmup + test: para=362 / hn=119 / novel=200 / hchn=273）  
**评估方式：** No-LLM（纯 cache lookup，EHR/hit_rate/FP_rate）  
**脚本：** `scripts/run_ablations_v5.py --ablation A14`  
**warmup：** `cache/crag_balanced/warmup.jsonl`（完整 attribute bucket，同 A12）

---

## 目标

验证 v5.1 新增的 `detect_query_op()` + γ·Ψ_struct 的贡献：
- 在 warmup 时注入 entry.query_op（LOOKUP/RANKING/COMPARISON/AGGREGATION）
- 在 Tier-2 中通过 γ·Ψ_struct 将结构不兼容的 entry 阈值提高

三个变体：
- **no-struct**：不注入 query_op，γ=0（当前默认，无结构 subgoal）
- **no-incompat**：注入 query_op 但 γ=0（detect 但不使用）
- **full**：注入 query_op 且 γ=0.06（Ψ_struct 激活）

---

## 结果

| Variant | EHR | para_hit | hchn_FP | hn_FP |
|---------|-----|----------|---------|-------|
| no-struct (baseline, γ=0) | **+0.1688** | **0.934** | 0.509 | 0.319 |
| no-incompat (query_op set, γ=0) | **+0.1688** | **0.934** | 0.509 | 0.319 |
| full (query_op set, γ=0.06) | +0.1635 | 0.906 | **0.495** | **0.311** |

### 分层命中细节

| Variant | para (362) hits | hn (119) FP | hchn (273) FP |
|---------|----------------|------------|--------------|
| no-struct | 338 | 38 | 139 |
| no-incompat | 338 | 38 | 139 |
| full (γ=0.06) | **328** | **37** | **135** |

---

## 分析

### Ψ_struct 项的贡献（修订后）

**full (γ=0.06) vs no-struct/no-incompat：**
- EHR 下降 −0.0053（+0.1688 → +0.1635）：γ=0.06 带来净负收益
- 原因：hchn FP 减少 4 个（139→135），但 para 损失 10 个（338→328）
- para 损失 > hchn FP 收益，导致 EHR 下降

与原版报告（无 Tier-1）相比：原版 full 有小幅 EHR 提升（+0.0021），是因为 Tier-1 被绕过时 para 损失仅 2 个。修正后 Tier-1 正常工作，γ=0.06 过度收紧导致 10 个本应命中的 paraphrase 被拒绝。

**no-struct = no-incompat（γ=0 时，inject query_op 无效）：**
- 完全相同结果，确认了 γ=0 时 detect_query_op 的结果不参与任何判断

### γ 值敏感性

修正后的实验揭示 γ=0.06 是过激的：
- Ψ_struct=1（完全结构不兼容）时 τ 从 0.906（β 贡献后）再增 0.06 = 0.966，接近 τ_max
- 但不少 paraphrase 本身存在轻微 query_op 差异（e.g., warmup=LOOKUP，para 表达为"how many..."=AGGREGATION），被误判为结构不兼容
- 建议 γ 取更小值（0.02–0.03）或当前保持 γ=0（默认）

---

## 关键结论

1. **γ=0.06 在修正后为净负收益**（EHR −0.0053）：para 损失（−10）大于 hchn FP 减少（−4）。
2. **当前默认 γ=0 是正确选择**：Ψ_struct 在 CRAG balanced 数据上收益边际，不应开启。
3. **detect_query_op 实现正确**：no-incompat = no-struct 完全等价，确认了 detect 和 τ 是解耦的。
4. **StructuralSubGoal 的价值局限**：hchn FP 中真正被结构不兼容拦截的只有 4 个（1.5%），大多数 hchn FP 是同类型（LOOKUP↔LOOKUP）的时效性问题，应由 β 项处理。

---

## 实现状态

`detect_query_op()` 已添加到 `attrhc/decompose/rule_based.py`：
- 4 类：LOOKUP / RANKING / COMPARISON / AGGREGATION
- 基于正则表达式，~1μs per call
- 向后兼容（γ=0 默认值，不影响现有行为）

---

## 数据来源

- warmup: `cache/crag_balanced/warmup.jsonl`（200 entries，`_build_attrhc_entry_v5`，inject_query_op=True 时动态添加 query_op 属性）
- 全默认参数：α=0.07, β=0.07, τ_base=0.85, τ_min=0.75, τ_max=0.97
- full 变体额外：γ=0.06（实验性）
