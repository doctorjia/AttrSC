# A16 — Tier-1 六检查递增消融

**实验日期：** 2026-06-11  
**数据集：** CRAG balanced（200 warmup + test: para=362 / hn=119 / novel=200 / hchn=273）  
**评估方式：** No-LLM（纯 cache lookup，EHR/hit_rate/FP_rate）  
**脚本：** `scripts/run_ablations_v5.py --ablation A16`  
**固定参数：** α=0.07, β=0.07, τ_base=0.85

---

## 目标

量化 Tier-1 各检查对 EHR 的逐步边际贡献，明确每个 gate 的增量效果。

4 个累积变体（C1.5 由于 A15 证明净负收益，从递增路径中移除）：
- **C1.1+C1.2**：仅实体 + 地理 OR-check
- **C1.1-C1.3**：+ 时间/数值 AND-check + noun-overlap Jaccard gate
- **C1.1-C1.4**：+ warmup→test 类型覆盖检查
- **C1.1-C1.4+C1.6 (prod)**：+ struct_op 不兼容 gate（生产配置）

---

## 结果

| Variant | EHR | para (n=362) | hchn_FP (n=273) | hn_FP (n=119) | novel_FP (n=200) |
|---------|-----|-------------|----------------|--------------|-----------------|
| C1.1+C1.2 | +0.0440 | 0.983 | 0.861 | 0.647 | 0.010 |
| C1.1-C1.3 | +0.1572 | 0.945 | 0.564 | 0.319 | 0.000 |
| C1.1-C1.4 | +0.1688 | 0.934 | 0.509 | 0.319 | 0.000 |
| **C1.1-C1.4+C1.6 (prod)** | **+0.1688** | **0.934** | **0.509** | **0.319** | **0.000** |

---

## 分析

### C1.3（时间/数值 AND-check + noun-overlap）：最大贡献

C1.1+C1.2 → C1.1-C1.3：
- EHR: +0.0440 → **+0.1572**（+0.1132 提升）
- hchn FP 从 0.861 降至 0.564（−297 → −154 hits，减少 81 个 FP）
- hn FP 从 0.647 降至 0.319（−77 → −38 hits，减少 39 个 FP）
- para 从 0.983 降至 0.945（−356 → −342，损失 14 个 hits）

这说明 C1.3（时间/数值 strict AND + noun-overlap Jaccard）是整个 hard gate 最重要的检查，贡献了 EHR 提升的 **73%**。它能拦截大多数 hchn FP（financial/sports 中时间过期的条目）和 hn 硬负例。

### C1.4（warmup→test 类型覆盖）：温和额外贡献

C1.1-C1.3 → C1.1-C1.4：
- EHR: +0.1572 → **+0.1688**（+0.0116 提升）
- hchn FP: 0.564 → 0.509（154 → 139，−15 FP）
- para: 0.945 → 0.934（342 → 338，−4 hits）

C1.4 的逻辑：若 warmup entry 有 TIME/NUMERIC/GEO 类型桶，但 test query 没有对应类型的 sub-goal，则拒绝。这拦截了 15 个 hchn FP（主要是查询 test 中时间词被规范化为纯 "when" 的情况），代价是 4 个 para hits。

### C1.6（struct_op 不兼容）：零边际效果

C1.1-C1.4 → C1.1-C1.4+C1.6 (prod)：
- EHR: +0.1688 → **+0.1688**（无变化）
- 所有指标完全相同

两点原因：
1. C1.6 需要 warmup entry 显式注入 `query_op != "lookup"`，而当前 warmup 加载（`run_ablations_v5.py`）默认不注入 `query_op`（`inject_query_op=False`）
2. 即使注入，C1.6 只在 entry.query_op 非 LOOKUP 且 test query op 也非 LOOKUP 且 op 类型不同时才触发

**→ 在此 ablation 框架内，C1.6 等效于 no-op。** 其实际效果在 A14 中评估（inject_query_op=True + γ Ψ_struct 激活）。

### C1.1+C1.2 单独效果不足

仅实体 + 地理 OR-check（C1.1+C1.2）的 EHR 只有 +0.0440，远低于完整 gate。原因：
- novel 几乎全部命中（FP=0.010，2/200）——说明 entity OR-check 本身就能拦截大多数 novel
- 但 hn FP=0.647（77/119）和 hchn FP=0.861（235/273）极高
- entity 匹配无法区分"同一个人，不同事件"（predicate swap, comparison, date condition swap 类硬负例）

C1.3 才是区分 para 与 hchn 的关键。

---

## 关键结论

1. **C1.3 是 Tier-1 最关键的检查**，贡献 EHR 提升的 73%（+0.1132 out of +0.1248）。
2. **C1.4 有温和额外贡献**（+0.0116），代价是 4 个 para hit。
3. **C1.6 在无 query_op 注入时无边际效果**；其效果在 A14（full struct-op 路径）中体现。
4. **生产配置 C1.1-C1.4+C1.6 = EHR +0.1688**，与 C1.1-C1.4 等同，C1.6 是"免费"的结构一致性保护。
5. **C1.5 不在递增路径中**（A15 证明净负收益 −0.065 EHR，para −76 hits）；生产默认不启用。

---

## 与其他 ablation 的关系

| Ablation | 配置 | EHR |
|----------|------|-----|
| A16 C1.1+C1.2 | 仅 entity+geo | +0.0440 |
| A16 C1.1-C1.3 | + time/numeric + noun-overlap | +0.1572 |
| A16 C1.1-C1.4 (= 生产无 C1.6) | + type coverage | +0.1688 |
| **A16 C1.1-C1.4+C1.6 (prod)** | 完整生产配置 | **+0.1688** |
| A15 with-C1.5 | + predicate check | +0.1038 (**净负**) |
| A17 uniform-0.5 | v5 + V(e)=0.5 | +0.2002 |

---

## 实现说明

lru_cache 优化（2026-06-11）：`extract_answer_head`、`extract_competition_tokens`、`extract_predicate` 均加了 `@lru_cache(maxsize=4096)`，将单次 lookup 耗时从 3450ms 降至 130ms（26x 提速）。Category D/E/F 的 spaCy 调用现在每个 query 只发生一次，重复 lookup 直接返回缓存结果。

---

## 数据来源

- warmup: `cache/crag_balanced/warmup.jsonl`（200 entries，`_build_attrhc_entry_v5`）
- 测试集: v7_test.jsonl（hchn, n=273）+ test_{paraphrase,hn,novel}.jsonl
- 总运行时间: ~150s（4 变体 × ~37s/variant after warm-up）
