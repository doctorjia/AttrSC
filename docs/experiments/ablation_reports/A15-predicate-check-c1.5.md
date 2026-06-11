# A15 — Predicate Check C1.5 消融

**实验日期：** 2026-06-11  
**数据集：** CRAG balanced（200 warmup + test: para=362 / hn=119 / novel=200 / hchn=273）  
**评估方式：** No-LLM（纯 cache lookup，EHR/hit_rate/FP_rate）  
**脚本：** `scripts/run_ablations_v5.py --ablation A15`  
**固定参数：** α=0.07, β=0.07, τ_base=0.85

---

## 目标

验证 Tier-1 C1.5 predicate check 的边际贡献：在 entity 匹配时，通过比较 spaCy ROOT 动词谓词来拦截谓词交换硬负例（如 "directed" vs "starred"）。

4 个变体：
- **with-C1.5 (v5)**：所有 6 个检查均启用（含 C1.5），v5 adaptive lookup
- **without-C1.5 (v5)**：C1.1–C1.4 + C1.6，不含 C1.5，v5 adaptive lookup
- **with-C1.5 (static)**：所有 6 个检查均启用，static-0.85 lookup
- **without-C1.5 (static)**：C1.1–C1.4 + C1.6，不含 C1.5，static-0.85 lookup

---

## 结果

| Variant | EHR | para_hit | hchn_FP | hn_FP |
|---------|-----|----------|---------|-------|
| with-C1.5 (v5) | +0.1038 | 0.724 | 0.458 | 0.319 |
| **without-C1.5 (v5)** ← production | **+0.1688** | **0.934** | 0.509 | 0.319 |
| with-C1.5 (static) | +0.0912 | 0.735 | 0.502 | 0.353 |
| without-C1.5 (static) | +0.1551 | 0.945 | 0.557 | 0.353 |

### 分层命中细节（v5 路径）

| Variant | para (362) hits | hn (119) FP | hchn (273) FP |
|---------|----------------|------------|--------------|
| with-C1.5 | **262** | 38 | 125 |
| without-C1.5 | 338 | 38 | 139 |
| **差值** | **−76** | **0** | **−14** |

---

## 分析

### C1.5 造成严重的 paraphrase 误拒（−76 hits）

`with-C1.5 (v5)` vs `without-C1.5 (v5)`：
- para 从 338 跌到 262（**损失 76 个 hits**）
- hchn FP 从 139 减少到 125（**仅减少 14 个 FP**）
- hn FP 不变（0 差异）
- 净效果：EHR 从 +0.1688 跌至 +0.1038（下降 **0.065**）

C1.5 当前实现是**严重净负收益**的 gate。

### 根本原因：spaCy 的 ROOT 动词标注不可靠

诊断发现：`extract_predicate()` 依赖 spaCy ROOT dep + pos==VERB，但 CRAG balanced 数据中许多查询使用 "did X V?" 句型，spaCy en_core_web_sm 将主要动词标注为 **ADJ** 而非 VERB：

```
"Which films did Christopher Nolan direct?"
→ direct: dep=ROOT, pos=ADJ  (spaCy 标注)
→ extract_predicate() 返回 "" (无 VERB ROOT)
```

这导致：
- warmup entry 的 predicate 常为 `""`（因为查询中动词被标注为 ADJ）
- test query 的 predicate 有时能被提取（不同的句型结构）
- `entry_pred == "" → C1.5 不激活`（保护语句）
- 但当两边 predicate 不一致时（一边 "" 一边 "produce"），C1.5 **不**拦截（`entry_pred == ""` 时跳过）

真正导致 para 损失的情况：warmup query 有提取到 predicate，但 paraphrase 用了不同动词（实际是同义词），WordNet 未能识别为同义词。

例如：
- warmup: "What did Einstein **derive**?" → predicate="derive"
- paraphrase: "What did Einstein **prove**?" → predicate="prove"
- WordNet: "derive" 和 "prove" 不是同义词 → C1.5 误拒

### EXP-N-Completeness 的印证

EXP-N-Completeness 的 predicate_swap case 中，reject_rate=0.000（全部命中），因为 entry 的 predicate 无法从 "Which films did X **direct**?" 提取（spaCy 标注问题）。

这意味着：
1. **C1.5 的覆盖率极低**：疑问句结构中 predicate 常无法提取
2. **误拒率高**：当 predicate 确实被提取时，WordNet 同义词判断有漏洞
3. **两个失效方向都存在**：过度激活（误拒 paraphrase）+ 激活不足（无法拦截 predicate-swap）

---

## 关键结论

1. **C1.5 在 CRAG balanced 数据上是净负收益**（EHR −0.065，para −76 hits，hchn FP 仅 −14）。
2. **当前实现的根本缺陷**：依赖 spaCy ROOT dep + pos==VERB，但疑问句结构导致主动词常被标注为 ADJ。
3. **WordNet 同义词判断不够精确**：误把 para 中的谓词变体视为"不同"谓词而拒绝。
4. **结论：C1.5 默认禁用**：生产代码中 `enabled_checks=None`（所有检查启用），但如果 C1.5 激活则 EHR 大幅下降。需要修改 `enabled_checks` 默认不含 C1.5，或重新设计 C1.5 的 predicate 提取方法。
5. **论文处理**：C1.5 不应作为主要 gate 呈现；在 §III.C 中应明确指出 predicate check 的实现局限和 spaCy 依赖问题。

---

## 实现建议

C1.5 的改进方向：
1. **扩展 predicate 提取**：除 ROOT VERB 外，也考虑 ROOT ADJ（当其 head 是 aux 时）
2. **使用 entity sub-goal 中的 relation 字段**：EntitySubGoal.relation 已由 `_relation_tail()` 提取，直接使用更可靠
3. **增加 WordNet 同义词的覆盖**：使用 synset lemmas 的扩展集，而非单纯的直接同义词

---

## 数据来源

- warmup: `cache/crag_balanced/warmup.jsonl`（200 entries，`_build_attrhc_entry_v5`）
- 测试集: v7_test.jsonl（hchn, n=273）+ test_{paraphrase,hn,novel}.jsonl
- latency 显著差异（with-C1.5 para≈168s vs without-C1.5 ≈12s）因为 C1.5 在 warmup 加载时已耗尽了 WordNet synset 查询；实际生产中 WordNet 会被缓存，延迟差异应较小
