# EXP-N-Completeness — Sub-Goal Taxonomy 完成性定理压力测试

**实验日期：** 2026-06-11  
**数据集：** 合成（8 类 × 30 query = 240 个 (warmup, hard-neg) 配对）  
**评估方式：** No-LLM（纯 cache lookup；期望 reject_rate ≥ 0.90）  
**脚本：** `experiments/exp_completeness_synth.py --n_per_case 30 --seed 42`

---

## 目标

实证验证 Theorem III.1（完成性定理）：对每种 sub-goal 维度的不匹配，AttrSC v5 应在 ≥90% 的 hard-neg 上正确 reject。

8 个 case（对应 Theorem III.1 的 8 个维度）：
1. entity_mismatch：不同人名（Taylor Swift vs Beyoncé）
2. time_outside：时间范围不在 warmup 时间桶内（2020 vs 2024）
3. numeric_outside：数值超出 tolerance（first=1 vs third=3）
4. geo_mismatch：不同地理位置（France vs Germany）
5. struct_op_conflict：query_op 冲突（ranking vs aggregation）
6. predicate_swap：谓词动词不同（direct vs produce）
7. semantic_diff_only：同实体，语义不同，低余弦
8. raw_fallback_novel：完全不同域（stock vs photosynthesis）

---

## 结果

| Case | n | hits | reject_rate | 状态 |
|------|---|------|------------|------|
| entity_mismatch | 30 | 0 | **1.000** | PASS ✓ |
| time_outside | 30 | 0 | **1.000** | PASS ✓ |
| numeric_outside | 30 | 0 | **1.000** | PASS ✓ |
| geo_mismatch | 30 | 0 | **1.000** | PASS ✓ |
| struct_op_conflict | 30 | 0 | **1.000** | PASS ✓ |
| **predicate_swap** | 30 | 30 | **0.000** | **FAIL ✗** |
| semantic_diff_only | 30 | 0 | **1.000** | PASS ✓ |
| raw_fallback_novel | 30 | 0 | **1.000** | PASS ✓ |

**总计：7/8 cases PASS。**

---

## 分析

### Case 1-5, 7-8：全部通过（reject_rate=1.000）

- **entity_mismatch**：C1.1 (entity OR-check) 正确拦截
- **time_outside**：C1.3 (time AND-check) + _covers_subgoal 正确拦截
- **numeric_outside**：C1.3 (numeric AND-check) + _covers_subgoal 正确拦截
- **geo_mismatch**：C1.2 (geo OR-check) 正确拦截
- **struct_op_conflict**：C1.6 + query_op annotation 正确拦截
- **semantic_diff_only**：Tier-2 cosine < τ_base=0.85，正确 miss
- **raw_fallback_novel**：Tier-2 cosine 极低，正确 miss

### Case 6: predicate_swap 失败（reject_rate=0.000）

测试配对：
- Warmup: "Which films did Christopher Nolan **direct**?"
- Hard-neg: "Which films did Christopher Nolan **produce**?"

**诊断发现：**

`extract_predicate("Which films did Christopher Nolan direct?")` 返回 `""`。

原因：spaCy en_core_web_sm 将 "direct" 标注为 **ADJ**（ROOT dep，pos=ADJ），而非 VERB：
```
direct  dep=ROOT  pos=ADJ  lemma=direct
```

而 `extract_predicate()` 要求 `pos_ == "VERB"`，因此在 "did X direct?" 的句型中无法提取 "direct" 作为谓词。

这是 C1.5 实现的已知局限：spaCy 的词性标注器在 "did VP V?" 结构中将 main verb 标注为 ADJ，导致 `extract_predicate` 无法工作。

**实际影响：**
- C1.5 只能在 spaCy 正确识别 ROOT VERB 的情况下生效
- "Which films did X V?" 和 "Who did X V?" 结构不适用
- "X directed films." / "What did X direct?" 等结构 spaCy 能正确标注

### 论文含义

Theorem III.1 的 Case 6（predicate swap）在当前实现下有一个实质性的覆盖漏洞：

1. **C1.5 的激活率低于设计预期**：依赖 spaCy ROOT dep + pos=VERB，但许多疑问句结构中主要动词被标注为 ADJ/NOUN
2. **实际影响范围**：在 CRAG balanced 数据中，A15 ablation 需要验证 C1.5 的实际激活次数（即使语义正确，predicate 也不一定被提取到）
3. **论文修正**：§III.B 对 Case 6 的描述需要注明 C1.5 的激活条件和已知局限

---

## 关键结论

1. **7/8 cases 通过（reject_rate=1.000）**：entity/time/numeric/geo/struct_op/semantic/novel 维度的不匹配均被正确拦截。
2. **predicate_swap (Case 6) 失败**：`extract_predicate()` 对疑问句结构的 spaCy 依赖解析不稳定，ROOT 动词常被标注为 ADJ。
3. **C1.5 实现有已知局限**：需要 spaCy 正确标注 ROOT VERB；在 "did X V?" 结构中失效。
4. **设计建议**：C1.5 可以改为扩展到 ROOT ADJ（当其 head 是 aux "did/does"）；或者直接使用 relation 字段（entity sub-goal 中已提取）而非 ROOT dep。

---

## 数据来源

- 合成配对：8 类 × 30 query（基于 CRAG 风格的事实查询，纯代码构建，无外部数据）
- v5 default 参数：α=0.07, β=0.07, τ_base=0.85, τ_min=0.75, τ_max=0.97
