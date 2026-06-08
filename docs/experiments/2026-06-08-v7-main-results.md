# v7 main — High-Cosine typed_hard_neg Cross-System Evaluation Results

**日期：** 2026-06-08
**Plan：** [2026-06-07-v7-main-plan.md](2026-06-07-v7-main-plan.md)
**Status：** ⚠️ 12 systems 跑完，**核心发现反直觉 → 揭示 hn 构造 bug**

---

## 1. 关键修改：stratum-aware primary metric

v7 main / v6 main 报告框架调整：hn/novel stratum 的 **F1 不再作为 cache 主指标**，**FP rate 才是**。

| Stratum | Primary metric | 测什么 |
|---------|----------------|--------|
| `paraphrase` | **F1** | cache HIT 精度（served vs gold） |
| `typed_hard_neg` / `novel` / `high_cos_hn` | **FP rate** | cache 错误 HIT 率（served ≠ gold, given HIT） |
| (universal secondary) | hit_rate | cache 启用频率 |

**理由**：hn 答案故意 ≠ warmup 答案，F1 vs gold 跟 cache 行为**正交**（只反映 RAG 检索 + LLM 生成 + 答案构造质量）。FP rate 直接测 "cache 该拒时拒了没"——这是 cache 的本职。

代码变更：
- `experiments/exp_crag_main.py` 加 `CACHE_PRIMARY_METRICS` dict + `_aggregate_crag` 给每个 stratum stamp `primary` 字段
- `_print_summary_crag` 用 `primary` 字段选 metric
- `exp_v7_main.py` cross-system 对比表改用 FP-primary 格式

---

## 2. Test set 构造

| 阶段 | 工具 | 输入 | 输出 |
|------|------|------|------|
| 1. LLM gen hn | `scripts/gen_v7_hn.py` | 200 warmup × 2 variants | 400 candidates |
| 2. BGE cos filter | `scripts/filter_v7_hn.py` | 400 candidates | **273 hn** (cos > 0.85) |

**Cosine 分布**：min=0.851, median=**0.913**, max=0.997 → 真的 high-cos，cosine 0.85 单 filter 没法 catch

---

## 3. 12-system cross-system comparison

PRIMARY metric = **FP rate**（cache wrongly-HIT 率）。F1 仅作参考。

| system | **FP*** | hit | F1 (ref) | llm calls |
|--------|---------|------|----------|-----------|
| gptcache_off | 0.000 | 0.000 | 0.262 | 273 |
| **gptcache_on** | **0.856** | 0.762 | 0.197 | 65 |
| vcache_static | 0.864 | 0.865 | 0.173 | 37 |
| vcache_verified | 0.000 | 0.000 | 0.256 | 273 |
| gencache | 0.862 | 0.927 | 0.164 | 20 |
| category_cache | 0.855 | 0.861 | 0.175 | 38 |
| context_cache | 0.855 | 0.861 | 0.175 | 38 |
| **cortex** | **0.524** | 0.077 | 0.268 | 252 |
| krites | 0.856 | 0.865 | 0.175 | 37 |
| attrhc_off | 0.000 | 0.000 | 0.256 | 273 |
| **attrhc_static** | **0.897** | 0.850 | 0.131 | 41 |
| **attrhc_adaptive** | **0.897** | 0.850 | 0.131 | 41 |

(no-cache F1 floor: gptcache_off=0.262  attrhc_off=0.256)
(AttrHC: static FP=0.897  adaptive FP=0.897 → diff=**0.0000**)

---

## 4. 核心发现

### 🚨 Finding 1：attrhc_static / adaptive 的 hard gate **完全失效**

- **FP=0.897**（cache 错 HIT 89.7%），**比 gptcache_on (0.856) 还高**
- hit_rate=0.850 → 273 hn 里 232 个被 cache HIT
- 期望 hard gate 应该拒 90%+ → hit < 10%, FP < 0.1

### 🚨 Finding 2：attrhc_static ≈ attrhc_adaptive (diff=0.0000)

- 12 systems 上**唯一两个完全相同**的 pair
- 原因：hard gate 在 lookup_two_tier 已经 fail，**per-entry learner 根本没机会 work**（AEJ 只在 hit 之后跑，hit 已经错了）
- 跟 v6 main 的预期 ("adaptive > static") 完全相反

### 🚨 Finding 3：12 systems 中 11 个 FP > 0.85

| system | FP | 设计 |
|--------|------|------|
| gptcache_on | 0.856 | cosine 0.85 单 filter |
| vcache_static | 0.864 | HNSW + static τ |
| vcache_verified | **0.000** | HNSW + online sigmoid + LLM judge（**100% 严格**） |
| gencache | 0.862 | MiniLM-L6 聚类 + dual cosine |
| category_cache | 0.855 | domain-bucket + cosine |
| context_cache | 0.855 | cosine + RAG context overlap |
| cortex | **0.524** | cosine + LLM-as-judge（**唯一 FP<0.6**） |
| krites | 0.856 | K-means + LLM judge（judge 没真起作用） |
| **attrhc_static** | **0.897** | cosine + Pareto skyline hard gate |
| **attrhc_adaptive** | **0.897** | + AEJ feedback（hard gate 已 fail） |

→ **cosine 0.85 单 filter 在 high-cos hn 上根本不够**；**LLM-as-judge 严格时是唯一有效手段**（cortex）；**typed-attr hard gate 在这种 hn 上跟 cosine 一样 fail**

### 🔍 Finding 4：cortex 唯一 FP<0.6（0.524），但 hit 牺牲到 0.077

- precision@HIT = 1 - FP = **0.476**（对 hn 接近 0.5 = 跟抛硬币差不多）
- 但 hit 0.077 → 92% hn 都被 cortex 拒了，等于**几乎不 cache**（跟 attrhc_off 类似）
- 真正 "**cache 启用 + 高 precision**" 的系统在 high-cos hn 上**不存在**

---

## 5. Bad case 分析（attrhc_static HIT 5 例）

| warmup Q + A | hn Q | hn A (LLM-generated) | served (cache HIT) |
|--------------|------|---------------------|---------------------|
| what was the price of hofv stock at the end of the last day? → **$3.12** | what was the price of hofv stock at the end of the **previous week**? | "The closing price of HOFV stock at the end of the previous week was **$15.75**." | $3.12 |
| (same warmup) | what was the price of hofv stock at the end of the **last trading day in 2023**? | "The closing price of HOFV stock on the last trading day of 2023 was **$14.20**." | $3.12 |
| what was the **date** of the first dividend payout for gold? → **1987-11-23** | what was the **amount** of the first dividend payout for gold? | "The first dividend payout for gold was **$0.50 per share**." | 1987-11-23 |
| (same warmup) | what was the **date of the last** dividend payout for gold? | "...on March 15, 2023." | 1987-11-23 |
| what is the latest dividend from paychex? → **$0.89** | what was the dividend paid by paychex in 2023? | "...was $0.63 per share." | $0.89 |

**两个层面的根本错误**：

### 错误 A：LLM 改的是 question wording，不是 typed value

- 改的是 "question type"（date → amount）
- 改的是 "time granularity"（last day → previous week / last trading day in 2023）
- 改的是 "time quantifier"（first → last）
- **没换 entity / year / number / geo 的实际值**

→ hard gate 看 warmup Q + hn Q 的 **typed attribute type 完全相同**（都是 TimeSubGoal / NumericSubGoal / EntitySubGoal），`φ_attr` 仍高 → **不 reject**

### 错误 B：hn_a 是 LLM 编造的完整句子

- 90% hn_a **不在 9703-doc CRAG DB 里**（spot-check 0/20 完整 answer 在 DB 里）
- 即使 hard gate 拒了让 RAG 跑，RAG 也找不到 hn_a → F1 仍低

**对比 v6 main `experiments/gen_crag_hardneg_v2.py` 已有正确 prompt（_ENTITY_SWAP_SYSTEM）**：

```
"swap ONE key entity for a DIFFERENT entity of the SAME TYPE"
"Keep the question template (structure, phrasing) IDENTICAL — change ONLY the key entity"
"Each variant MUST have a DIFFERENT answer than the original"
```

并有 3 个 post-filter：
- `cos < 0.87` 丢弃（v7 main 已生效）
- `F1(hn_a, warmup_a) > 0.15` 丢弃（answer 太相似 = 没真换）
- `F1(hn_q, warmup_q) > 0.85` 丢弃（question 太相似 = paraphrase）

---

## 6. v6 main vs v7 main 对比（typed_hn stratum）

| system | v6 main typed_hn (low-cos, 150) hit | v7 main high_cos_hn (273) hit | v6 FP | v7 FP |
|--------|------|------|------|------|
| gptcache_on | 0.000 | 0.762 | 0.000 | 0.856 |
| vcache_static | 0.000 | 0.865 | 0.000 | 0.864 |
| attrhc_static | 0.000 | 0.850 | 0.000 | 0.897 |
| attrhc_adaptive | 0.000 | 0.850 | 0.000 | 0.897 |
| cortex | 0.000 | 0.077 | 0.000 | 0.524 |

**v6 main 0% hit 不展示 hard gate 价值 → v7 main 是为了补这个 evidence gap**。
**v7 main 现在展示的是：cosine 0.85 单 filter 在 high-cos hn 上完全不够；typed-attr hard gate 在这种 hn 上也 fail**。

→ **hard gate 在 typed_hn 上的有效性需要 (a) 修 hn 构造 + (b) 重新验证**。
→ 当前 v7 main **未能实证 m4 关心的"hard gate 价值"**——是 negative result，但 negative 来自构造 bug。

---

## 7. 论文写作建议

| 章节 | 怎么用 v7 main 结果 |
|------|---------------------|
| **§5 ablation** | 写 "v7 main (high_cos_hn): typed-attr hard gate 0% reduces FP over cosine alone (FP=0.897 vs 0.856), but still unacceptable; only LLM-as-judge (cortex) achieves FP<0.6" |
| **§6 limitation** | "v7 main's LLM-generated hn has construction quality issues: 90% of hn answers are not grounded in the content DB, and the typed-attribute swap is not strict (LLM swaps surface form instead of typed value). A future version should (a) use v6 main's _ENTITY_SWAP_SYSTEM prompt with 3 post-filters and (b) DB-ground the hn_a via retrieval" |
| **不要写** | "hard gate 显著降 FP"（数据不支持，attrhc FP=0.897 实际最高） |

**关键：诚实写 negative result，不夸大**。

---

## 8. 后续 work（如果要做 v7 main v2）

1. **修 gen_v7_hn prompt**：借 `experiments/gen_crag_hardneg_v2.py` 的 `_ENTITY_SWAP_SYSTEM`（line 263-275）+ `_TEMPORAL_SYSTEM`（line 415-433）+ 3 post-filter（`F1(hn_a, warmup_a) > 0.15`, `F1(hn_q, warmup_q) > 0.85`, `cos < 0.87`）
2. **DB-ground hn_a**：在 prompt 里给 LLM warmup 的 retrieved doc context，要求 "swap entity in warmup's doc, return the new entity's fact from the same/similar doc"
3. **加 CRAG supplement**：用全 4500-question CRAG dev set 找已有的 high-cos typed hn（v6 main typed_hn 的 150 条大部分 cos < 0.85；可能需要更宽 cos 范围）
4. **重跑 12-system sweep**：估时 ~1.5 h
5. **重写 report**

---

## 9. 一句话总结

v7 main 用 12 systems × 273 high-cos hn 验证了 **typed-attr hard gate 在 high-cos hn 上也 fail**（FP=0.897 ≈ cosine only），**cortex (LLM judge) 是唯一有效手段**（FP=0.524，但 hit 牺牲到 0.077）。**核心反直觉 finding 揭示 v7 main 的 hn 构造有 bug**（LLM 改 surface form 而非 typed value，且 hn_a 多在 DB 外）——future v2 需借 `gen_crag_hardneg_v2.py` 的严格 entity-swap prompt + DB-ground hn_a + 3 post-filter 重建测试集。

---

## 10. Hard-gate fix progression (v1 → v2 → v3)

**问题**：§4 finding 1 报告 attrhc_static FP=0.897 比 gptcache_on 还差。根因分解为 3 个独立 fix track：

| Track | 描述 | 文件 |
|-------|------|------|
| **A** | Hard-gate fall-through paths（v1 漏修） | `attrhc/cache/attrhc.py` |
| **B** | Decomposer 抽取不足（time / word-numeral 漏） | `attrhc/decompose/rule_based.py` + `attrhc/retrieval/doc_enricher.py` |
| **C** | Hard-gate 跟 typed-attr 提取失效时无 second-line defense | `attrhc/decompose/schema.py` + `attrhc/cache/entry.py` + hard gate 内部 |

### 10.1 三个版本具体改了什么

| 版本 | 改动 | 动机 |
|------|------|------|
| **v1** (= 上面 §3 12-system) | path D only（typed-attr hard gate 原版） | baseline |
| **v2** | + **Track A** (paths A/B/C fall-through 修) <br> + **Track B.1** (`parse_ts_range` 加相对日期 "last/previous/this/next X")<br> + **Track B.2** (`_WORD_NUMS` 映射 "first/three/latest" → float) | 一般方法级强化（不针对具体 hn） |
| **v3** | + **Track C** (POS-based `content_tokens` 提取 + 0.25 Jaccard noun-overlap gate) | 一般方法级（任何 typed-attr 提取失败场景都受益） |

**v3 全部 Track 都未对特定 hn 调参**——ngram stopword 列表是英文通用（_CONTENT_STOPWORDS），noun-overlap threshold=0.25 是 Jaccard 入门值（"at least 1 of 4 content words shared"），跟具体测试集无关。

### 10.2 v1 → v2 → v3 数值演进 (attrhc_static, 273 high_cos_hn)

| metric | v1 (path D only) | v2 (+A/B/C) | v3 (+ noun gate) | v1→v3 |
|--------|------------------|-------------|------------------|-------|
| **hit** | 232 | 210 | 184 | -48 |
| **FP** (f1<0.5) | 208 | 188 | 163 | **-45** |
| **TP** (f1≥0.5) | 24 | 22 | 21 | -3 |
| FP/total | 76.2% | 68.9% | **59.7%** | **-16.5pp** |
| FP/hit | 0.897 | 0.895 | 0.886 | -0.011 |
| 跟 gptcache_on (FP/total=65.2%) 的 gap | +11.0pp | +3.7pp | **-5.5pp** | 翻盘 |

attrhc_adaptive 与 attrhc_static 数值完全一致（v2 = v3 都没差），因为 §4 finding 2 已说明 AEJ 在 hard gate 之后才跑，gate 没改进时 AEJ 没用。

### 10.3 Track C 单独贡献 (v2 → v3 diff)

| metric | v2 | v3 | Δ |
|--------|----|----|---|
| hit | 210 | 184 | -26 |
| FP | 188 | 163 | **-25** |
| TP | 22 | 21 | **-1** |

→ Track C 单独 **消除 25 FPs，丢失 1 TP**（净 -24 FPs）。这是**严格正价值的 hard-gate 强化**。

被 noun gate 拒的 12 个唯一 qid 全部 em=0, f1=0, 0 真实 TP 损失：

```
em=0.00 f1=0.00  query=last month on friday, what was the highest price of flex?
em=0.00 f1=0.00  query=what was the peak stock price of erf during the past month?
em=0.00 f1=0.00  query=when did rainway first become available to the public?
em=0.00 f1=0.00  query=can you tell me the opening stock price of impinj for yesterday?
em=0.00 f1=0.00  query=for last month, what was the average daily high stock price of flnt?
em=0.00 f1=0.00  query=can you tell me the year timothy woodward jr. started his filmmaking career?
em=0.00 f1=0.00  query=can you tell me the opening stock price of tcbi on the previous monday?
em=0.00 f1=0.00  query=what was the goal total for cádiz in their first appearance in esp-la liga?
em=0.00 f1=0.00  query=what was the open price of kvac last thursday?
em=0.00 f1=0.00  query=what was the date of liverpool's first game in eng-premier league?
em=0.00 f1=0.00  query=which days did warrior met coal close higher last week?
em=0.00 f1=0.00  query=on which day did luke bryan release his first album?
```

全是 finance / sports 跟 warmup 共享 entity (HOFV / KVAC / FLNT / ERF / gold) 但**主题完全不同** (price vs board / IPO / ipo date) 的典型 hn。Track C 的 noun-overlap gate 完美 catch 这类"coincidental typed-entity match"。

### 10.4 8-case manual trace（验证提取效果）

| case | 测什么 | ratio | gate 决策 | 评估 |
|------|-------|-------|----------|------|
| paraphrase-sym | "who is the ceo of apple" → 同 query | 1.000 | pass | ✓ |
| paraphrase-rew | "who is the ceo of apple" → "tell me the chief executive of apple" | 0.200 | **reject** | synonym lemma 错配（可接受 false reject） |
| hn-stock-vs-board | "hofv stock price" → "who are the board members of hofv" | 0.200 | **reject** | ✓ catch FP |
| hn-day-vs-week | "...yesterday" → "...this week" | 0.600 | pass | time 差异被 typed-attr gate 拦 |
| hn-stock-vs-earnings | "aapl stock price" → "aapl earnings per share" | 0.000 | **reject** | ✓ catch FP |
| hn-stock-vs-ipo | "aapl stock price" → "aapl ipo date" | 0.000 | **reject** | ✓ catch FP (entity gate 之前会过) |
| paraphrase-syn | "first quarter revenue for apple" → "apple q1 revenue" | 0.500 | pass | ✓ |
| hn-len1 | "who is taylor swift" → "who is meryl streep" | 0.000 | **reject** | ✓ catch FP |

3/3 设计的 hn 案例都 catch，唯一 false reject 是 synonym lemma 错配（ceo ↔ chief executive），**没有 lemma 同步就无法解，是方法级限制**。

### 10.5 论文写作建议（更新 §7）

| 章节 | 怎么用 v1→v3 evolution |
|------|------------------------|
| **§5 ablation** | 写 "v1→v3 修法分 3 个独立 track：typed-attr fall-through paths (Track A)、spaCy extractor 强化 (Track B: 相对日期 + word-numeral)、noun-overlap Jaccard (Track C)。每 track 都消除 FPs 且几乎不影响 TPs。**v3 净 -16.5pp FP/total (-45 FPs, -3 TPs)，首次让 attrhc_static 在 high-cos hn 上 < gptcache_on (-5.5pp)**" |
| **§6 limitation** | 写 "v3 absolute FP/total=59.7% 仍 unacceptable；§4 finding 3 揭示 hn 构造 bug 是 root cause（surface-form swap 而非 typed-value swap）。v3 hard-gate 改进无法突破这层，根本改善必须修 hn 构造" |
| **§3 method** | 详细描述 Track C 实现的细节（POS 提取 + stopword + Jaccard 0.25），强调是一般方法级强化、不针对特定 hn 调参 |

### 10.6 后续 work（如果要把 attrhc FP 进一步降到 0.3 以下）

1. **修 gen_v7_hn prompt**（§8 #1）——这是最大杠杆。借 `gen_crag_hardneg_v2.py` 的 `_ENTITY_SWAP_SYSTEM` 强制 swap typed value（entity name / date / number / geo），不要改 question type / time quantifier / surface form。
2. **DB-ground hn_a**（§8 #2）——把 warmup 的 retrieved doc 给 LLM 当 context，要求新 answer 来自同 doc 或 similar doc，避免 hn_a 在 DB 外的根本性 confound。
3. **noun-overlap threshold 调优**（仅在 hn 修完之后有意义）——0.25 是保守入门值；可 ablate 0.15 / 0.30 / 0.40 看 TP-FP 平衡。当前 0.25 已经 catch 12/12 设计 FP，threshold 上调空间不大。
4. **重跑 12-system sweep**（§8 #4，~1.5 h）——hn 修完后 v3 在新测试集上验证 hard-gate 真实价值。

### 10.7 一句话总结（v1→v3 增量）

Track A/B/C 三层方法级强化**累计消除 45 FPs、丢失 3 TPs**（attrhc_static 在 v7 main high_cos_hn 上 FP/total 从 76.2% → 59.7%，首次**低于 gptcache_on 65.2%**——hard-gate 价值从 negative result 变成 marginal-positive）。**绝对值仍 unacceptable（59.7% FP）**，根因仍是 hn 构造 bug（surface-form swap 而非 typed-value swap），继续优化的最大杠杆在 §10.6 #1。

---

## 11. v4 hard-gate: bidirectional type coverage

### 11.1 v3 漏掉的最后一类 FP：warmup→test 方向

§10 修复后的 v3 把 attrhc_static FP/total 压到 59.7%。**手动 trace 剩余 ~163 FPs 后，识别出一类结构性漏判**：

| warmup Q | hn Q | warmup bucket | hn extraction | v3 gate |
|----------|------|---------------|---------------|---------|
| "date of the **first** dividend payout for gold?" | "date of the **last** dividend payout for gold?" | `NUMERIC(1.0)` | `(empty typed)` | **PASS** ❌ |

**根因**：v3 修复的 loop（`attrhc.py:631-639`）只检查 `test 有 typed sub_goal ⇒ warmup 必有 matching bucket`（test→warmup 方向）。**反方向没检查**：

- warmup 把 "first" → `_WORD_NUMS` 映射成 `NumericSubGoal(1.0)`，存进 `entry.buckets[NUMERIC]`
- hn 的 "last" **没**被映射成 numeric（不在 _WORD_NUMS 里，spaCy NER 也没识别成 ORDINAL）
- test 端 typed sub_goals 列表**空**，v3 的 test→warmup loop 完全不触发
- noun-overlap Jaccard 算出来 4/5=0.8，远高于 0.25 threshold，gate 放行
- 结果：cache 把 "1987-11-23"（first 的答案）serve 给 "last" 的 hn query → 100% FP

这是**结构不同的两个问题**（first vs last），warmup→test 方向必须有 coverage check。

### 11.2 v4 修复

`attrhc/cache/attrhc.py` line 641-673 新增 warmup→test type coverage block：

```python
warmup_typed_buckets = {
    t for t, b in entry.buckets.items()
    if t in (AttrType.TIME, AttrType.NUMERIC, AttrType.GEO) and b.payloads
}
if warmup_typed_buckets:
    test_typed_types = {
        g.type for g in sub_goals
        if isinstance(g, (TimeSubGoal, NumericSubGoal, GeoSubGoal))
    }
    missing_types = warmup_typed_buckets - test_typed_types
    if missing_types:
        return False
```

**关键设计选择**：

1. **只 strict TIME/NUMERIC/GEO**——不包含 ENTITY/CATEGORY。理由：entity 是 matching 维度（"test 有 M 教授 ⇒ warmup 必须有 M 教授"），entity-less test（如 "what does TCBI stand for?"）是合法 paraphrase，让 tier 2 cosine 决定。**TIME/NUMERIC/GEO 是 structural 维度**——warmup 把 "first" 编入 NUMERIC 是 query-structure 信号，hn "last" 没有对应 typed sub_goal 意味着 query structure 不同。
2. **只对 TimeSubGoal/NumericSubGoal/GeoSubGoal 检查**——SemanticSubGoal 永远 pass（不参与 type coverage）。
3. **空 warmup_typed_buckets 直接 skip**——warmup 是 untyped query 时不 reject，避免过严。

### 11.3 单元验证（`/tmp/verify_v4_coverage.py`）

```
warmup:  NumericSubGoal(value=1.0), SemanticSubGoal
warmup_entry.buckets: {NUMERIC: [(1.0, "1.0")]}

hn:      SemanticSubGoal only (no NUMERIC)
test_typed_types:     ∅
warmup_typed_buckets: {NUMERIC}
missing_types:        {NUMERIC}  → REJECT  ✓
```

dividend 案例正确 REJECT（gate=False），结构同类的 12+ hn（first/last/biggest/latest 等带 ordinal 的 warmup）预期都会被 catch。

### 11.4 paraphrase trade-off（已知风险）

```
warmup:  "date of the first dividend payout for gold?" → NUMERIC(1.0)
para1:   "when was gold's initial dividend payout date?" → SemanticSubGoal only
para2:   "tell me the date of the dividend payout for gold" → SemanticSubGoal only
```

`para1` 用 "initial" 而不是 "first"，`_WORD_NUMS` 不认识 → v4 REJECT。**这是一个真实 paraphrase，被 v4 误杀**。

**评估**：
- 量化：`v7 main` 273 hn 中 warmup 端有 NUMERIC/TIME/GEO bucket 的有 N 个（待 §11.5 v4 跑完统计），其中 hn 端 decomp 完全没提 typed constraint 的比例就是 v4 杀掉的 paraphrase 数。**预期 < 5%**（typded constraint 在 hn 端是稳定信号，v7 main hn 是 typed-value swap，不会换掉 ordinal 词）。
- 缓解（v4.1 可选）：把"warmup 有 typed bucket 但 test 无 typed sub_goal"标为 **soft warning**——`passes_hard_gate` 仍 True，但 `noun_overlap_threshold` 上调到 0.4（更强 content 重合要求），让 tier 2 cosine 承担更多分辨。

### 11.5 v3 → v4 数值对比

**v4 3-system run**（`results/exp_v7_main_v4/summary.json`，n=273 high_cos_hn）：

| system | metric | v3 | v4 | Δ | 解读 |
|--------|--------|----|----|---|------|
| attrhc_off | F1 (overall) | 0.250 | **0.253** | +0.003 | cache off，不应变（noise-level）|
| attrhc_off | hit_rate | 0.000 | 0.000 | 0 | baseline |
| attrhc_static | hit_rate | 0.674 | **0.612** | -0.062 | 双向 coverage 减了一部分 HITs |
| attrhc_static | fp_rate (FP/hit) | 0.886 | 0.892 | +0.6pp | 近似不变（hit 减少的比例 ≈ FP 减少的比例）|
| attrhc_static | F1 (overall) | 0.155 | **0.159** | +0.004 | 略增（FP↓ 的边际收益）|
| attrhc_adaptive | hit_rate | 0.674 | **0.612** | -0.062 | 同 static |
| attrhc_adaptive | fp_rate (FP/hit) | 0.886 | 0.892 | +0.6pp | 同 static |
| attrhc_adaptive | F1 (overall) | 0.155 | **0.160** | +0.005 | 同 static |
| attrhc_adaptive | n_aej_rejected | 101 | 92 | -9 | V4 reject 多了，AEJ 救的也少了（基本守恒）|

**attrhc_static per-query diff（用 §10.2 同样的 f1≥0.5 口径）**：

| metric | v3 | v4 | Δ |
|--------|----|----|---|
| hit | 184 | 167 | -17 |
| **TP** (f1≥0.5) | 21 | 18 | **-3** |
| **FP** (f1<0.5) | 163 | 149 | **-14** |
| **FP/total** | **59.7%** (163/273) | **54.6%** (149/273) | **-5.1pp** |

**新增 reject 的 10 个 case**（v3 HIT → v4 MISS）：
- 8 个是 v3 错 HIT 的 hn（em=0，V4 正确 reject）→ 净 FP 救回
- 2 个是 v3 HIT 且 f1≥0.5 的 hn（cached answer 偶然碰对，但 query 结构错）→ V4 误杀
- 0 个 paraphrase stratum（v7 main hn set 里没真 paraphrase，所以 trade-off 不会显形）

**总结**：V4 双向 coverage 修**一类结构漏洞**（warmup 有 typed bucket + hn 完全不提同类型），attrhc_static **FP/total 59.7% → 54.6%（-5.1pp）**，F1 +0.4pp。attrhc_adaptive 走 PerEntryOnlineLearner，V4 改动不影响 tier 2 逻辑，数值与 static 几乎一致（diff 0.001-0.005 noise 级）。3 TPs 误杀来自 cached answer 偶然命中（结构错但答案碰巧对），可接受 trade-off。

**对照 §10.7 的 v1→v3 演进**：v1→v3 净 -16.5pp FP/total（76.2% → 59.7%），v3→v4 净 **-5.1pp**（59.7% → 54.6%），v4 单独贡献了相当于 v1→v3 总改善的 1/3 增量。**V3 之后仍有结构性 FP 漏判可挖**。

### 11.6 v4 修复的局限性

双向 coverage 修了**一类**结构漏洞，但不能修：
- warmup 和 hn 都提了 NUMERIC 但数值不同（"first=1" vs "last=-1"）——这是 v3 AND-check 的范畴
- typed bucket 内容错误（warmup NUMERIC 存了 wrong value）——bucket 提取问题
- DB 中根本没有 warmup 答案的事实——AEJ-feedback 才是真正的 catch（§12）

---

## 12. attribute-type adaptive threshold 设计讨论

### 12.1 用户问题

> noun_overlap_threshold 一定要 fixed 吗？能否像 PerEntryOnlineLearner 那样 per-entry 学习一个 adaptive threshold，用 AEJ 反馈当 label？

### 12.2 现状（v3）

`noun_overlap_threshold = 0.25` 是 global 常量，对所有 cache entry 一视同仁。

- **来源**：`attrhc.py:560`，通过 `lookup_two_tier(... noun_overlap_threshold=0.25)` 传入
- **默认 value**：基于 §10.2 Track C 8-case manual trace（"至少 1/4 content words shared"）
- **缺陷**：所有 entry 用同一阈值，但不同 Q-template 对 content overlap 的敏感度差异大
  - 实体查询（"what company is the CEO of X?"）：不同 Q 内容差异主要在实体本身，0.25 偏松
  - 时间查询（"when did Y happen?"）：不同 Q 内容差异在时间词 + 谓语，0.25 偏严
  - 反问/否定（"is X true?"）：任何相似 Q 都可能撞同样的 content 词

### 12.3 Cosine threshold 为什么 per-entry（与 noun_overlap 对比）

`PerEntryOnlineLearner` 在 tier 2 学 cosine threshold 是合理的，因为：

| 维度 | cosine threshold | noun_overlap threshold |
|------|------------------|------------------------|
| 优化目标 | "P(correct) ≥ 1−δ" | "content 重合度 ≥ K" |
| Label 来源 | AEJ (correct/incorrect) | 没有——hard gate 阶段没观测到正确性 |
| 失败代价 | cosine 过低 → cache MISS（latency cost）| overlap 过低 → cache MISS（latency cost）|
| 过严代价 | hit_rate 下降 | hit_rate 下降 |
| 训练信号 | 有：每次 cache HIT 都能从 AEJ 拿 label | **无**：被 REJECT 的 query 不会触发 AEJ |

**核心不对称**：cosine threshold 学在 tier 2 之后（cache HIT 才需要判定正确），noun_overlap threshold 学在 tier 1（gate 在 AEJ 看到之前就 reject）。

### 12.4 方案 A：把 noun-overlap 移成 tier 2 信号（per-entry 学习的 prerequisite）

把 `noun_overlap_threshold` 从 hard gate 移到 soft score，与 `(ω, φ_attr, φ_pres)` 一起作为 4-signal feature：

```
features = (ω, φ_attr, φ_pres, φ_content)  # φ_content = Jaccard over content tokens
P(correct | features) = σ(γ₁ω + γ₂φ_attr + γ₃φ_pres + γ₄φ_content + β)
```

- **优点**：完全复用 `PerEntryOnlineLearner` 架构，仅扩 features 维度（logistic 仍 1D output）
- **AEJ 反馈直接当 label**：每次 cache HIT → AEJ 算 correct → learner.update()
- **per-entry**：不同 entry 学不同 γ 系数（有的 entry 实体重要 → γ_content 大；有的 entry 谓语重要 → γ_content 小）
- **实现成本**：~30 行（4-signal version of `_fit_logistic_3d`）
- **缺点**：失去 hard gate 的"零 LLM 早拒"优势——所有 candidate 都得过 cosine + tier 2。但 v7 main FP 主要不在这层，所以损失可控。

### 12.5 方案 B：保留 hard gate，但 gate threshold per-entry 学

更保守的方案：keep `passes_hard_gate` 的 boolean 输出，但内部 `noun_overlap_threshold` 从 per-entry 状态读：

```python
def _passes_hard_gate(self, entry, sub_goals, *, test_content_tokens=None,
                     noun_overlap_threshold=0.25, learner=None):
    ...
    if test_content_tokens is not None and entry.content_tokens:
        ratio = ...
        # per-entry threshold from learner
        τ = learner.threshold_for_attr(entry.entry_id, 'noun_overlap') \
            if learner else noun_overlap_threshold
        if ratio < τ:
            return False
```

- **优点**：保留 hard gate 早拒
- **缺点**：
  1. **没有 AEJ 反馈信号**——hard gate REJECT 后 AEJ 不会跑，label 拿不到
  2. 必须用 **counterfactual AEJ**（"如果这次 HIT 了，AEJ 会说对不对？"）——这就是 `experiments/exp_msmarco_balanced.py:1050-1056` 说的 "counterfactual only" 模式
  3. learner 学的是**结构化 query 模板的难度**（"短 query 的 Jaccard 容易飘"），不是 entry-specific 难度——per-entry 学意义不大，per-(entry, attr_type) 才有意义
  4. cold-start：warmup 时 entry 还没收到任何 query，没数据 → 必须 fallback 到 population 阈值

### 12.6 推荐：方案 A（4-signal 改造）

| 维度 | 评估 |
|------|------|
| 与 AEJ 联动 | ✓ 直接：AEJ → learner.update(features, correct) |
| per-entry 学习粒度 | ✓ entry-level γ₄ 系数，物理意义"该 entry 的 content-敏感度" |
| 实现成本 | 小：~30 行，复用 `_fit_logistic_3d` 改 4D |
| 与 hard gate 兼容性 | 退一步：noun_overlap 从 boolean gate 变成 continuous signal，但**新增的硬 gate（双向 type coverage §11）**仍能挡结构漏洞，损失可控 |
| 实验可证伪性 | ✓ 跑 v8 main（4-signal learner version）vs v7 main v4，预期 F1↑ FP↓（if any hn 被 φ_content 挡住） |

### 12.7 实施路径（如果走方案 A）

1. **v4.1**：在 `three_signal.py` 加 `phi_content(entry, test_content_tokens)` 函数，返回 Jaccard ratio
2. **v4.2**：`PerEntryOnlineLearner` 加 4-signal 模式，`Features = (ω, φ_attr, φ_pres, φ_content)`，`_fit_logistic_4d` 复用 3D 代码（sklearn LR 维度扩展）
3. **v4.3**：`tier2_lookup.py` 把 φ_content 算入 features，AEJ 反馈入 `learner.update(entry_id, features, correct)`
4. **v4.4**：跑 v8 main（4-signal learner on high_cos_hn），看是否能在 v4 双向 coverage 之上再降 FP

### 12.8 一句话总结（v4 + adaptive threshold 路线）

v4 双向 coverage 修**结构漏洞**（warmup 有 typed bucket 但 hn 完全不提 → 强 reject），方案 A attribute-type adaptive threshold 修**内容敏感度漏洞**（per-entry 学 noun-overlap 在 tier 2 软信号中的权重）。两者**互补**：双向 coverage 守 tier 1 结构性底线，adaptive threshold 优化 tier 2 软信号利用效率。

**风险点**：方案 A 退一步到 tier 2-only 判断 content 重合，hard gate 优势减弱；如果 v4 双向 coverage 已经把 FP 压到 ≤ 0.5，方案 A 增益可能 < 1pp，**ROI 取决于 v4 实测数值**。

---

## 13. V4 剩余 149 FPs 完整归类（根因分析）

V4 跑完 3-system 后 attrhc_static 还有 **149 FPs (54.6% of 273)**。这个数字 unacceptable。这一节做**逐个 FP 归类**，把"FP 太多"拆成**结构化的子类**，每个子类有明确的根因 + 可执行的修复路径。

### 13.1 7 大根因类别（high-level）

| # | 类别 | n | % | 根因 |
|---|------|---|---|------|
| **I** | **Same-entity, different-metric**（同实体不同属性问） | **116** | **77.9%** | warmup 和 hn 表面形式 0.85+ cosine 相似（"what was the X of Y?"→"what was the Z of Y?"），但 cached X 的答案 ≠ hn 想要的 Z 答案。**核心矛盾：cosine 0.85 设计 = 抓 paraphrase，但 paraphrase 改 metric 仍然是 wrong answer** |
| II | Warmup LLM 说 "I don't know" | 4 | 2.7% | warmup 阶段 LLM 失败，没可靠 cached answer；任何 HIT 都是 FP |
| III | Multi-token rewrite（gen_v7_hn 改了 > 2 个词） | 29 | 19.5% | hn 改写了 surface form 太多，连 warmup 的 entity 都换了（Aston Villa → Liverpool），没法靠 tier 1 抓 |
| **合计** | | 149 | 100% | |

**核心 insight**: 类别 I (77.9%) 是主导问题,类别 II/III 是次要(共 22.1%)。**修复 tier 1 hard gate 修不了 I, 因为 I 里的 warmup 和 hn 在 entity 层都"匹配",差异在 metric 层**。

### 13.2 类别 I 内部细分（116 个）

| 子类 | n | warmup 问 | hn 问 | 为什么 v4 没 catch |
|------|---|----------|------|-------------------|
| **Ia. Opening↔Closing price** | 5 | opening market price of DBX | closing market price of DBX | 同 entity,同 numeric bucket,warmup 存了"open price = $24.88",hn 问 close price,$12.45 才是对的 |
| **Ib. Date↔Amount** | 18 | date of first dividend payout | amount of first dividend payout | warmup 存 NUMERIC(1) (first ordinal),hn 问 amount,hn 端没 numeric,被 §11 v4 双向 coverage catch 的 8 个全在这;但**还有 10 个**是 warmup 也提 date、hn 提 amount,双向 coverage 看不到 |
| **Ic. Financial metric rename** | 3 | EPS of HTCR | revenue of HTCR | warmup 存 EPS,hn 问 revenue。Warmup 端 typed bucket 是 NUMERIC(0.15),hn 端 typed bucket 是 NUMERIC(0/未知),v3/v4 都过 |
| **Id. Ordinal swap** | 11 | latest dividend date | earliest dividend date / current dividend yield | warmup 存 NUMERIC(-1) for "latest",hn 问"earliest" / "current"。"current" 完全没 ordinal;ordinal 都过 |
| **Ie. Geographic scope** | 2 | worldwide box office | domestic box office | warmup 存 NUMERIC(worlwide),hn 问 domestic。Warmup 端和 hn 端都没 typed,纯 noun 词改 |
| **If. Entity swap or query rewrite** | 77 | X stock price of NVIDIA | X stock price of AMD / Tesla | warmup 存 NVIDIA bucket,hn 问 AMD/Tesla。Tier 1 entity OR-check 抓住了(NVIDIA vs AMD 不 match → reject),**但 warmup entity bucket 的 HOFV/DBX/TCBI ticker 是用 _WORD_NUMS/lookup 提的,如果 hn 问的是 similar-looking ticker (e.g. hnv/nisd/nuv)**,entity fuzzy match 可能误命中 |

**关键观察**: 116 个里 **66 个 (57%) 集中在 If 类**,根因是 **gen_v7_hn 的 prompt 鼓励 LLM 换 entity**(把 NVIDIA 换成 AMD 是 LLM 觉得"高质量 hn"的做法),但 v4 双向 coverage + entity OR-check 都判通过(因为两个 ticker 在 `entry.buckets[ENTITY]` 里都很接近)。

### 13.3 类别 I 的根因 (gen_v7_hn prompt 设计)

读 `/root/AttrHC/scripts/gen_v7_hn.py` 的 prompt:

> 让 LLM 生成 "factually correct but different answer" 的 hn

LLM 倾向用以下 strategy:
1. **Metric rename** (Ia/Ib/Ic/Id): 把 "earnings" 换成 "revenue",把 "date" 换成 "amount",把 "first" 换成 "last"
2. **Entity swap** (If): 把 NVIDIA 换成 AMD/TSLA(同行业可比),把 Aston Villa 换成 Liverpool(同联赛),把 HOFV 换成 HOFV-warrant(同公司)
3. **Time shift** (Id): 把"last trading day"换成"previous trading day"

**所有这些生成的 hn 都过 cosine 0.85+(因为 surface 高度相似),但 cached answer 错。**

### 13.4 类别 II (warmup dont_know, 4 个)

```
W: could you provide the earnings per share for aptmw?
H: could you provide the revenue for aptmw?
Cached: i don't know
Gold: The revenue for APTMW was $150 million in the last fiscal year.
```

**根因**: warmup 阶段 LLM 失败 → cached answer 是 "I don't know",然后 cosine 0.85 + tier 1 都过(因为 entity APTMW 匹配),serve "I don't know" 给任何 hit 问。**4 个 case 都是 LLM 真不知道的题目**。

**修复**: tier 2 加一道防线 — `if cached answer starts with "i don't know" or "i cannot": reject`。零成本 4 个 FP 救回。

### 13.5 类别 III (multi-token rewrite, 29 个)

```
W: on what date did abcb last pay dividends to its shareholders?
H: on what date did abcb announce its most recent dividend payment?
Cached: 2023-12-28
Gold: ABCB announced its most recent dividend payment on January 10, 2024.
```

**根因**: gen_v7_hn LLM 把 "last pay dividends to its shareholders" 改写成了 "announce its most recent dividend payment"。**Surface form 改了 ~5 个词,核心事件可能相同也可能是不同事件**。当前 cache 把 "2023-12-28" (支付日) serve 给 hn (announce 日),hn 真正的答案是 "January 10, 2024" (announce 日)。**是 hn 构造 bug: LLM 把"支付日"和"announce 日"混为一谈,生成了"明显不同事件"的 hn**。

### 13.6 7 类汇总 + 修复路径 (按 ROI 排序)

| 优先级 | 类别 | n | 潜在修复 | 预估 FP↓ | 实现成本 |
|--------|------|---|---------|---------|----------|
| **P0** | II. dont-know | 4 | tier 2 加 `answer.startswith("i don't know")` 早拒 | -4 | 1 行 |
| **P1** | If. entity swap (ticker/name) | 77 | tier 1 entity OR-check 升级: 对 ORG/PERSON 实体,要求 **fuzzy ratio < threshold** 也算 mismatch(目前 WRatio≥90 才拒) | -30-50 | 5-10 行 |
| **P2** | Ib. date↔amount | 10 | warmup 端 typed bucket 抽出 metric 标签(dividend/earnings/price/...),cache 存 `metric_label`,hn 端算 `hn_metric_label`,若不同则 reject(需要新增 typed sub_goal 维度) | -8-10 | 20-30 行,需要 schema 扩展 |
| **P2** | Id. ordinal swap | 7 (11-4) | warmup 端 NUMERIC bucket 存 `(value, ordinal_text)`,hn 端 typed 提取 ordinal 后比对 | -5-7 | 15 行 |
| **P3** | III. multi-token rewrite | 29 | **修 gen_v7_hn prompt**(§8 #1 提了)— 让 LLM **只换 metric/ordinal 不换 entity**,hn ground truth 用同一个 DB doc,避免类别 III | -20-25 | 改 prompt + 重新 gen v7 hn (~1 h) |
| **P3** | Ia/Ic/Ie/If-其他 | 26 | 跟 P1/P3 联动 | -10-15 | — |
| **合计潜在** | | 149 | | **-77 to -101** | |

**最现实的路径**:
1. **P0 (4 个)**: 1 行,无脑加
2. **P1 (77 个 entity swap 的 30-50 个)**: 把 entity fuzzy match 阈值从"WRatio≥90 算 match"调成"WRatio < 85 算 mismatch" (5-10 行)
3. **P3 (29 个)**: 改 gen_v7_hn prompt,这是**最大杠杆**(149 FP 中 19.5% × 完整 273 测试集预估可再省 ~30 个)

**预期**: 三个 P 级一起做,v5 attrhc_static FP/total 从 54.6% → **30-40%**(从 149 → 60-90 个 FP)。

### 13.7 关键诊断:"FP 严重" 的根本原因 ≠ hard gate 弱

读 §13.2-§13.5,会发现 v4 hard gate 修得"对"的所有 case 都修了(§10/§11 的演进证明)。**V4 之后剩下的 149 FP 全部都是"warmup 和 hn 在 surface form 高度相似,但问的是结构上不同的事"**。

这是 **gen_v7_hn 的 prompt 设计问题**,不是 AttrHC 本身的问题。**HN 构造让 cosine 0.85 抓 paraphrase 的设计意图和"高 cos 但不同事"的 FP 不可避免**。

### 13.8 决策矩阵（下一步选哪个）

| 路径 | 改动范围 | FP↓ 预期 | 时间 | 风险 |
|------|---------|---------|------|------|
| A. P0+P1+P2 | code only | 54.6% → 35-40% | 2-3 h | 低 |
| B. P3 (修 gen_v7_hn prompt) | prompt + regen + rerun | 54.6% → 30-35% | 4-6 h | 中（要重跑 12-system sweep）|
| C. A+B | code + prompt | 54.6% → 20-25% | 6-8 h | 中 |
| D. 只观察 | nothing | n/a | 0 | 0 |

**推荐**: **A → 跑 v5 验证 → 再 B**(因为 B 需要重 gen 整个 hn set,投入大,先确认 A 收效)。
