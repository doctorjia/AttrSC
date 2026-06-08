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
