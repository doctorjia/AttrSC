# MS MARCO Repeat 实验：语义缓存对比分析

**实验日期：** 2026-05-29 ~ 2026-05-30  
**目的：** 验证语义缓存（GPTCache、AttrHC）在重复/改写查询下的命中率与延迟，分析 AttrHC 的两层查找机制的有效性与局限。

---

## 1. 实验设计

### 1.1 数据集：MS MARCO Repeat 子集

- **原始问题**：MS MARCO validation split 前 100 道问题（搜索引擎风格，全小写）
- **改写生成**：每道问题由 `gpt-4.1-mini` 生成 400 条语义等价改写，共 40,000 条
- **测试集**：每道问题取前 20 条改写，共 2000 条测试查询
- **关键特性**：改写与原始问题语义完全等价，语义缓存理论上应全部命中

### 1.2 六配置对比

| 配置 | 描述 |
|------|------|
| `gptcache_off` | 纯密集检索 RAG，无缓存 |
| `gptcache_on` | GPTCache 语义缓存（ONNX 768d 本地模型，阈值 0.85） + miss 时 RAG |
| `cachecraft_off` | RAG，自然文档顺序 |
| `cachecraft_on` | RAG，CacheCraft 规范文档顺序 |
| `attrhc_off` | AttrHC Pareto Skyline 检索，无缓存 |
| `attrhc_on` | AttrHC 两层缓存（Tier 1 实体硬门 + Tier 2 余弦） + miss 时 Skyline 检索 |

### 1.3 AttrHC 配置

- **分解器**：`RuleBasedDecomposer`（spaCy NER + 年份正则，无 LLM，~9ms/query）
- **编码器 v1**：`text-embedding-3-small`（OpenAI API，1536d）
- **编码器 v2**：`BAAI/bge-base-en-v1.5`（本地，768d，与 GPTCache 同维度）
- **缓存预热**：`direct_inject_warmup`（100 条原始问题直接注入，confidence=0.85）
- **omega 阈值**：0.70（等价于原始余弦 ≥ 0.31）
- **AttributeIndex**：v1 实验时开启，发现问题后 v2 起禁用（见根因分析）

---

## 2. V1 实验结果（API 编码器 + 精确实体匹配 + AttributeIndex 开启）

> 文件：`results/exp_msmarco_repeat/summary.json`

| 配置 | EM | F1 | 命中率 | 误报率 | PQ-命中率 | P50 延迟 | LLM 调用数 |
|------|----|----|--------|--------|-----------|---------|-----------|
| gptcache_off | 0.000 | 0.127 | 0.0% | — | — | 1243ms | 2000/2000 |
| **gptcache_on** | **0.655** | **0.694** | **65.5%** | **0.0%** | **65.5%** | **75ms** | 690/2000 |
| cachecraft_off | 0.000 | 0.124 | 0.0% | — | — | 1127ms | 2000/2000 |
| cachecraft_on | 0.000 | 0.125 | 0.0% | — | — | 1091ms | 2000/2000 |
| attrhc_off | 0.000 | 0.115 | 0.0% | — | — | 2347ms | 2000/2000 |
| **attrhc_on (v1)** | 0.007 | 0.118 | **0.7%** | 0.0% | 0.7% | 2335ms | 1986/2000 |

### 关键观察

- **GPTCache** 命中率 65.5%，零误报，延迟从 1243ms 降至 75ms（**16× 加速**）
- **AttrHC v1** 命中率仅 0.7%，与 off 几乎相同，说明缓存几乎未生效
- **CacheCraft** on/off 无差异，canonical chunk order 对此数据集无效
- EM=0.000（除 GPTCache on）是已知评测问题：MS MARCO 金标答案是长段落，模型输出简短回答，严格匹配必然为 0

---

## 3. AttrHC V1 零命中率根因分析

### 根因 A：AttributeIndex 子串匹配污染（主因）

`AttributeIndex` 从语料库中索引名词短语（noun chunks），`match_query` 用纯子串匹配（`key in q_lower`），导致：

```
". what is a corporation?" → 提取实体：
  "A corporation"（名词短语，含冠词）
  "What i"（"what is" 的前缀，垃圾匹配）
  "ratio"（"corporation" 的子串，垃圾匹配）
  "tion"（"corporation" 的后缀，垃圾匹配）

"What does the term corporation mean?" → 提取实体：
  "corporation"（无冠词）
```

**硬门匹配失败**：`"a corporation"` ≠ `"corporation"` → MISS

**修复**：`match_query` 改用词边界正则 `re.search(r"\b" + re.escape(key) + r"\b", q_lower)`（已在 commit `d189222` 中修复）

### 根因 B：缓存条目缺少实体 bucket 时误返回 MISS（主因）

MS MARCO 原始问题全小写（搜索引擎风格），spaCy NER 难以识别：

```
原始：  "average temperature bardufoss"
→ spaCy NER: 无实体 → 缓存条目：无 ENTITY bucket

改写：  "What is the average temperature in Bardufoss?"
→ spaCy NER: "Bardufoss" (GPE) → EntitySubGoal
```

原始 `_passes_hard_gate` 代码：
```python
bucket = entry.buckets.get(AttrType.ENTITY)
if not bucket or not bucket.payloads:
    return False  # ← BUG：无约束 ≠ 实体不匹配
```

应为 `continue`（跳过此子目标的门控，交由 Tier 2 余弦决定）。

**影响规模**：505/2000 条（25.3%）改写因此被错误拒绝，在每道问题内部呈"全军覆没"模式（20/20 全 miss）。

典型受影响问题：

| 原始问题 | 改写 NER 提取 | 结果 |
|---------|--------------|------|
| `average temperature bardufoss` | "Bardufoss" (GPE) | 全 20 条 MISS |
| `why did the progressive movement fail...` | "the Progressive Movement" (ORG) | 全 20 条 MISS |
| `bmo harris bank routing number kansas city mo` | "BMO Harris Bank" (ORG) | 全 20 条 MISS |

### 根因 C：不同改写产生不同实体变体（次因）

即使原始问题识别出了部分实体，改写可能额外识别出新实体：

```
原始：  "how many years did william bradford serve as governor of plymouth colony?"
→ ENTITY: "william bradford"，无 GEO bucket

改写：  "For how many years was William Bradford the governor of Plymouth Colony?"
→ EntitySubGoal("William Bradford") ✅ 精确匹配
→ GeoSubGoal("Plymouth Colony") → 缓存无 GEO bucket → return False → MISS
```

### 根因 D：精确字符串匹配对大小写/冠词敏感（次因）

```python
# 原始实现
_normalize_entity("A corporation") = "a corporation"
_normalize_entity("corporation")   = "corporation"
# 精确匹配失败，但语义等价
```

---

## 4. V2 实验结果（禁用 AttributeIndex，API 编码器）

**修改**：将 `RuleBasedDecomposer(attr_index=None)`，移除 AttributeIndex 对 MS MARCO 的干扰，仅重跑 attrhc 配置。

> 文件：`results/exp_msmarco_repeat_v2/summary.json`

| 配置 | EM | F1 | 命中率 | 误报率 | PQ-命中率 | P50 延迟 | decomp | retrieve | generate |
|------|----|----|--------|--------|-----------|---------|--------|----------|----------|
| attrhc_off | 0.000 | 0.122 | 0.0% | — | — | 1960ms | 9ms | 583ms | 1169ms |
| **attrhc_on (v2)** | **0.604** | **0.650** | **60.8%** | **0.6%** | **60.8%** | **434ms** | 9ms | 242ms | 395ms |

### 与 GPTCache 对比（v1 GPTCache + v2 AttrHC）

| 系统 | 命中率 | 误报率 | F1（on） | P50（on） | P50（off） | 加速比 |
|------|--------|--------|----------|-----------|------------|-------|
| GPTCache | 65.5% | **0.0%** | 0.694 | **75ms** | 1243ms | **16.6×** |
| AttrHC v2 | 60.8% | 0.6% | 0.650 | 434ms | 1960ms | 4.5× |

### V2 命中率差距分析（60.8% vs 65.5%）

**GPTCache hit & AttrHC miss：505 条（25.3%）**，原因：

1. **NER 不对称**（最大原因）：小写原始问题无实体 → 缓存条目无 ENTITY bucket；正常大写改写有 NER 实体 → 硬门仍因 `return False` 拒绝（此时 `attr_index=None` 但 spaCy NER 仍运行）
2. **精确字符串匹配**：大小写/冠词差异导致匹配失败

**余弦相似度验证**（这些 miss 的改写实际上相似度很高）：

```
原：  "how many years did william bradford serve as governor of plymouth colony?"
改：  "For how many years was William Bradford the governor of Plymouth Colony?"
→ cosine = 0.911，omega = 1.0 ✅ 应该命中，但因 NER 不对称被拒
```

**V2 仍存在的问题**：根因 B（`return False` 而非 `continue`）和根因 D（精确匹配）在 v2 中未修复。

---

## 5. V2 延迟分析

### AttrHC on 命中路径分解（v2）

```
总 P50 = 434ms
  RuleBasedDecomposer (spaCy NER)   ≈   9ms   ← 无 LLM，纯规则
  lookup_two_tier (Tier 1 + Tier 2) ≈   ?ms   ← 小缓存（100 条），很快
  text-embedding-3-small API 调用   ≈ 420ms   ← 主要瓶颈（网络延迟）
```

GPTCache 命中路径 P50 = 75ms，快的根本原因是 ONNX 768d **本地推理**（~5ms），而非算法优势。

### AttrHC off vs gptcache off

| | gptcache_off | attrhc_off |
|---|---|---|
| P50 延迟 | 1243ms | 1960ms |
| decomp | 0ms | **9ms** |
| retrieve | 203ms | **583ms** |（Skyline 检索更重）
| generate | 1252ms | 1169ms |（相当）

AttrHC 检索比 dense 检索慢约 3× 是因为 Skyline 多维度评分。

---

## 6. 已实施的修复（V3）

### 修复 1：rapidfuzz 模糊实体匹配（`attrhc/cache/attrhc.py`）

```python
from rapidfuzz import fuzz as _rfuzz
_FUZZY_ENTITY_THRESHOLD = 90

def _entity_fuzzy_match(query_text, cache_texts):
    q = query_text.lower()
    return any(_rfuzz.WRatio(q, t.lower()) >= _FUZZY_ENTITY_THRESHOLD for t in cache_texts)
```

阈值验证（WRatio）：

| 配对 | WRatio | 判断 |
|------|--------|------|
| "william bradford" vs "William Bradford" | 100 | ✅ 匹配 |
| "A corporation" vs "corporation" | 95 | ✅ 匹配 |
| "the progressive movement" vs "Progressive Movement" | 95 | ✅ 匹配 |
| "Apple Inc" vs "Apple Computer" | 86 | ❌ 拒绝 |
| "Barack Obama" vs "Michelle Obama" | 56 | ❌ 拒绝 |

### 修复 2：空 bucket 改为 continue（`attrhc/cache/attrhc.py`）

```python
# 修复前
if not bucket or not bucket.payloads:
    return False

# 修复后
if not bucket or not bucket.payloads:
    continue  # 无实体约束 → 跳过门控，交由 Tier 2 余弦决定
```

### 修复 3：本地编码器为实验默认值（`experiments/exp_msmarco_repeat.py`）

```bash
# 修复前（默认使用 API）
--encoder-type openai --embedding-model text-embedding-3-small

# 修复后（默认使用本地，与 GPTCache 同维度）
--encoder-type local --text-model BAAI/bge-base-en-v1.5  # 768d
```

---

## 7. 设计讨论：AttrHC 能否超越 GPTCache？

### 在本实验中劣势的根本原因

MS MARCO Repeat 是对 AttrHC **不对口**的测试场景：
- 查询全部退化为纯语义问题（无专有命名实体）
- 缓存仅 100 条，Tier 2 遍历代价可忽略
- 原始问题小写风格与改写的大写专有名词产生 NER 不对称

### AttrHC 理论优势场景

| 维度 | GPTCache | AttrHC |
|------|----------|--------|
| 查找复杂度 | O(N)，与全部 N 条对比 | O(k)，k = 通过硬门的候选数，k << N |
| 误报控制 | 仅靠余弦阈值（需高阈值→漏掉边界改写） | 实体门 + 余弦双重把关（低阈值→更多命中，误报仍低） |
| 大缓存（10K 条） | 每次 O(N) 全量余弦 | Tier 1 哈希过滤后 O(k) 余弦 |

**AttrHC 超越 GPTCache 的条件**：
1. **大缓存** + **多主题混合查询流**：查询 "Apple 营收" 不应匹配 "Samsung 营收"，AttrHC 通过实体门拦截误报，GPTCache 的高余弦可能误报
2. **含时间/数值约束的查询**：时间门可精确过滤"2023年"的问题不匹配"2022年"的缓存
3. **时效敏感知识库**：时间属性门天然避免用过期回答服务新查询

### 目前实验未能测试到的 AttrHC 优势

当前 MS MARCO Repeat 实验是"语义缓存基线测试"，测的是纯改写查询下命中率，**不是 AttrHC 的对口场景**。需要的对比实验：
- **误报率**对比：多实体混合问题（Apple vs Samsung，2023 vs 2022）
- **大缓存扩展性**：N=10,000 时 AttrHC 的 O(k) 优势才显现
- **时间/数值约束**：TimeQA、HotpotQA 数据集

---

## 8. V3 实验结果（本地 BGE-768d + rapidfuzz 门 + empty-bucket-continue）

> 文件：`results/exp_msmarco_repeat_v3/summary.json`

```bash
python -m experiments.exp_msmarco_repeat \
    --encoder-type local --text-model BAAI/bge-base-en-v1.5 \
    --configs attrhc_off attrhc_on \
    --out results/exp_msmarco_repeat_v3
```

| 配置 | EM | F1 | 命中率 | 误报率 | PQ-命中率 | P50 延迟 | LLM 调用数 |
|------|----|----|--------|--------|-----------|---------|-----------|
| attrhc_off (v3) | 0.000 | 0.055 | 0.0% | — | — | 1292ms | 2000/2000 |
| **attrhc_on (v3)** | **0.894** | **0.897** | **96.1%** | **7.0%** | **96.1%** | **55ms** | 78/2000 |

### 三版本全对比

| 系统 | 命中率 | 误报率 | TP 命中率 | F1（on） | P50（on） | 加速比 |
|------|--------|--------|-----------|----------|-----------|-------|
| GPTCache (v1) | 65.5% | **0.0%** | 65.5% | 0.694 | 75ms | 16.6× |
| AttrHC v2（API 编码，禁 AttrIndex）| 60.8% | 0.6% | 60.4% | 0.650 | 434ms | 4.5× |
| **AttrHC v3（本地 BGE，fuzzy 门）** | **96.1%** | 7.0% | **89.4%** | **0.897** | **55ms** | **23.5×** |

**TP 命中率** = 命中率 × (1 − 误报率)，代表真正正确的缓存服务占比。

V3 净正确命中：**1788/2000**，GPTCache 净正确命中：1310/2000（**+478 条，+36.5%**）。

---

## 9. V3 FP 分析：误报来源

### 误报分布

| 被错误返回的答案（截取） | FP 次数 |
|--------------------------|---------|
| "A corporation is a company or group..." | 73 次 |
| "The cost of a first-class postage stamp is now 49 cents." | 23 次 |
| "The Volcano forecast for Apr 12 is 52 degrees..." | 12 次 |
| "Yes" / "No Answer Present." | 12+12 次 |

总计 134 次 FP 全部由 **6 个无实体约束缓存条目**引起。

### 根因：无实体约束条目对所有查询"开放"

```
原始问题（全小写）              spaCy NER 结果       缓存条目结构
". what is a corporation?"  →  无实体              →  无 ENTITY bucket
"postage stamp cost"         →  无实体              →  无 ENTITY bucket
"volcano forecast"           →  无实体              →  无 ENTITY bucket
```

`empty-bucket-continue` 修复让这些条目对所有查询都通过 Tier 1 硬门（`continue`），然后
Tier 2 只需余弦 ≥ 0.31（omega ≥ 0.70）即可命中，门槛极低。

改写后的查询（正常大写，有 NER 实体）命中这些"开放"条目，返回错误答案。

**典型 FP**：

```
改写查询："What was Rachel Carson's purpose in writing 'An Obligation to Endure'?"
  → 实体提取: EntitySubGoal("Rachel Carson's")
  → Corporation 条目：无 ENTITY bucket → 通过硬门 → 余弦 0.38 → omega=0.7 ≥ 0.70 → 错误命中
  → 错误答案: "A corporation is a company or group of people..."
```

### 修复方案讨论

| 方案 | 效果 | 代价 |
|------|------|------|
| **提高 omega 阈值至 0.80**（raw cos ≥ 0.55）| 消除低余弦误报 | 可能损失部分边界改写命中 |
| **对称约束**：query 有实体 + entry 无实体 → 使用更高阈值（0.85）| 精确针对此场景 | 需在 Tier 2 实现条件阈值 |
| **实体约束标志**：记录 warmup 时是否有 NER 实体 | 最精确 | 需修改 CacheEntry 结构 |

当前 7% 误报率在可接受范围内（净 TP=89.4% 远超 GPTCache 的 65.5%），但若部署到生产应优先修复。

---

## 10. V3 延迟分析

### AttrHC v3 on 命中路径

```
总 P50 = 55ms
  RuleBasedDecomposer (spaCy NER)   ≈   9ms
  Tier 2 cosine 查找（100 条缓存）   ≈   1ms
  BAAI/bge-base-en-v1.5 本地编码    ≈  40ms   ← 主要耗时
  P95 = 94ms（少数查询有实体需额外编码）
```

与 GPTCache P50=75ms 相比，AttrHC v3 快 **1.36×**（本地模型，相同维度 768d）。

### attrhc_off v3 vs v2 差异

attrhc_off v3 F1=0.055（低于 v2 的 0.122），原因：编码器从 text-embedding-3-small（1536d API）
换为 BAAI/bge-base-en-v1.5（768d 本地），BGE 模型的密集检索质量在此数据集上略低。
这属于模型切换的正常差异，**不影响 attrhc_on 的评估**（on 模式返回缓存的 gold 答案，F1=0.897）。

---

## 附：Git Commits

| Commit | 内容 |
|--------|------|
| `ca72e2d` | feat: gen_msmarco_repeat + exp_msmarco_repeat 两个实验脚本 |
| `d189222` | fix: AttributeIndex 词边界匹配 + 禁用 attr_index for MS MARCO |
| `9e2741c` | feat: rapidfuzz 实体匹配 + 本地编码器默认值 + 数值保留改写 prompt |
