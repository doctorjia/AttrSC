# Skyline Retrieval 重设计：三维标量 Phi

> 最后更新：2026-05-28

---

## 背景与动机

### 当前设计的问题

当前 `SkylineRetriever` 对每个 sub-goal 计算 typed phi：

```
ENTITY  → max cosine(doc.entity_embs, g.emb)   # Python loop over variable-length list
TIME    → max Jaccard(doc.time_ranges, [g.t0, g.t1])  # Python loop
NUMERIC → max 1/(1+|v - g.value|) for v in doc.numeric_vals  # Python loop
GEO     → max cosine(doc.geo_embs, g.emb)       # Python loop
```

实验结果（HotpotQA, N=3000 docs, K_sg=3）：

| 方式 | 检索耗时 P50 | 相对基准 |
|------|-------------|---------|
| cosine_full（纯 cosine，BLAS） | 0.7ms | 1× |
| skyline_full（typed phi） | 407ms | **581×** |

根本原因：`entity_embs`、`time_ranges`、`numeric_vals` 每个文档长度不等，无法构成规整矩阵，不能 BLAS 化。N × K_sg 次 Python 循环成为瓶颈。

### RAG-Sketch 的启发（Zhu et al., 2026）

RAG-Sketch 用**双维度 Pareto skyline** 选 chunk：

- **Presence (φ)**：二值 {0,1}。chunk 是否显式包含 extraction meta-query 中的关键实体/属性关键词。字符串匹配，无向量运算。
- **Semantics (ω)**：标量 [0,1]。chunk 与 query 的 cosine 相似度，可批量向量化。加 score plateau（离散化分箱）避免边缘分数的微小差异导致误删。

两维互补（Lemma 3.4，Complementarity）：high ω but zero φ 的 chunk 依然被保留——语义相关但不含显式关键词的 chunk 不应被丢弃。

---

## 新设计：三维标量 Phi

在 RAG-Sketch 双维度的基础上，增加第三维 **Attributes**，形成三维标量 Phi 框架：

```
φ_attr   ∈ [0,1]   — 属性覆盖维度（结构性信号）
φ_pres   ∈ [0,1]   — 关键词存在维度（显式信号，来自 RAG-Sketch）
ω        ∈ [0,1]   — 语义相关维度（嵌入信号，来自 RAG-Sketch）
```

### 维度定义

#### φ_attr（Attributes）：属性类型覆盖率

**含义**：文档是否具备回答该类型 sub-goal 所需的结构化属性标注？

**计算**（离线，来自 DocEnricher 输出）：

```
对每个 sub-goal 类型 τ ∈ {ENTITY, TIME, NUMERIC, GEO}：
  has_type(doc, τ):
    ENTITY  → len(doc.entity_embs) > 0
    TIME    → len(doc.time_ranges) > 0
    NUMERIC → len(doc.numeric_vals) > 0
    GEO     → len(doc.geo_embs) > 0

φ_attr(doc, sub_goals) = Σ has_type(doc, τ_k) / |sub_goals|
```

**复杂度**：O(K_sg) 标量检查，无循环内向量运算。

**直觉**：一个文档如果连时间标注都没有，就不可能通过 TimeSubGoal 的 phi 门槛，应降权；反之，有丰富 entity 标注的文档更可能真正回答 EntitySubGoal。

#### φ_pres（Presence）：关键词显式存在率

**含义**：文档文本中是否出现了 sub-goal 的关键词/实体名/数值？

**计算**（在线，string matching）：

```
key_term(g):
  EntitySubGoal  → g.value（实体名，如 "Apple Inc"）
  TimeSubGoal    → str(g.start) 中的年份（如 "2023"）
  NumericSubGoal → str(g.value)（如 "42"）
  GeoSubGoal     → g.name
  SemanticSubGoal → None（无显式关键词）

φ_pres(doc, sub_goals) = Σ I(key_term(g_k) in doc.text, lower) / |active_goals|
```

**复杂度**：O(|text| × K_sg) 字符串操作，无向量运算。Python 字符串 `in` 操作底层为 Boyer-Moore，极快。

**直觉**：来自 RAG-Sketch——"2023 年苹果公司的营收"这个问题，包含 "Apple" 或 "2023" 的文档更可能是答案来源，即使其 embedding 语义分不是最高的。

#### ω（Semantics）：语义相关度

**含义**：文档与查询的全局语义相似度。

**计算**（在线，BLAS）：

```
raw_ω = (M @ q_n + 1.0) / 2.0        # M: (N, d) 归一化文档矩阵，单次 BLAS 调用
ω = round(raw_ω × B) / B             # score plateau 分箱，B=10
```

**复杂度**：O(Nd)，单次 BLAS 调用，与 cosine_full 完全等价。

### Skyline 选择

**支配关系**（三维偏序）：

```
C_i ≻ C_j  当且仅当：
  φ_attr(C_i) ≥ φ_attr(C_j)  AND
  φ_pres(C_i) ≥ φ_pres(C_j)  AND
  ω(C_i)      ≥ ω(C_j)
  AND 至少一维严格大于
```

**Pareto 最优集**：

```
S = {C_i | ∄ C_j ≠ C_i 使得 C_j ≻ C_i}
```

不被任何文档支配的文档进入候选池，再按优先级（φ_attr × ω 乘积）排序，取 top-k。

---

## 与当前设计的对比

| 维度 | 当前实现 | 新设计 |
|------|----------|--------|
| ENTITY | `max cosine(entity_embs, g.emb)` ← Python loop, vector | `has_entity(doc)` + `entity_name in text` |
| TIME | `max Jaccard(time_ranges, g.interval)` ← Python loop | `has_time(doc)` + `year in text` |
| NUMERIC | `max proximity(numeric_vals, g.val)` ← Python loop | `has_numeric(doc)` + `str(val) in text` |
| GEO | `max cosine(geo_embs, g.emb)` ← Python loop, vector | `has_geo(doc)` + `name in text` |
| Semantics | `cosine(doc.embedding, g.emb)` × omega | `cosine(doc.embedding, q.emb)` (BLAS) |
| 复杂度 | O(N × K_sg × avg_attrs) Python 循环 | O(Nd) BLAS + O(N × K_sg) 标量/字符串 |
| 预估耗时 | ~407ms (N=3000) | ~1–5ms |

**精度影响**：

当前设计的核心假设是"entity embedding cosine 能衡量实体匹配度"，但实验（无 --enrich）证明效果与纯 cosine 相当（EM=0.173 == 0.173）。

新设计的 φ_pres（关键词匹配）更直接——"2023" 这个字符串出现在文档里，比"2023 与某个时间向量的 Jaccard 距离"更可靠地表明文档包含该年份信息。这与 RAG-Sketch 的 Lemma 3.4 吻合：Presence 和 Semantics 互补，单靠 Semantics 会漏掉关键词稀疏但高度相关的文档。

---

## DocumentSkylineCache 构建的影响

DocumentSkylineCache 是离线构建的，没有具体查询，φ_pres 和 ω 无法计算。构建时只用**两个离线维度**：

1. **类型丰富度（Type Richness）**：文档拥有几种属性类型（0–4）
   ```
   richness(doc) = I(has_entity) + I(has_time) + I(has_numeric) + I(has_geo)
   ```
   从当前的 `len(entity_embs) + len(time_ranges) + ...`（总数量）改为**按类型计二值标志之和**，更关注类型覆盖广度而非数量。

2. **嵌入多样性**：FPS（Farthest-Point Sampling）最大化 `min_dist × log(1 + richness)`（不变）。

构建出的 K 个文档在**属性类型空间**（ENTITY/TIME/NUMERIC/GEO 各类型均匀覆盖）和**语义嵌入空间**（embedding 尽量分散）两个维度上都具有代表性。

在线检索时，这 K 个文档再用三维 phi 与具体查询做 Pareto 匹配。

---

## 实现路线

### Step 1：修改 DocumentSkylineCache 构建的 richness 函数

```python
def _richness(doc: Document) -> int:
    # 改为：类型覆盖数（0-4），而非总条目数
    return (
        int(len(doc.entity_embs) > 0) +
        int(len(doc.time_ranges) > 0) +
        int(len(doc.numeric_vals) > 0) +
        int(len(doc.geo_embs) > 0)
    )
```

### Step 2：新增三维 phi 计算函数

```python
def phi_attr(doc: Document, sub_goals: list[SubGoal]) -> float:
    """有多少种 sub-goal 类型在该文档中有对应属性标注？"""
    covered = 0
    for g in sub_goals:
        if isinstance(g, EntitySubGoal) and doc.entity_embs:
            covered += 1
        elif isinstance(g, TimeSubGoal) and doc.time_ranges:
            covered += 1
        elif isinstance(g, NumericSubGoal) and doc.numeric_vals:
            covered += 1
        elif isinstance(g, GeoSubGoal) and doc.geo_embs:
            covered += 1
        elif isinstance(g, SemanticSubGoal):
            covered += 1  # 语义类型总是"有"
    return covered / max(len(sub_goals), 1)

def key_terms(sub_goals: list[SubGoal]) -> list[str]:
    """提取每个 sub-goal 的关键词用于字符串匹配。"""
    terms = []
    for g in sub_goals:
        if isinstance(g, EntitySubGoal) and g.value:
            terms.append(str(g.value).lower())
        elif isinstance(g, TimeSubGoal) and g.start:
            # 只取年份（4位数字），避免月份/日期格式差异
            year = str(g.start)[:4]
            if year.isdigit():
                terms.append(year)
        elif isinstance(g, NumericSubGoal) and g.value is not None:
            terms.append(str(int(g.value)) if g.value == int(g.value) else str(g.value))
        elif isinstance(g, GeoSubGoal) and g.name:
            terms.append(g.name.lower())
    return terms

def phi_pres(doc: Document, terms: list[str]) -> float:
    """terms 中有多少出现在 doc.text 中？"""
    if not terms:
        return 1.0  # 没有关键词要求，默认 presence 满足
    text_lower = doc.text.lower()
    return sum(1 for t in terms if t in text_lower) / len(terms)
```

### Step 3：修改 SkylineRetriever 的 retrieve_for_subgoals

```python
def retrieve_for_subgoals(self, sub_goals, sg_emb, q_emb, top_k):
    docs = [self.db.get(did) for did in self.db.doc_ids()]
    N = len(docs)

    # ω: 单次 BLAS，O(Nd)
    M = self.db._rebuild_if_needed()  # (N, d) normalized matrix
    q_n = q_emb / (np.linalg.norm(q_emb) + 1e-9)
    raw_omega = (M @ q_n + 1.0) / 2.0
    omega = np.round(raw_omega * self.B) / self.B  # score plateau

    # φ_pres: 字符串匹配，O(|text| × K_sg)
    terms = key_terms(sub_goals)
    pres = np.array([phi_pres(d, terms) for d in docs], dtype=np.float32)

    # φ_attr: 标量检查，O(N × K_sg)
    attr = np.array([phi_attr(d, sub_goals) for d in docs], dtype=np.float32)

    # 三维 Pareto skyline（或阈值过滤）
    # 实现选项 A：阈值过滤（快，近似 skyline）
    mask = (omega >= self.theta_omega)  # 语义门槛
    bonus = attr + pres                 # 属性+presence 加分
    scores = omega * (1.0 + bonus)      # 加权总分，ω 仍是主导
    scores[~mask] = 0.0
    order = np.argsort(-scores)
    return [(docs[i], float(scores[i])) for i in order[:top_k] if scores[i] > 0]
```

**选项 B（完整 Pareto skyline）**：对 N 个文档在三维空间中计算 Pareto 前沿，返回非支配集。计算量 O(N² × 3)，但 N 通常为几百到几千，可接受。

---

## 预期效果

| 指标 | 当前设计 | 新设计（估计） |
|------|----------|---------------|
| 检索延迟 | ~407ms（全量 N=3000） | ~2–5ms（BLAS + 字符串） |
| 与纯 cosine 速度差距 | 581× 慢 | ~3–7× 慢（可接受） |
| Presence 信号 | ❌ 无显式关键词检测 | ✅ 字符串匹配，直接可解释 |
| Attribute 信号 | 向量 cosine（间接） | 类型标志（直接） |
| Semantics 信号 | ω = cosine(doc, q)（已有） | 不变 |
| 依赖 DocEnricher | ✅ 必须（entity_embs 等） | ⚡ 仅需类型标志（更轻量） |

---

## 与 RAG-Sketch 的关系

| 维度 | RAG-Sketch | 我们的设计 |
|------|-----------|------------|
| Presence (φ) | 二值 {0,1}，基于 BM25/关键词 | 软标量 [0,1]，fraction of terms matched |
| Semantics (ω) | cosine sim + score plateau | 相同，继承 |
| Attributes | 无 | **新增**：DocEnricher 类型覆盖率 |
| 应用场景 | 长文档 QA，chunk-level 检索 | DocumentSkylineCache 离线文档选择 + 在线检索 |

核心差异：RAG-Sketch 的 Presence 基于 query decomposition 中 extraction meta-query 的关键词（E(q) 中的实体名/属性名）；我们的 φ_pres 同样基于 sub-goal 的实体名/时间/数值，语义一致。

我们增加的 φ_attr 维度捕捉的是 DocEnricher 提供的**结构性元数据信号**——这一维度在 RAG-Sketch 针对的文本密集型金融/法律文档中意义不大，但在多跳 QA 中，entity/time/numeric 类型标注是判断文档是否"能回答这类问题"的直接依据。
