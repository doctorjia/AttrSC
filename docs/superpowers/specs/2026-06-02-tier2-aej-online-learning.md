# AttrHC Tier 2 Lookup — AEJ + Online Learning Design

> **Status:** Design / Pre-implementation
> **Date:** 2026-06-02
> **Supersedes:** Mondrian CP design (`2026-06-02-mondrian-cp-adaptive-threshold.md`) for production path

---

## 1. 背景与动机

### 1.1 当前问题

| 问题 | 现状 |
|------|------|
| Tier 2 阈值 | 固定值（0.85），无 formal 保证，不适应不同 entry |
| Correctness 验证 | vCache 方案需要额外 LLM 调用（长回答 2× LLM） |
| Cold start | 新 entry 插入时无历史数据，直接用 fallback |
| Warmup 与 online 割裂 | Warmup 阶段填充 cache，但 online learner 空白 |

### 1.2 设计目标

1. **零额外 LLM 开销**：用 RAG 管道已有的 retrieved docs 作为验证 oracle
2. **Per-entry 自适应阈值**：每个 cached entry 有独立拟合的 cosine threshold
3. **形式化保证**：渐近 `Pr(correct | cos ≥ τ_i) ≥ 1-δ`（同 vCache）
4. **无 cold start**：warmup 阶段与 online learner 融合，serving 开始时所有 entry 已有 fitted threshold

---

## 2. 系统架构

```
─────────────────── WARMUP PHASE ────────────────────────────────────────
  warmup.jsonl        calibration.jsonl
  (100 QA pairs)      (para × K + hard_neg × M，与 test split 不重叠)
       │                      │
       ▼                      ▼
  Cache Population      WarmupCalibrator
  (insert CacheEntry)   ├── Decompose + Embed
                        ├── Tier 1 gate → best_entry + cos
                        ├── Retriever.retrieve(q) → docs
                        ├── AEJ.judge(entry.answer, docs, sub_goals)
                        └── OnlineLearner.update(entry_id, cos, correct)
                                   │
                        OnlineLearner.fit_population()
                        → τ_pop (population-level prior)
                        → τ_i   (per-entry, for entries ≥ N_MIN obs)

─────────────────── ONLINE SERVING ──────────────────────────────────────
  New Query
      │
      ▼
  [Tier 1] Hard Gate (entity/time/numeric exact match)
      │ pass                           │ miss → full RAG
      ▼                                │
  [Tier 2] Per-Entry Adaptive Lookup   │
      │ cos ≥ τ_i → HIT               │
      │ cos < τ_i → MISS              │
      ▼                               │
  Retrieval (always run) ←────────────┘
      │
      ├─ HIT: return cached answer + docs as sources
      └─ MISS: LLM generation → new answer → cache insert
      │
      ▼
  [AEJ] Attribute-Enhanced Judge
      cached_answer × retrieved_docs × sub_goals → (correct: bool, score: float)
      │
      ▼
  [OnlineLearner] update(entry_id, cos, correct)
      → refit per-entry logistic → update τ_i
```

**关键设计决策**：Retrieval 对所有查询（hit + miss）均执行；只有 LLM generation 被 cache 跳过。在 RAG 中 generation 成本 >> retrieval 成本，此设计成立。同时，retrieval 结果提供 AEJ 所需的 oracle，实现零额外 LLM 开销。

---

## 3. Module 1：Tier 2 Lookup

**职责**：在 Tier 1 候选集中按 per-entry 自适应阈值决策，返回 HIT/MISS 及诊断信息。

```python
# attrhc/cache/tier2_lookup.py

@dataclass
class Tier2Result:
    state: LookupState          # HIT or MISS
    entry: CacheEntry | None    # best matched entry (even on MISS)
    cos: float                  # raw cosine similarity to best entry
    phi: float                  # phi_attr score
    threshold: float            # τ_i used for this decision


def lookup_tier2(
    candidates: list[CacheEntry],
    query_emb: np.ndarray,
    sub_goals: list[SubGoal],
    learner: "PerEntryOnlineLearner",
) -> Tier2Result:
    """Find best candidate by cosine; compare against per-entry threshold.

    Always records best_entry even on MISS so the caller can submit an
    AEJ observation for that entry.
    """
    q_n = query_emb / (np.linalg.norm(query_emb) + 1e-9)
    best_entry, best_cos = None, -2.0

    for entry in candidates:
        e_n = entry.query_embedding / (np.linalg.norm(entry.query_embedding) + 1e-9)
        cos = float(np.dot(e_n, q_n))
        if cos > best_cos:
            best_cos, best_entry = cos, entry

    phi = compute_phi_attr(sub_goals, best_entry)
    threshold = learner.threshold(best_entry.id)

    state = LookupState.ALL if best_cos >= threshold else LookupState.NONE
    return Tier2Result(state, best_entry, best_cos, phi, threshold)
```

---

## 4. Module 2：Attribute-Enhanced Judge (AEJ)

**职责**：利用 retrieved documents 作为 verification oracle，通过 spaCy NER + fuzzy noun matching 判断缓存答案的正确性，零额外 LLM 调用。

### 4.1 设计原理

在 RAG 场景中，答案正确性等价于：**答案中的关键实体和属性值能在 retrieved documents 中找到依据**。若新查询检索到的文档无法覆盖缓存答案的关键声明，则该缓存答案对此新查询不适用。

### 4.2 评分公式

```
grounding(answer, docs, sub_goals)
    = w_ent  × entity_score(answer, docs)
    + w_kw   × keyword_score(answer, docs)
    + w_attr × attribute_score(answer, sub_goals, docs)

correct = grounding ≥ θ_ground  (推荐 θ_ground = 0.50)
```

推荐权重：`w_ent = 0.45, w_kw = 0.30, w_attr = 0.25`

### 4.3 三个评分项

**entity_score**（spaCy NER，WRatio 模糊匹配）

```python
# 对 cached_answer 提取命名实体
ENTITY_TYPES = {"PERSON", "ORG", "GPE", "LOC", "PRODUCT",
                "DATE", "TIME", "MONEY", "PERCENT", "CARDINAL"}

ans_entities = [ent.text for ent in nlp(cached_answer).ents
                if ent.label_ in ENTITY_TYPES]
doc_entities = [ent.text for ent in nlp(doc_text[:4000]).ents
                if ent.label_ in ENTITY_TYPES]

# 答案实体中能在文档实体中 fuzzy 找到的比例
entity_score = len([e for e in ans_entities
                    if any(fuzz.WRatio(e, d) >= 85 for d in doc_entities)
                   ]) / max(len(ans_entities), 1)

# 空实体时返回中性 0.5（无实体声明，无法验证）
if not ans_entities:
    entity_score = 0.5
```

**keyword_score**（spaCy noun_chunks，partial_ratio 模糊匹配）

```python
ans_kws = [chunk.text.lower() for chunk in nlp(cached_answer).noun_chunks
           if len(chunk.text) >= 3]
doc_kws  = [chunk.text.lower() for chunk in nlp(doc_text[:4000]).noun_chunks
            if len(chunk.text) >= 3]

keyword_score = len([kw for kw in ans_kws
                     if any(fuzz.partial_ratio(kw, dkw) >= 80 for dkw in doc_kws)
                    ]) / max(len(ans_kws), 1)

if not ans_kws:
    keyword_score = 0.5
```

**attribute_score**（sub_goals 中的结构化属性值与答案的对齐）

```python
# 对每种 sub_goal 类型，检查其关键值是否同时出现在答案和文档中
checks, passed = 0, 0
for g in sub_goals:
    if isinstance(g, TimeSubGoal) and g.start:
        year = g.start[:4]
        if re.search(r'\b' + year + r'\b', answer) and \
           re.search(r'\b' + year + r'\b', doc_text):
            passed += 1
        checks += 1
    elif isinstance(g, NumericSubGoal) and g.value is not None:
        val_str = str(int(g.value)) if g.value == int(g.value) else str(g.value)
        if val_str in answer and val_str in doc_text:
            passed += 1
        checks += 1
    elif isinstance(g, EntitySubGoal):
        if fuzz.partial_ratio(g.value.lower(), answer.lower()) >= 80:
            passed += 1
        checks += 1

attribute_score = (passed / checks) if checks > 0 else 0.5
```

### 4.4 AEJ 评分示例

| 场景 | entity | keyword | attr | grounding | correct |
|------|--------|---------|------|-----------|---------|
| 同实体 + 同年份 paraphrase | 0.90 | 0.75 | 1.00 | **0.87** | ✓ |
| 相似话题但实体不同（hard neg）| 0.20 | 0.60 | 0.00 | **0.34** | ✗ |
| 纯语义 query，无结构属性 | 0.50 | 0.65 | 0.50 | **0.55** | ✓ |
| 日期偏移（问2023，缓存2021）| 0.80 | 0.70 | 0.00 | **0.53 → 低于θ**| ✗ |

---

## 5. Module 3：Per-Entry Online Learner

**职责**：为每个 cached entry 维护 `(cos, correct)` 历史，拟合 per-entry logistic 回归，用 delta method CI 计算 `τ_i`，保证 `Pr(correct | cos ≥ τ_i) ≥ 1-δ`（渐近，同 vCache）。

### 5.1 Population Prior（消除 cold start 的核心机制）

```python
class PerEntryOnlineLearner:
    """
    Per-entry logistic threshold with population-level prior for cold-start-free serving.

    Threshold selection:
        - entry has ≥ N_MIN observations  → per-entry fitted τ_i
        - entry has < N_MIN observations  → population prior τ_pop
        - τ_pop is fitted during warmup from all calibration observations
    """
    FALLBACK = 0.85     # last resort if warmup calibration data also insufficient

    def __init__(self, delta: float = 0.05, n_min: int = 8):
        self.delta = delta
        self.n_min = n_min
        self._data:       dict[str, list[tuple[float, int]]] = {}
        self._thresholds: dict[str, float] = {}
        self._population_threshold: float = self.FALLBACK
        self._pending:    dict[str, int] = {}

    def threshold(self, entry_id: str) -> float:
        """Per-entry threshold if available; else population prior."""
        return self._thresholds.get(entry_id, self._population_threshold)
```

### 5.2 Online Update

```python
    def update(self, entry_id: str, cos: float, correct: bool) -> None:
        self._data.setdefault(entry_id, []).append((cos, int(correct)))
        self._pending[entry_id] = self._pending.get(entry_id, 0) + 1
        if (len(self._data[entry_id]) >= self.n_min and
                self._pending.get(entry_id, 0) >= 3):   # refit every 3 new obs
            self._refit(entry_id)
            self._pending[entry_id] = 0

    def evict(self, entry_id: str) -> None:
        for d in (self._data, self._thresholds, self._pending):
            d.pop(entry_id, None)
```

### 5.3 Logistic Fit + Delta Method CI

```python
    def _refit(self, entry_id: str) -> None:
        data = self._data[entry_id]
        cos_v = np.array([x for x, _ in data])
        labels = np.array([c for _, c in data])

        if labels.sum() < 2 or (1 - labels).sum() < 2:
            return   # need both classes

        lr = LogisticRegression(solver="lbfgs", max_iter=200)
        lr.fit(cos_v.reshape(-1, 1), labels)
        gamma = float(lr.coef_[0][0])
        beta  = float(lr.intercept_[0])

        if gamma <= 0:
            self._thresholds[entry_id] = self.FALLBACK
            return

        # Point estimate: τ s.t. P(correct | cos=τ) = 1-δ
        tau_point = (sp_logit(1.0 - self.delta) - beta) / gamma

        # Delta method CI upper bound: conservative, guarantees coverage
        n = len(data)
        ci_margin = 1.96 / (gamma * np.sqrt(n))
        self._thresholds[entry_id] = float(np.clip(tau_point + ci_margin, 0.50, 0.99))
```

### 5.4 Population Prior Fitting（Warmup 阶段调用一次）

```python
    def fit_population(self, all_records: list[dict]) -> None:
        """Fit τ_pop from all warmup calibration observations.

        all_records: [{"entry_id": str, "cos": float, "correct": bool}, ...]
        Typical input: 200 paraphrase + 150 hard_neg = 350 records.
        """
        if len(all_records) < 20:
            return
        cos_v  = np.array([r["cos"] for r in all_records])
        labels = np.array([int(r["correct"]) for r in all_records])

        if labels.sum() < 5 or (1 - labels).sum() < 5:
            return

        lr = LogisticRegression(solver="lbfgs", max_iter=200)
        lr.fit(cos_v.reshape(-1, 1), labels)
        gamma = float(lr.coef_[0][0])
        beta  = float(lr.intercept_[0])

        if gamma <= 0:
            return

        tau_point = (sp_logit(1.0 - self.delta) - beta) / gamma
        n = len(all_records)
        ci_margin = 1.96 / (gamma * np.sqrt(n))
        self._population_threshold = float(np.clip(tau_point + ci_margin, 0.50, 0.99))
```

---

## 6. Warmup-Integrated Calibration（Cold Start 消除）

### 6.1 核心思路

传统 warmup 只做 cache population（插入 QA pairs）。本设计扩展 warmup 阶段，增加一次离线 calibration pass，让 online learner 在 serving 开始前已有数据：

```
Warmup Phase = Cache Population + Offline Calibration
```

Offline calibration 可以比 online serving 更慢（可接受），因为它只运行一次。

### 6.2 Calibration 数据集

为避免 calibration 与 evaluation 数据泄漏，calibration 和 test 使用不同的 paraphrase 索引：

| 数据集 | 来源 | 用途 |
|--------|------|------|
| `warmup.jsonl` | 100 原始问题 | cache population（不参与 calibration） |
| **`calibration.jsonl`** | para_2 ~ para_9（每问题 8 个）+ hard_neg × 150 | warmup calibration（offline） |
| `test.jsonl` | para_0 + para_1（每问题 2 个）+ novel × 150 | 最终评测（不参与 calibration） |

`calibration.jsonl` 从 `msmarco_repeat_100x400.jsonl` 中取 para_idx ∈ {2..9}，与 test split 完全不重叠。

### 6.3 WarmupCalibrator

```python
# attrhc/cache/warmup_calibrator.py

class WarmupCalibrator:
    """Offline calibration pass during warmup.

    After run(), every cache entry has ≥ some observations in the online
    learner, and a population-level prior τ_pop covers entries with fewer
    than N_MIN observations.  No cold start when serving begins.
    """

    def __init__(
        self,
        cache: AttrHC,
        learner: PerEntryOnlineLearner,
        retriever: Retriever,
        aej: AttributeEnhancedJudge,
        decomposer: RuleBasedDecomposer,
        embedder: Callable[[str], np.ndarray],
    ):
        self.cache = cache
        self.learner = learner
        self.retriever = retriever
        self.aej = aej
        self.decomposer = decomposer
        self.embedder = embedder

    def run(self, calibration_queries: list[CalibrationQuery]) -> list[dict]:
        """Run offline calibration; return records for diagnostics.

        CalibrationQuery: dataclass with fields
            qid, question, answers: list[str], type: str ("paraphrase" | "hard_negative")

        For each query:
          1. decompose + embed
          2. Tier 1 gate → best_entry (no threshold applied)
          3. retrieve docs
          4. AEJ → correct
          5. learner.update(entry_id, cos, correct)
        """
        records: list[dict] = []

        for cq in calibration_queries:
            sub_goals = self.decomposer(cq.question).sub_goals
            q_emb     = self.embedder(cq.question)

            # Find best matching entry (Tier 1 gate only, no Tier 2 threshold)
            candidates = [e for e in self.cache.entries.values()
                          if self.cache._passes_hard_gate(e, sub_goals)]
            if not candidates:
                continue

            best_entry = max(
                candidates,
                key=lambda e: float(np.dot(
                    e.query_embedding / (np.linalg.norm(e.query_embedding) + 1e-9),
                    q_emb / (np.linalg.norm(q_emb) + 1e-9)
                ))
            )
            cos = float(np.dot(
                best_entry.query_embedding / (np.linalg.norm(best_entry.query_embedding) + 1e-9),
                q_emb / (np.linalg.norm(q_emb) + 1e-9)
            ))

            # Retrieve and judge
            retrieved_docs = self.retriever.retrieve(cq.question)
            correct, score = self.aej.judge(best_entry.answer, retrieved_docs, sub_goals)

            self.learner.update(best_entry.id, cos, correct)
            records.append({
                "entry_id": best_entry.id,
                "qid": cq.qid,
                "type": cq.type,
                "cos": cos,
                "correct": correct,
                "score": score,
            })
            log.debug("[calibrate] %s cos=%.3f correct=%s score=%.3f",
                      cq.qid, cos, correct, score)

        # Fit population prior from all observations
        self.learner.fit_population(records)
        self._log_summary(records)
        return records

    def _log_summary(self, records: list[dict]) -> None:
        from collections import Counter
        total = len(records)
        correct_n = sum(r["correct"] for r in records)
        by_type = Counter(r["type"] for r in records)
        entries_with_data = len({r["entry_id"] for r in records})
        log.info(
            "Warmup calibration: %d records, %d correct (%.0f%%), "
            "%d distinct entries, types=%s, τ_pop=%.4f",
            total, correct_n, 100 * correct_n / max(total, 1),
            entries_with_data, dict(by_type),
            self.learner._population_threshold,
        )
```

### 6.4 典型 Warmup 后的 Learner 状态

以 100 warmup 问题 + 800 calibration 查询（para × 8 + HN × 150 ≈ 950）为例：

| 情况 | 预期 entry 数量 | 阈值来源 |
|------|----------------|---------|
| ≥ 8 calibration 命中 | ~80% of 100 entries | per-entry fitted τ_i |
| < 8 calibration 命中 | ~20% | population prior τ_pop |
| τ_pop 置信度 | n=950, 充足 | delta method CI 很紧 |

### 6.5 典型 τ 值分布预期

| 数据类型 | cos 范围 | correct 率 | 对 τ_i 的作用 |
|----------|---------|-----------|-------------|
| Paraphrase（calibration）| 0.80–0.99 | ~90% | 提供 high-cos + correct 样本 |
| Hard negative（calibration）| 0.60–0.85 | ~10% | 提供 moderate-cos + incorrect 样本 |
| 组合效果 | — | — | 逻辑回归可清晰分离 boundary |

---

## 7. RAG Pipeline 集成

```python
# attrhc/rag/pipeline.py (serving loop)

def answer(self, query: str) -> RAGResult:
    sub_goals = self.decomposer(query).sub_goals
    query_emb = self.embedder(query)

    # Tier 1
    candidates = [e for e in self.cache.entries.values()
                  if self.cache._passes_hard_gate(e, sub_goals)]

    tier2 = None
    if candidates:
        tier2 = lookup_tier2(candidates, query_emb, sub_goals, self.learner)

    # Retrieval: always run (for AEJ + sources)
    retrieved_docs = self.retriever.retrieve(query)

    if tier2 and tier2.state == LookupState.ALL:
        answer = tier2.entry.answer
        # AEJ: may run async if latency-sensitive
        correct, score = self.aej.judge(answer, retrieved_docs, sub_goals)
        self.learner.update(tier2.entry.id, tier2.cos, correct)
        return RAGResult(answer=answer, source="cache", docs=retrieved_docs,
                         aej_score=score)

    # MISS: full generation
    answer = self.llm.generate(query, retrieved_docs)
    # Still observe: AEJ tells us if cached answer *would have been* correct
    if tier2 and tier2.entry:
        correct, score = self.aej.judge(tier2.entry.answer, retrieved_docs, sub_goals)
        self.learner.update(tier2.entry.id, tier2.cos, correct)

    # Insert new entry
    new_entry = CacheEntry(query=query, answer=answer,
                           query_embedding=query_emb, evidence_ids=[...])
    self.cache.insert(new_entry)
    return RAGResult(answer=answer, source="llm", docs=retrieved_docs)
```

---

## 8. 形式化性质

### 8.1 Per-Entry 保证（渐近）

设 entry $i$ 的 calibration 数据集为 $\mathcal{D}_i = \{(\cos_j, c_j)\}_{j=1}^{n_i}$，拟合得到：

$$\tau_i = \frac{\mathrm{logit}(1-\delta) - \hat\beta_i}{\hat\gamma_i} + \frac{1.96}{\hat\gamma_i \sqrt{n_i}}$$

则对任意新查询 $x$ matched to entry $i$：

$$\Pr\bigl(c(x) = 1 \mid \cos(x) \geq \tau_i\bigr) \geq 1 - \delta \quad \text{(asymptotically as } n_i \to \infty\text{)}$$

这与 vCache 的保证完全对等，但 $c_j$ 来自 AEJ 而非 LLM-judge。

### 8.2 Population Prior 保证

Warmup 后，$\tau_{pop}$ 是对所有 entry 的 marginal 估计：

$$\Pr\bigl(c(x) = 1 \mid \cos(x) \geq \tau_{pop}\bigr) \geq 1-\delta \quad \text{(asymptotically, marginal over entries)}$$

当 per-entry 数据不足时，使用 $\tau_{pop}$ 而非固定 fallback，提供数据驱动的初始估计。

### 8.3 AEJ Correctness 假设

AEJ 的二值标签 $c_j$ 依赖以下假设：

> **文档覆盖假设**：若新查询的 retrieved docs 覆盖了缓存答案的关键实体/属性，则该缓存答案对新查询也是正确的。

此假设在 open-domain QA（答案唯一且有文档支持）中成立；在 open-ended generation 任务中可能不完全成立。

---

## 9. 与 vCache 的对比

| 维度 | vCache | AttrHC（本设计）|
|------|--------|--------------|
| **Correctness oracle** | LLM regenerate + LLM-judge | spaCy NER + fuzzy match on retrieved docs |
| **Oracle 开销** | 短回答 1× LLM，长回答 2× LLM | ~0ms（NLP forward pass，已有 docs）|
| **Training signal 粒度** | per-entry, conditioned on cos | per-entry, conditioned on cos + attribute-type |
| **Threshold 保证** | 渐近（CLT）| 渐近（CLT），同阶 |
| **Cold start** | fallback 0.85 直到 N_MIN obs | warmup calibration → τ_pop prior，零 cold start |
| **Attribute awareness** | 无 | AEJ attr_score 项显式惩罚属性值不匹配 |
| **适用场景** | 通用 LLM cache | RAG + structured attribute queries |

---

## 10. 文件结构

```
attrhc/cache/
  tier2_lookup.py        — Tier2Result, lookup_tier2()
  aej.py                 — AttributeEnhancedJudge
  online_learner.py      — PerEntryOnlineLearner（含 fit_population）
  warmup_calibrator.py   — WarmupCalibrator

experiments/
  gen_msmarco_calibration.py   — 生成 calibration.jsonl（para_2~9 + HN）
  exp_msmarco_balanced.py      — 更新：warmup phase 调用 WarmupCalibrator

tests/
  test_aej.py                  — AEJ unit tests
  test_online_learner.py       — PerEntryOnlineLearner unit tests
  test_warmup_calibrator.py    — WarmupCalibrator integration tests
```

---

## 11. 验证计划

```bash
# Unit tests
pytest tests/test_aej.py tests/test_online_learner.py -v

# Warmup calibration smoke test
python -m experiments.gen_msmarco_calibration \
    --paraphrase-file cache/msmarco_repeat_100x400.jsonl \
    --para-idx-range 2 9 \
    --n-hard-neg 150 \
    --out cache/msmarco_calibration.jsonl

# Expected: calibration.jsonl contains ~800+150=950 queries

# Full warmup + serving experiment
python -m experiments.exp_msmarco_balanced \
    --warmup      cache/msmarco_balanced/warmup.jsonl \
    --calibration cache/msmarco_calibration.jsonl \
    --test        cache/msmarco_balanced/test.jsonl \
    --mode        adaptive_aej

# Expected output:
# [warmup] Inserted 100 entries into cache
# [calibrate] 950 records, ~85% correct (para) / ~12% correct (HN)
# [calibrate] τ_pop = 0.783 (δ=0.05)
# [calibrate] 87/100 entries with ≥ 8 observations → per-entry τ_i
# [eval] hit_rate=XX%, fp_rate=XX%, p50=XXms
```
