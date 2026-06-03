# AttrHC CRAG Experiment Plan

**数据集：** CRAG Task 1&2 dev v4  
**测试集：** `cache/crag_balanced/test.jsonl`（700 条：paraphrase=400, typed_hard_neg=150, novel=150）  
**Warmup：** `cache/crag_balanced/warmup.jsonl`（200 条）  
**ContentDB：** `cache/crag_enriched_local.pkl`（9703 docs, 646 MB）  
**更新日期：** 2026-06-03

---

## 1. 主实验（Main Experiment）

### 1.1 目标

在 CRAG 三个测试层（paraphrase / typed_hard_neg / novel）上比较 AttrHC 与三条 baseline 的缓存性能。

### 1.2 对比系统

| 系统 | 说明 |
|------|------|
| **Dense RAG（无缓存）** | 每次查询均走 `DenseRetriever.retrieve()`，无缓存命中逻辑，作为 F1 上界参考 |
| **GPTCache** | 纯语义阈值（cosine ≥ 0.85）命中，cache miss 走 Dense RAG |
| **vCache** | HNSW 近邻 + 静态 MLE 阈值（无在线学习），cache miss 走 Dense RAG |
| **AttrHC** | 两层查找（Tier 1 属性硬门控 + Tier 2 PerEntryOnlineLearner）+ warmup 校准 |

> 所有系统共用同一个 ContentDB，baselines 通过 `DenseRetriever`（调用 `search_basic()`）访问，不暴露 typed attribute 字段。

### 1.3 评估指标

| 指标 | 计算方式 | 说明 |
|------|----------|------|
| **EM** | 完全匹配（0/1） | 每个 stratum 分别报告 |
| **F1** | token-level overlap | 每个 stratum 分别报告 |
| **Hit Rate** | 命中次数 / 总查询数 | 按 stratum 分开 |
| **False Positive Rate** | 命中但 AEJ 判错 / 总命中 | 精度代理指标 |
| **Latency（ms/query）** | 均值 ± std | 区分 hit vs miss 延迟 |
| **Cache Utilization** | 最终被命中过的 entry 比例 | 衡量 cache 多样性 |

### 1.4 测试层意义

| Stratum | 期望行为 |
|---------|---------|
| `paraphrase` | 高命中率（语义等价），AttrHC 应与 GPTCache/vCache 相当或更好 |
| `typed_hard_neg` | 低命中率（不同 condition/entity/premise），AttrHC FPR 应显著低于其他系统 |
| `novel` | 接近零命中（不同 question type），所有系统命中率应接近 0 |

### 1.5 运行命令（待实现）

```bash
python -m experiments.exp_crag_main \
    --db     cache/crag_enriched_local.pkl \
    --warmup cache/crag_balanced/warmup.jsonl \
    --test   cache/crag_balanced/test.jsonl \
    --out    cache/results/main \
    --systems dense_rag gptcache vcache attrhc
```

---

## 2. Ablation Studies

以下每项 ablation 均在相同数据集上运行，其他参数保持默认值，仅改变目标组件。

### A1. 语义信号 ω（Skyline 检索侧）

**验证目标：** 语义相关性信号对检索质量的贡献。

| 变体 | 实现方式 | 预期影响 |
|------|----------|---------|
| **A1-full**（基线） | 标准 `ω = plateau_cos(q, doc)` | — |
| **A1-no-ω** | `ω` 置为常数 0.5，仅用 φ_attr + φ_pres 做 Pareto | F1 ↓，命中语义无关文档 |
| **A1-no-plateau** | 取消 score plateau（B=1），使用原始 cosine | Pareto 层数爆炸，precision ↓ |

**关键对比：** A1-full vs A1-no-ω（ω 的贡献）；A1-full vs A1-no-plateau（plateau 离散化的作用）

---

### A2. 属性覆盖信号 φ_attr（Skyline 检索侧）

**验证目标：** Typed attribute 字段是否提升检索多样性与 F1。

| 变体 | 实现方式 | 预期影响 |
|------|----------|---------|
| **A2-full**（基线） | 标准 `φ_attr = type_coverage(doc, sub_goals)` | — |
| **A2-no-attr** | `φ_attr` 置为 0，退化为纯 (ω, φ_pres) Pareto | 时间/数值/实体查询 F1 ↓ |
| **A2-text-only** | entity_embs/geo_embs 全部置空，仅用 entity_names 精确匹配 | GEO/ENTITY phi ↓ |

---

### A3. 术语存在信号 φ_pres（Skyline 检索侧）

**验证目标：** 查询关键词的字面出现是否对 precision 有帮助。

| 变体 | 实现方式 | 预期影响 |
|------|----------|---------|
| **A3-full**（基线） | 标准 `φ_pres = term_presence(doc, query)` | — |
| **A3-no-pres** | `φ_pres` 置为 0，仅 (ω, φ_attr) Pareto | spurious hits ↑，precision ↓ |

---

### A4. 三信号 vs 单信号检索

**验证目标：** Pareto 三信号融合是否优于单维度排序。

| 变体 | 实现方式 | 预期影响 |
|------|----------|---------|
| **A4-three-signal**（基线） | Pareto(ω, φ_attr, φ_pres) | — |
| **A4-ω-only** | 纯余弦 top-k（等价 Dense RAG） | 属性多样性 ↓ |
| **A4-linear** | `score = 0.6·ω + 0.3·φ_attr + 0.1·φ_pres`（加权求和） | Pareto 边界折叠为直线 |

---

### A5. TypedSubmodular Phase 2（贪婪最大覆盖）

**验证目标：** 子模函数贪婪覆盖相对于 Phase 1 candidate pool 直接 top-k 的增益。

| 变体 | 实现方式 | 预期影响 |
|------|----------|---------|
| **A5-full**（基线） | Phase 1 建池 → Phase 2 贪婪覆盖 → Phase 3 D_miss | — |
| **A5-no-phase2** | 跳过 Phase 2，直接取 Phase 1 中 φ 最高的 top-k | 多维覆盖 ↓，aggregation/multi-hop 类型 F1 ↓ |
| **A5-no-phase3** | Phase 2 后不做 D_miss 补全 | 低频属性类型覆盖不足 |
| **A5-dense-only** | 完全跳过 Phase 1/2，仅 Dense fallback | 等价 Dense RAG |

---

### A6. DocumentSkylineCache（FPS 文档选择）

**验证目标：** 基于属性丰富度加权的 Farthest-Point Sampling 相对于随机选择的优越性。

| 变体 | 实现方式 | 预期影响 |
|------|----------|---------|
| **A6-fps**（基线） | 标准 richness-weighted FPS | — |
| **A6-random** | 等大小随机采样文档集 | cache 多样性 ↓，稀有属性类型未被缓存 |
| **A6-no-richness** | 标准 FPS（无 richness 加权，等权重） | 多属性文档未优先，覆盖不均匀 |
| **A6-dense-top** | 取语义 top-k（最高 cosine 的文档） | cache 语义冗余，属性多样性 ↓ |

---

### A7. AEJ（Attribute-Enhanced Judge）

**验证目标：** 零 LLM 的 AEJ 是否足以替代 LLM judge 做 grounding 检验。

| 变体 | 实现方式 | 预期影响 |
|------|----------|---------|
| **A7-aej**（基线） | AEJ (entity + keyword + attribute scoring) | — |
| **A7-llm-judge** | GPT-4o-mini grounding check（oracle 上界） | FPR ↓，latency ↑，cost ↑ |
| **A7-entity-only** | AEJ 仅用 entity_score（w_ent=1, w_kw=0, w_attr=0） | 关键词误判 ↑ |
| **A7-no-aej** | 不做 grounding check，所有命中均接受 | FPR ↑↑，precision ↓↓ |

---

### A8. PerEntryOnlineLearner（自适应阈值）

**验证目标：** 每条 entry 独立学习阈值 vs 固定全局阈值。

| 变体 | 实现方式 | 预期影响 |
|------|----------|---------|
| **A8-adaptive**（基线） | PerEntryOnlineLearner（per-entry logistic + CI） | — |
| **A8-fixed-085** | 固定阈值 τ=0.85（vCache 默认） | 不常见 entry FPR ↑（无个性化） |
| **A8-fixed-090** | 固定阈值 τ=0.90（保守） | recall ↓，typed_hard_neg FPR ↓ |
| **A8-pop-prior** | 仅用群体级 τ_pop，不做 per-entry 更新 | 高频 entry 阈值过松/过严 |

---

### A9. WarmupCalibrator（离线校准）

**验证目标：** warmup 阶段预填充观测是否消除 cold-start FP。

| 变体 | 实现方式 | 预期影响 |
|------|----------|---------|
| **A9-with-warmup**（基线） | WarmupCalibrator 预填 + fit_all_after_warmup | — |
| **A9-no-warmup** | 跳过校准，所有 entry 从 fallback_threshold=0.85 开始 | 前 50 query FPR ↑（cold-start 效应明显） |
| **A9-half-warmup** | 仅用前 100 warmup 题（不用 paraphrase 做 calibration） | τ_pop 估计更粗 |

---

### A10. Pareto 淘汰策略

**验证目标：** Pareto skyline 维护策略相对于 FIFO/LRU 的 cache 质量保持能力。

| 变体 | 实现方式 | 预期影响 |
|------|----------|---------|
| **A10-pareto**（基线） | (r, c, b, e) 四维 Pareto 保留非支配 entries | — |
| **A10-lru** | 最近最少使用淘汰 | 长尾 attribute 类型的 entry 被淘汰 |
| **A10-fifo** | 先入先出 | 新 warmup entries 挤掉高质量旧 entries |
| **A10-linear** | LinearSkylineMaintainer（O(d) 近似） | 速度 ↑，Pareto 精确性 ↓ |

---

### A11. 查询分解：LLM vs 规则

**验证目标：** LLM 分解相对于规则分解的增益。

| 变体 | 实现方式 | 预期影响 |
|------|----------|---------|
| **A11-llm**（基线） | Decomposer（GPT-4o-mini，2-shot ICL） | — |
| **A11-rule** | RuleBasedDecomposer（spaCy + regex） | complex/multi-hop 类型分解准确率 ↓ |
| **A11-semantic-only** | 所有 query 作为单一 SemanticSubGoal，不分解 | 等价于无 typed attribute 系统 |

---

## 3. Parameter Sensitivity Study

所有 sensitivity 实验在 AttrHC 默认配置基础上仅改变目标参数，报告 paraphrase HR / typed_hard_neg FPR / F1 三条曲线。

### P1. 语义阈值 θ_ω（Tier 2 / Skyline 查找）

**默认值：** 0.7

| θ_ω | 范围 | 步长 |
|-----|------|------|
| 测试值 | 0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90 | — |

**预期趋势：** paraphrase HR 单调递减；typed_hard_neg FPR 先降后趋平；存在一个 F1 峰值。

---

### P2. Score Plateau Bins B

**默认值：** 10

| B | 测试值 |
|---|--------|
| | 2, 5, 10, 20, 50, ∞（无 plateau） |

**预期趋势：** B 过小（2）→ Pareto 层数少，diverse 文档难被筛出；B 过大（∞）→ Pareto 层爆炸，precision ↓。

---

### P3. TypedSubmodular coverage_threshold

**默认值：** 0.6

| 参数 | 测试值 |
|------|--------|
| coverage_threshold | 0.2, 0.4, 0.6, 0.7, 0.8, 0.9 |

**预期趋势：** 过低 → D_miss 很少触发，低频属性未被补全；过高 → 频繁触发全库扫描，latency ↑。

---

### P4. Cache Capacity max_capacity

**默认值：** 1000

| max_capacity | 测试值 |
|-------------|--------|
| | 100, 200, 500, 1000, 2000, 5000 |

**预期趋势：** 容量 ↑ → paraphrase HR ↑（更多 entry 可命中）；typed_hard_neg FPR 基本不变；latency ↑（candidate 集更大）。

---

### P5. AEJ grounding_threshold

**默认值：** 0.50

| grounding_threshold | 测试值 |
|--------------------|--------|
| | 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80 |

**预期趋势：** 过低 → FPR ↑（接受噪声命中）；过高 → recall ↓（拒绝好命中）；0.5 附近应有 F1 峰值。

---

### P6. PerEntryOnlineLearner δ（置信水平）

**默认值：** 0.05（95% CI）

| δ | 测试值 |
|---|--------|
| | 0.01, 0.05, 0.10, 0.15, 0.20 |

**预期趋势：** δ ↑（宽 CI）→ τ_i 更保守，recall ↓，FPR ↓；δ ↓（窄 CI）→ τ_i 更激进，recall ↑，FPR ↑。

---

### P7. Recency Decay λ

**默认值：** 1e-4

| λ | 测试值 |
|---|--------|
| | 1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 1e-2 |

**预期趋势：** λ ↑ → 旧 entry 快速失效，cache 以新为主（适合 fast-changing 域）；λ ↓ → 旧 entry 长期存活（适合 static 域）。

---

### P8. DocumentSkylineCache richness_floor

**默认值：** 0

| richness_floor | 测试值 |
|----------------|--------|
| | 0, 1, 2, 3 |

**预期趋势：** floor ↑ → cache 仅保留多属性文档，单属性查询覆盖不足；floor=0 → 无限制，latency 稍高。

---

### P9. AEJ fuzzy 匹配阈值

**默认值：** entity_fuzz=85, keyword_fuzz=80

| 参数 | 测试值 |
|------|--------|
| entity_fuzz_threshold | 70, 75, 80, 85, 90, 95 |
| keyword_fuzz_threshold | 65, 70, 75, 80, 85, 90 |

（两个参数分别单独扫描，另一个保持默认值。）

**预期趋势：** 阈值 ↑ → 严格匹配，FPR ↓，但部分合理命中被拒绝（召回 ↓）。

---

### P10. warmup 题数量（cold-start 影响）

**默认值：** 200

| warmup_n | 测试值 |
|---------|--------|
| | 20, 50, 100, 150, 200 |

**预期趋势：** warmup_n ↓ → τ_pop 估计更粗，前 50 query FPR ↑；warmup_n ↑ → 校准更稳，但需更多标注。

---

## 4. 实验优先级与运行顺序

| 优先级 | 实验 | 工作量 | 关键性 |
|--------|------|--------|--------|
| P0（必做） | 主实验（§1） | 低 | AttrHC vs baselines 核心结论 |
| P0（必做） | A7（AEJ vs 无 AEJ） | 低 | AEJ 是系统正确率的核心 |
| P0（必做） | A8（adaptive vs fixed threshold） | 低 | PerEntryOnlineLearner 贡献 |
| P1 | A4（三信号 vs 单信号） | 低 | 三信号 Pareto 是核心设计 |
| P1 | A9（warmup calibration） | 低 | cold-start 定量分析 |
| P1 | P1（θ_ω 扫描） | 低 | 最关键的单参数 |
| P1 | P4（cache capacity） | 低 | 规模敏感性 |
| P2 | A1~A3（ω/φ_attr/φ_pres 信号） | 中 | 检索信号消融 |
| P2 | A5（TypedSubmodular phases） | 中 | 子模覆盖增益 |
| P2 | A6（FPS vs random） | 中 | cache 文档选择 |
| P2 | A10（Pareto vs LRU/FIFO） | 中 | 淘汰策略 |
| P2 | P2~P3（B, coverage_threshold） | 中 | 检索超参 |
| P3 | A11（LLM vs rule decompose） | 高 | 需 LLM API |
| P3 | P6~P10（δ, λ, richness_floor, fuzzy 阈值, warmup 规模） | 中 | 二阶超参 |

---

## 5. 结果记录格式

每次实验保存一行 JSON 到 `cache/results/results.jsonl`：

```json
{
  "exp_id": "main_attrhc",
  "system": "attrhc",
  "variant": "default",
  "timestamp": "2026-06-03T11:00:00",
  "params": {"sim_threshold": 0.8, "score_plateau_bins": 10, "...": "..."},
  "metrics": {
    "paraphrase":      {"em": 0.0, "f1": 0.0, "hit_rate": 0.0, "fpr": 0.0, "latency_ms": 0.0},
    "typed_hard_neg":  {"em": 0.0, "f1": 0.0, "hit_rate": 0.0, "fpr": 0.0, "latency_ms": 0.0},
    "novel":           {"em": 0.0, "f1": 0.0, "hit_rate": 0.0, "fpr": 0.0, "latency_ms": 0.0},
    "overall":         {"em": 0.0, "f1": 0.0, "hit_rate": 0.0, "fpr": 0.0, "latency_ms": 0.0}
  }
}
```
