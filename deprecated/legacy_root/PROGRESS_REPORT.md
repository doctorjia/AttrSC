# AttrHC — Weekly Progress Report

**Date:** 2026-05-17  
**Branch:** `main`  
**Status:** 实验运行中，核心架构重写完成

---

## 1. 背景：AttrHC 是什么

AttrHC（Attribute-Hierarchical Cache）是一个语义 RAG 缓存系统。核心思路：将 LLM 生成的答案连同其结构化属性（实体、时间、数值、地理、类别）一起缓存，后续相似查询直接复用缓存答案，减少 LLM 调用次数，同时降低延迟。

缓存中同时存活的条目由一个 **skyline 维护器** 控制：它定期淘汰"被主导"的条目，使有限容量内只保留信息价值最高的代表性条目。

---

## 2. 早期设计：全属性 Skyline

最初版本直接将所有属性维度（每个 EntitySubGoal、TimeSubGoal 等的 embedding）拼接成一个高维向量参与 Pareto-skyline 比较。

**问题：**
- 维度灾难：属性数量不固定，不同条目的向量长度不一致，无法直接做多维 Pareto 比较
- 语义混淆：实体名称 embedding（768d）与时间编码（6d）、数值编码（8d）处于完全不同的空间，拼接无意义
- 无法表达"在多跳查询中，哪个维度更重要"

---

## 3. 第一次收敛：4 维 Pareto 设计

为解决维度不一致问题，将多属性压缩为 **4 个标量维度**，构成固定长度的 `task_phi` 向量：

```
task_phi = [c_eff, b, e, diversity]
```

| 维度 | 含义 | 计算方式 |
|------|------|----------|
| `c_eff` | 有效置信度 | `confidence × (0.5·centrality + 0.5·freq)` |
| `b` | 属性广度 | `hit_count / hit_norm` (归一化命中率) |
| `e` | 证据覆盖 | `n_evidence / evidence_norm` |
| `diversity` | 属性多样性 | 已覆盖属性类型的 Shannon 熵 |

Pareto skyline 保留在这 4 个维度上"不被任何其他条目完全主导"的条目。

### 3.1 Pareto 设计的核心缺陷

**缺陷 1：`c_eff` 依赖手调超参**

`centrality`（查询嵌入与中心向量的余弦相似度）和 `freq`（归一化频率）的 0.5 加权是拍脑袋决定的。当查询分布偏斜时，这个权重失效，且无法自适应调整。

**缺陷 2：`diversity` 熵在 CRAG 上接近常数**

CRAG 的查询以实体类型为主（90% 以上含 EntitySubGoal），熵值集中在一个很小的范围内。熵作为维度几乎不提供区分信息，退化为常数偏置，使 skyline 实质上在 3 维空间工作。

**缺陷 3：Pareto 语义与淘汰目标不匹配**

Pareto 淘汰"被主导"的条目，但"被主导"并不等于"不值得保留"。一个旧的、被频繁命中的条目在 recency 维度上可能被新条目主导，但它实际上是高价值的。Pareto 设计将 recency 作为主动淘汰维度，会主动淘汰有历史价值的条目。

**缺陷 4：is_extreme() 是 O(n·d)**

每次 insert 都要扫描全部 n 个现存条目，判断新条目是否进入 skyline，随 cache 增大线性增慢。

### 3.2 实验数据（旧设计基线，CRAG n=100）

```
Cache OFF:   F1=0.222, EM=0.02, hit_rate=0%,  P50=15.2s
Pareto ON:   F1=0.192, EM=0.01, hit_rate=33%, P50=15.1s
```

缓存命中后 F1 反而下降 3pp，说明 Pareto 服务的缓存答案质量低于重新生成。

---

## 4. 新设计：科学化 4 维 Linear Skyline

本次重写（2026-05-17）对 `task_phi` 的每个维度都进行了理论重构，总结为 5 个科学贡献（C1–C5）+ 1 个消融变体（Ablation-A）。

### 4.1 C1：τ_conf — 无超参的 Product-of-Experts 置信度

**替换**：手调 `c_eff = c × (0.5·centrality + 0.5·freq)`

**新公式：**
```python
s_q = cosine_to_01(query_emb, query_centroid)    # 查询嵌入与全局中心的相似度
s_a = cosine_to_01(answer_emb, answer_centroid)  # 答案嵌入与全局中心的相似度
s_k = cosine_to_01(kw_mean, kw_centroid)         # 关键词嵌入均值与全局关键词中心

geo_mean = (max(s_q,ε) · max(s_a,ε) · max(s_k,ε))^(1/3)
τ_conf = c × (0.5 + geo_mean × 0.5)
```

**为什么用几何均值**：AND-gate 语义——三个信号中任意一个弱（如无答案嵌入），τ_conf 显著下降。算术均值则会被强信号掩盖弱信号。

**为什么用 (0.5 + geo_mean × 0.5)**：无 centroid 时 fallback 到 0.5（中性先验），避免新条目 τ_conf 崩塌到 0 被立即淘汰。

### 4.2 C2：α_attr — 属性类型分布亲和度

**替换**：`diversity`（Shannon 熵标量）

**新公式：**
```python
coverage_vec = normalize([entity_count, time_count, numeric_count, geo_count, category_count])
α_attr = cosine(coverage_vec, global_attr_dist)  ∈ [0, 1]
```

- α_attr = 1：该条目的属性分布与全局查询分布完全匹配（高通用性代表）
- α_attr = 0：稀有专家（如纯地理查询），覆盖冷门需求

与熵不同，α_attr 是相对度量，能区分"稀有但有价值"和"平凡无价值"。

### 4.3 C3：命中加权的 Recency 衰减

**新公式：**
```python
r = exp(-λ · age / (1 + log(1 + hit_count)))
```

- `hit_count=0`：正常衰减（LRU 语义）
- `hit_count=10`：衰减速度降低约 3×（被频繁使用的条目寿命延长）

**关键变化**：recency **不进入** `task_phi` 维度，只作为淘汰时的外部过滤器。Skyline 维护负责保留"最有价值的代表"，而非"最新鲜的条目"。

### 4.4 C4：BoundaryTracker — O(d) 增量极值检测

**替换**：`is_new_extreme()` 中的 O(n·d) 全表扫描

**数据结构：**
```python
BoundaryTracker:
    _min_vals[d], _max_vals[d]   # 每个维度的当前极值
    _min_ids[d],  _max_ids[d]    # 极值对应的 entry_id
```

- `is_extreme(phi)` → O(d)：检查新向量是否在任意维度超越现有极值
- `update(id, phi)` → O(d)：新条目进入时更新
- `remove(id, phi)` → O(d) 均摊：极值被移除时，只在该维度触发 O(n) 重建

### 4.5 C5：异步 Write-back

```python
# pipeline.run() 返回后，write-back 提交给 ThreadPoolExecutor
self._executor.submit(self._write_back, query, decomp, answer, evidence_ids, overall)
```

将 embedding 编码 + 缓存插入从查询响应路径解耦，P50 延迟理论上可降低 10–30%（取决于 embedding 模型速度）。

### 4.6 Ablation-A：WelfordVarianceTracker 方差自适应 τ_conf

额外实现了基于 Welford 在线算法的方差追踪器，将三个信号（s_q, s_a, s_k）的历史方差作为权重：

```python
weights = variance / sum(variance)
τ_conf_var = c × (0.5 + Σᵢ wᵢ·sᵢ × 0.5)
```

当某个信号方差极小（趋于常数）时，自动降低该信号的权重，与几何均值形成对照消融。

---

## 5. 工程实现进度

### 5.1 已完成的变更

| 文件 | 状态 | 主要变更 |
|------|------|----------|
| `attrhc/cache/entry.py` | ✅ 完成 | `answer_embedding` 字段；`semantic_signals()`；`_attr_dist()`；命中加权 `recency()`；新 `task_phi()` |
| `attrhc/cache/attrhc.py` | ✅ 完成 | answer/kw/attr_dist 三个 centroid 追踪；`min_serve_confidence` 过滤；BoundaryTracker 集成；线程锁 |
| `attrhc/cache/skyline/linear.py` | ✅ 完成 | `BoundaryTracker`；`WelfordVarianceTracker`；`LinearSkylineMaintainer` 重写 |
| `attrhc/cache/skyline/__init__.py` | ✅ 完成 | 导出新类 |
| `attrhc/config.py` | ✅ 完成 | `skyline_fusion`, `min_serve_confidence`, `async_write_back` |
| `attrhc/rag/pipeline.py` | ✅ 完成 | `ThreadPoolExecutor` 异步 write-back；`answer_embedding` 编码 |
| `experiments/common.py` | ✅ 完成 | 新配置项透传 |
| `experiments/exp1_e2e.py` | ✅ 完成 | 新增 `--skyline-mode` 参数 |
| `experiments/exp_ablation_skyline.py` | ✅ 完成 | 消融实验脚本（4个变体） |
| `tests/test_skyline_redesign.py` | ✅ 完成 | 30+ 个新测试 |
| `tests/test_linear_skyline.py` | ✅ 更新 | 适配新 τ_conf 语义 |

### 5.2 测试状态

```
90 passed, 2 pre-existing failures (pydantic 兼容性，与本次重写无关)
```

### 5.3 已知 Bug（本次修复）

**kw embedding 维度混淆**：`TimeEncoder`（6d）、`NumericEncoder`（8d）与文本编码器（768d）输出维度不一致，`np.stack` 崩溃。  
**修复**：`kw_parts` 过滤条件改为 `ndim==1 and size>=64`，只取文本空间 embedding 参与关键词中心计算。

---

## 6. 实验结果

### 6.1 CRAG 对比（n=200，50 warmup，warmup_split=0.0）

| 指标 | Cache OFF | Pareto (旧) | **Linear (新)** |
|------|-----------|-------------|-----------------|
| n | 100 | 100 | **200** |
| F1 | 0.222 | 0.192 | **0.162** |
| EM | 0.02 | 0.01 | **0.00** |
| Cache hit rate | 0% | 33% | **45.5%** |
| Final cache size | — | — | 45 |
| P50 latency | 15.2s | 15.1s | **14.7s** |
| Lookup P50 | 0.02ms | 1.0ms | **1.74ms** |

**Window 趋势（Linear）：**

```
[0–49]:    F1=0.191, hit_rate=26%
[50–99]:   F1=0.158, hit_rate=42%
[100–149]: F1=0.139, hit_rate=56%
[150–199]: F1=0.161, hit_rate=58%
```

**解读**：命中率增高反而拉低 F1，主要原因：

1. **`warmup_split=0.0` 污染**：相同 200 条用于 warmup 和 test，缓存错误答案被重复服务
2. **CRAG 时效性问题**：大量时效性强的题目（"今天道琼斯表现最好的公司"），缓存答案天然过期
3. **cache_partial 占主导**（86/200=43%）：部分命中时向 LLM 注入错误属性子答案
4. **Linear skyline 精度低于 Pareto**：保留更多边界条目 = 更多 false positive 语义匹配

### 6.2 HotpotQA 对比（进行中）

| 指标 | Cache OFF | Pareto (进行中) | Linear (进行中) |
|------|-----------|-----------------|-----------------|
| n | 200 | 200 (运行中) | 200 (运行中) |
| F1 | **0.135** | — | — |
| EM | 0.00 | — | — |
| Cache hit rate | 0% | — | — |
| P50 latency | 25.8s | — | — |

HotpotQA 是多跳推理数据集，每个查询需要更多 decomposition 步骤，答案更稳定（不依赖时效性），预计能更清晰地观察缓存精度的效果。**预计 1 小时内出结果。**

---

## 7. 下一步计划

### 优先级高（修复已知偏差）

- [ ] **公平对比实验**：使用 `--warmup-split 0.3`，将 warmup 语料和 test 语料完全分开，消除缓存污染
- [ ] **`min_serve_confidence` 调优**：设置 0.5–0.7 的 floor，减少低质量命中

### 优先级中（架构完善）

- [ ] **分离 retention vs serving 策略**：Linear skyline 保留边界条目的判定宽松（任意维度极值即保留），但 serve 的门槛应更严格（需要全局 τ_conf 分位数过滤）
- [ ] **τ_conf 冷启动**：centroid 未收敛的前 N 条插入期间，降低新条目的 serve 优先级

### 优先级低（消融研究）

- [ ] 运行 `exp_ablation_skyline.py`：4 个变体（geometric / variance_adaptive / c_eff_baseline / no_alpha_attr）完整对比
- [ ] 在 PopQA、TimeQA 上扩展实验（PopQA 答案稳定，适合验证命中率收益）

---

## 8. 关键代码位置

```
attrhc/cache/entry.py:88      # semantic_signals() — 三信号余弦相似度
attrhc/cache/entry.py:195     # task_phi() — 4维向量：[τ_conf, b, e, α_attr]
attrhc/cache/skyline/linear.py:1  # BoundaryTracker, WelfordVarianceTracker
attrhc/cache/attrhc.py:145    # insert() — centroid 更新 + BoundaryTracker 维护
attrhc/rag/pipeline.py:350    # _write_back() + async executor
experiments/exp_ablation_skyline.py  # 消融实验入口
```
