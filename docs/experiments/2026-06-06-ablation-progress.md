# CRAG Ablation Studies — Progress Tracker

**启动日期：** 2026-06-06
**基线（v6 gold warmup）：** `results/exp_crag_goldwarmup_v6/`
- 12 configs 全跑完（gold warmup, gpt-4.1-mini）
- `attrhc_static` F1=0.689, `attrhc_adaptive` F1=0.690
- v6 = Skyline φ_attr/φ_pres similarity 修复版

**目标：** 按 `docs/experiments/experiment-plan-crag.md` §1-3 的 P0/P1 优先级，跑 5 个 ablation。

---

## Todo List

| # | 任务 | 变体数 | 跑在哪个 config | 状态 |
|---|------|--------|----------------|------|
| 1 | **A2 — φ_attr ablation** | 3 (full / no-attr / text-only) | attrhc_off（Skyline RAG） | ⏳ pending |
| 2 | **A3 — φ_pres ablation** | 2 (full / no-pres) | attrhc_off | ⏳ pending |
| 3 | **A4 — 三信号 vs 单信号** | 3 (three-signal / ω-only / linear) | attrhc_off | ⏳ pending |
| 4 | **P1 — θ_ω 阈值扫描** | 8 (0.50–0.90) | attrhc_static | ⏳ pending |
| 5 | **A8 — PerEntryOnlineLearner** | 4 (adaptive / fixed-0.85 / fixed-0.90 / pop-prior) | attrhc_* | ⏳ pending |
| 6 | 汇总 + xlsx 报告 | — | — | ⏳ pending |

**实现计划：**
- Step 1: 扩展 `SkylineRetriever` 支持 `phi_attr_mode / phi_pres_mode / score_mode`
- Step 2: 扩展 `AttrHCStaticRunner` 支持 `learner_mode`
- Step 3: 新建 `experiments/exp_crag_ablations.py` 入口
- Step 4: 跑 A2 (nohup, 后台)
- Step 5: 跑 A3 / A4 (可与 A2 复用 runner)
- Step 6: 跑 P1 (8 个阈值)
- Step 7: 跑 A8 (4 个 learner 配置)
- Step 8: 汇总为 `reports/exp_crag_ablations_summary.xlsx`

---

## Ablation 设计

### A1 — ω 语义信号 ablation
**验证目标：** 语义相关性信号 ω 对检索质量的贡献，以及 score plateau 离散化是不是 3-D Pareto 设计的核心机制。

| 变体 | ω 计算 | Pareto 输入 | 预期 |
|------|--------|------------|------|
| `full`（基线） | `raw_omega = (cos(q,doc)+1)/2`，`omega = round(raw*B)/B`，B=10 | (omega_plateau, φ_attr, φ_pres) | 参照系 |
| `no-omega` | `omega = 0.5`（常数）| (0.5, φ_attr, φ_pres) — 2-D Pareto | 强依赖 ω，F1 应跌 ≥5pp |
| `no-plateau` | B=1，无离散化 | (raw_omega, φ_attr, φ_pres) | 等价 A4 omega-only；plateau 关键性验证 |

**比较对象：** `attrhc_off` 的 3 个变体

#### Plateau 机制详解

**Plateau = 把连续 ω 离散化到 B 档**（B=10 → 0.0/0.1/.../1.0 共 11 档），让"差不多"的 doc 在 ω 维度上并列，从而让 φ_attr / φ_pres 维度有机会"出头"决定 Pareto 边界。

代码位置 [attrhc/retrieval/skyline_retriever.py:120](attrhc/retrieval/skyline_retriever.py#L120)：
```python
omega_all = np.round(raw_omega * self.B) / self.B    # for Pareto (allow ties)
```

**为什么需要这个机制**：Pareto 支配要求"所有维度 ≥ + 至少一个严格 >"。如果 ω 太精细（每个 doc 独立值），3-D Pareto 退化为 1-D 排序，typed-attr 信号白做。

**直观示例**：
```
Without plateau (B=∞):
  doc A: omega=0.91, phi_attr=0.0, phi_pres=1.0
  doc B: omega=0.89, phi_attr=1.0, phi_pres=0.0
  → A 在 omega 严格 > B → A 支配 B → B 被淘汰
  → 但 B 才是真正"typed-attribute 命中"的文档！

With plateau (B=10):
  doc A 和 B 都 round 到 0.9 → omega 维度并列
  → A 在 pres 上 > B，B 在 phi_attr 上 > A
  → 互不支配，两个都进 Pareto 边界 ✓
```

**A1-no-plateau 在测什么**：B=1 = 不离散化，每个 doc 唯一 ω → 3-D Pareto 退化为 1-D 排序（基本等价 omega-only）。如果 A1-no-plateau F1 ≈ A4-omega-only → plateau 是 3-D 设计能不能 work 的关键开关；如果 ≈ A1-full → plateau 没用。

**已知限制**：
- A1-no-omega 下 semantic pre-filter 失效（所有 doc ω 一样），N_pre=40 是稳定排序前 40，**结果不稳健**
- skyline size 期望：A1-full 4-8 / A1-no-plateau 10-20（边界爆炸）/ A1-no-omega 8-15

### A2 — φ_attr ablation
**验证目标：** typed attribute 字段是否提升检索多样性与 F1。

| 变体 | 实现方式 | 评估指标 |
|------|----------|----------|
| `full`（基线） | `φ_attr = typed-cosine (entity/geo) + range-overlap (time) + ±5% (numeric)` | F1 / HN F1 / hit |
| `no-attr` | `φ_attr = 0`，纯 (ω, φ_pres) Pareto | 期望：time/numeric/geo F1 ↓ |
| `text-only` | entity/geo 用 substring 匹配 (entity_names / geo_names)，无 embedding | GEO/ENTITY phi ↓ |

**比较对象：** `attrhc_off` 的 3 个变体

### A3 — φ_pres ablation
**验证目标：** 查询关键词的字面出现是否对 precision 有帮助。

| 变体 | 实现方式 | 评估指标 |
|------|----------|----------|
| `full`（基线） | typed terms substring + SemanticSubGoal 软 cosine | F1 / precision / HN F1 |
| `no-pres` | `φ_pres = 0`，仅 (ω, φ_attr) Pareto | 期望：spurious hits ↑，precision ↓ |

**比较对象：** `attrhc_off` 的 2 个变体

### A4 — 三信号 vs 单信号
**验证目标：** Pareto 三信号融合是否优于单维度排序。

| 变体 | 实现方式 | 评估指标 |
|------|----------|----------|
| `three-signal`（基线） | Pareto(ω, φ_attr, φ_pres) | F1 / diversity |
| `omega-only` | 纯余弦 top-k (top N_pre = top_k, no Pareto) | 属性多样性 ↓ |
| `linear` | `score = 0.6·ω + 0.3·φ_attr + 0.1·φ_pres` | Pareto 边界折叠为直线 |

**比较对象：** `attrhc_off` 的 3 个变体

### P1 — θ_ω 阈值扫描
**验证目标：** 缓存 lookup cosine 阈值对 recall/precision 的影响。

| θ_ω | 0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85 (default), 0.90 |

**比较对象：** `attrhc_static` 的 8 个变体（同 cache, 不同 threshold）

### A8 — PerEntryOnlineLearner
**验证目标：** 每条 entry 独立学习阈值 vs 固定全局阈值。

| 变体 | 实现方式 | 评估指标 |
|------|----------|----------|
| `adaptive`（基线） | PerEntryOnlineLearner (per-entry logistic + CI) | hn_FP / F1 |
| `fixed-0.85` | 固定 τ=0.85 | 不常见 entry FPR ↑ |
| `fixed-0.90` | 固定 τ=0.90 | recall ↓, hn_FP ↓ |
| `pop-prior` | 仅用群体级 τ_pop，不做 per-entry 更新 | 高频 entry 阈值不准 |

**比较对象：** `attrhc_*` 的 4 个变体

---

## 运行结果

> **状态：** ✅ **20/20 全部完成**。汇总见 `reports/exp_crag_ablations_summary.xlsx` 和 `reports/ablations_summary.md`。

### 关键结论（按 ablation）

**A2 — φ_attr:**
- full > no-attr 0.8pp (主要在 novel stratum -3.3pp) → typed-attr 对 multi-attribute 检索有关键边际贡献
- "full" 路径有 8.7% shape-mismatch 失败（预存在 bug）

**A3 — φ_pres:**
- full > no-pres 仅 0.2pp → φ_pres 在该数据集上是次要信号

**A4 — Score mode:**
- three-signal ≈ omega-only (差 0.04pp) → 3-D Pareto 在 F1 上没有产生显著收益（意外！）
- linear -1.2pp → 验证 Pareto ≠ 加权求和的设计动机

**P1 — θ_ω 阈值扫描:**
- F1 峰值在 0.80 (0.6872)，0.85 默认 0.6848（差 0.24pp 在 noise 内）
- 0.50 太松 (FP 39.9%)，0.90 太严 (recall 跌 41%)

**A8 — PerEntryOnlineLearner:**
- adaptive ≈ fixed-0.85 (0.686 vs 0.687) → 在 gold warmup 下 per-entry learning 无明显优势
- pop-prior 最差 (0.578, τ_pop=0.95 过于保守)
- adaptive 真正价值在 noisy LLM warmup 场景

### 已知问题

- ✅ **SkylineRetriever shape-mismatch bug** (A2/full 等使用 embedding 路径的变体 8.7% 失败) — **已于 2026-06-06 修复**：在 `_entity_match` / `_geo_match` 加 `if sg_n.shape != e_n.shape: continue` 防御（与 `_phi_pres_vector` L433 一致）。回归测试见 `tests/test_geo_shape_mismatch.py`。
- **A4 linear 实际是 top-40-ω 子集上**，不是全集
- **A8 pop-prior 校准数据全是 self-match + 大量 cos<0.5 负例**，导致 τ_pop=0.95 过于保守

### 后续

1. ✅ 修 SkylineRetriever shape-mismatch bug（已修复，待重跑 ablation 验证 F1 提升）
2. 改进 A8 pop-prior 校准数据（排除 self-match，加入 paraphrase 配对）
3. 进一步 ablation: A1 (signal ω), A5 (submodular phases), A6 (FPS vs random), A7 (AEJ), A9 (warmup calibration), A10 (Pareto vs LRU), A11 (LLM vs rule decompose)

### 详细结果

详见 `reports/ablations_summary.md` 和 `reports/exp_crag_ablations_summary.xlsx`（5 个 ablation sheet + 1 个 README + 1 个 All runs）。

**Code review 修复（2026-06-06）：**
- ✅ C1: A8 pop-prior 加 warmup calibration — smoke test 验证 `τ_pop=0.9504` (非 fallback 0.85)
- ✅ I1: 启动时清空 `<config>_per_query.jsonl`
- ✅ I4: OpenAI `seed=` 已加入 LLM API call
- ✅ LLMConfig 加 `seed` 字段，`build_llm` 传递到 OpenAICompat
- ✅ 删除了 `exp_crag_ablations.py` 中的死代码 (`_CRAG_STRATA`, `parse_main_args` 别名)
- ✅ 已知局限: A4 linear 在 top-40-ω pre-filter 子集上做，不在全集 — 文档记录
- ✅ **Shape-mismatch bug 修复（2026-06-06）**：在 `_entity_match` / `_geo_match` 加防御性 `if sg_n.shape != e_n.shape: continue`，与 `_phi_pres_vector` L433-434 对齐。回归测试 `tests/test_geo_shape_mismatch.py`（6/6 通过），smoke test 验证 5/5 含 GeoSubGoal 的真实 query 不再抛 ValueError
- ✅ 已知局限: A8 pop-prior 与 adaptive 在低 paraphrase-cos 0.50 上有 1-2% 差异，**比** fixed-0.85 显著更严

### A3 — φ_pres ablation

*待运行。*

### A4 — 三信号 vs 单信号

*待运行。*

### P1 — θ_ω 阈值扫描

*待运行。*

### A8 — PerEntryOnlineLearner

*待运行。*

---

## 输出文件

| 类型 | 路径 |
|------|------|
| Raw per-query | `results/exp_crag_ablation_<A2/A3/A4/P1/A8>_<variant>/<config>_per_query.jsonl` |
| Summary | `results/exp_crag_ablation_<...>_<variant>/summary.json` |
| Log | `logs/exp_crag_ablation_<...>_<variant>.log` |
| 汇总 xlsx | `reports/exp_crag_ablations_summary.xlsx` |

---

## 备注

- 所有 ablation 共享 v6 gold warmup (`cache/crag_warmup_gold.jsonl`, 200 entries)
- 共享 v6 ContentDB (`cache/crag_enriched_local.pkl`, 9703 docs)
- 共享阈值参数：除 P1 外都用 `cosine_threshold=0.85` (P1 扫描)
- 共享 LLM: gpt-4.1-mini via OpenAI (`--base-url https://api.openai.com/v1`)
  - 2026-06-06 更新: env 中 `OPENAI_API_KEY` 改为真实 OpenAI key
  - **不再使用 Poe API** (上一次 v6 用 `sk-poe-...`，现在换成 `sk-proj-...`)
  - 复现 v6 数字需使用相同的 key+base URL；本批次 ablation 都用 OpenAI
- **LLM seed:** `seed=args.seed` (默认 42) 通过 OpenAI API 的 `seed=` 参数传递（最佳努力可复现）
- **Code review (2026-06-06):** 修复了 1 critical + 4 important issue
  - C1: A8 pop-prior 模式会退化为 fixed-0.85 → 已加 warmup calibration
  - I1: checkpoint 在 ablation 重跑时可能误用 → 每个 ablation 启动时清空 per_query.jsonl
  - I4: OpenAI `seed=` 缺失 → 已加入 (见上)
  - I2/I3: minor + 文档问题，已在脚本里说明
