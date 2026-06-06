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

> **状态：** 本节在每次 ablation 跑完后更新。

### A2 — φ_attr ablation

*待运行。*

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
- 共享 LLM: gpt-4.1-mini via Poe (`--base-url https://api.poe.com/v1`)
