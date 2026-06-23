# Baseline Cosine-Threshold Sweep on CRAG — GPTCache & vCache vs. AttrSC

**创建日期：** 2026-06-07
**状态：** 📋 Planned (future work) — 数据不立刻跑，等论文 figure 3 反馈后再决定执行
**关联论文：** `~/Downloads/AttrHC_Draft/` (ICDE 2027 submission)
**关联现有结果：**
- `results/exp_crag_ablation_P1-{0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90}` （已有 AttrSC-static 在 CRAG 8 个 θ_ω 的实测）
- `docs/motivation.md` （已有 GPTCache 在 HotpotQA / PopQA 7 个 τ 的实测）

---

## 1. Motivation

论文当前的论证链有一处 dataset 不对齐的 gap：

- **§II.C "Empirical Motivation"** 用 GPTCache 在 **HotpotQA + PopQA** 上的 threshold sweep 证明 "pure cosine cache 没有 safe operating point"（F1 从 0.989 暴跌到 0.168）。已经画成 `Fig. 1`。
- **§IV.D.P1 sensitivity** 用 **AttrSC-static 在 CRAG** 上的 8 个 θ_ω 实测画成 `Fig. 4`，说明 AttrSC 对 threshold 选择 robust（F1 振幅只有 9 pp）。

两张图**不在同一个 dataset 上**——reviewer 可能合理质疑：

> "你 motivation 用 HotpotQA / PopQA，主实验用 CRAG。如果在 CRAG 上跑 GPTCache 的 threshold sweep，F1 振幅会不会其实也很小？那 motivation 是不是不成立？"

本实验就是为了堵住这个 gap：**在 CRAG balanced split 上，对每一个与 P1 sensitivity 完全对齐的 θ_ω 值，跑 GPTCache 和 vCache，得到 baseline 在 CRAG 上的 F1 / Hit / FP 振幅曲线**。

### 1.1 Hypothesis

| 假设 | 预期 |
|------|------|
| **H1** | GPTCache 在 CRAG 上 F1 振幅 > 30 pp（远大于 AttrSC 的 9 pp），证明 Tier 1 hard gate (C1) 在 CRAG 上同样关键 |
| **H2** | vCache 振幅介于 GPTCache 与 AttrSC 之间 — 它有 HNSW + MLE threshold 但仍无 typed gating |
| **H3** | 在 θ_ω = 0.60 处，GPTCache 的 FP 率 > 60%，HN F1 < 0.10（与 PopQA 类似的 "noise" mode） |

若 H1 成立，论文的 motivation 在 CRAG 上也得到了直接验证；若 H1 不成立（即 GPTCache 在 CRAG 上 F1 也很 robust），则需要修订 motivation 框架，承认 "CRAG 的难度分布比 PopQA 温和"。

---

## 2. Experiment Design

### 2.1 Systems × Thresholds

| 维度 | Levels | 数量 |
|------|--------|------|
| **System** | `gptcache_on`, `vcache_static` | 2 |
| **θ_ω** | 0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90 | 8 |
| **总 runs** | 2 × 8 | **16** |

θ_ω 取值与已完成的 P1 sensitivity（AttrSC-static）**完全对齐**，便于直接画在同一张图上。

### 2.2 Common Setup（与 P1 sensitivity 对齐）

- **Split**：CRAG balanced，700 test queries
  - paraphrase: 400
  - typed_hard_neg: 150
  - novel: 150
- **Warmup**：200 gold-injected entries（与 P1 对齐）
- **ContentDB**：同 `results/exp_crag_ablation_P1-0.85` 用的 enriched CRAG dev v4 split
- **Encoder**：`sentence-transformers/all-mpnet-base-v2`（与 GPTCache 默认 `paraphrase-albert-onnx` **不同**——需文中明确：baseline 在 CRAG 上也用同一 encoder，确保 *encoder 不是混淆变量*）
- **Eviction**：FIFO（GPTCache 原 default），capacity = 2000
- **Generator**：DeepSeek v3，temperature 0.1，max_tokens 150（与 P1 对齐）
- **Seed**：42
- **AEJ**：关闭（baseline 不用 AEJ；hit 即 commit，与 GPTCache / vCache 原 default 一致）

### 2.3 Metrics（与 P1 完全对齐）

- F1 (overall, macro-averaged across all 700)
- Hit rate
- FP rate (per AEJ-oracle judgement, 仅 reporting；不影响 baseline 决策)
- Para F1
- HN F1
- Novel F1
- p50 latency (ms)

---

## 3. Implementation

### 3.1 Code Changes

#### 3.1.1 `experiments/exp_crag_ablations.py`

新增 ablation IDs `BL-GPTCACHE` 和 `BL-VCACHE`，复用现有 8 个 P1 threshold variant 命名：

```python
# 新增 ablation 分支
elif args.ablation in ("BL-GPTCACHE", "BL-VCACHE"):
    threshold = float(args.variant)
    if args.ablation == "BL-GPTCACHE":
        system = build_gptcache(threshold=threshold, capacity=2000, encoder=ENCODER_MPNET)
    else:  # BL-VCACHE
        system = build_vcache_static(threshold=threshold, capacity=2000, encoder=ENCODER_MPNET)
    # 共用 main runner，eval pipeline 与 attrhc_static 一致
    run_e2e(system, split="crag_balanced", out=args.out)
```

#### 3.1.2 Encoder unification

GPTCache 原默认 `paraphrase-albert-onnx`（768d，但训练目标偏弱）。为公平对比，本实验**强制 GPTCache 使用与 AttrSC 同一 encoder (`mpnet-base-v2`)**。

需在 `experiments/gptcache_wrapper.py` 暴露 `--encoder` 参数：

```python
# experiments/gptcache_wrapper.py
class GPTCacheWrapper:
    def __init__(self, ..., encoder_model: str = "paraphrase-albert-onnx", ...):
        # 现已支持，无需新代码，只需在 exp_crag_ablations.py 传入
        ...
```

`baselines/vcache/*.py` 已支持自定义 encoder，无改动。

### 3.2 Entry Commands

```bash
# GPTCache sweep (8 runs)
for t in 0.50 0.60 0.65 0.70 0.75 0.80 0.85 0.90; do
  python -m experiments.exp_crag_ablations \
    --ablation BL-GPTCACHE --variant $t --seed 42 \
    --out results/exp_crag_baseline_gptcache-$t
done

# vCache sweep (8 runs)
for t in 0.50 0.60 0.65 0.70 0.75 0.80 0.85 0.90; do
  python -m experiments.exp_crag_ablations \
    --ablation BL-VCACHE --variant $t --seed 42 \
    --out results/exp_crag_baseline_vcache-$t
done
```

或合并成单条 batch：

```bash
bash run_baseline_crag_sweep.sh  # 16 runs in sequence
```

### 3.3 Expected Runtime

- 单个 run：~15 min on RTX 5090（与 P1 sensitivity 单 run 相当）
- 总计：16 runs × 15 min = **~4 hours wall time**
- 可并行：若起 2 个 worker 并发跑 GPTCache + vCache，~2 hours

---

## 4. Output and Paper Integration

### 4.1 Result Aggregation

将 16 个 run 的 `summary.json` 聚合成单一 sheet：

```bash
python reports/build_baseline_crag_sweep.py \
  --in-glob 'results/exp_crag_baseline_*' \
  --out reports/baseline_crag_sweep.csv
```

`reports/baseline_crag_sweep.csv` schema：

| system | theta | F1 | Hit | FP | Para_F1 | HN_F1 | Novel_F1 | p50_ms |
|--------|-------|-----|-----|-----|---------|-------|----------|--------|

### 4.2 Paper Figure Update

把 baseline 数据**直接加进 Figure 4 (`fig:sens:P1`)** 作为对比线，让 reviewer 在同一张图里看到：

- 🔵 AttrSC overall F1（现有）— 9 pp 振幅平缓 arch
- 🟠 GPTCache overall F1（新）— 预期 > 30 pp 振幅
- 🟣 vCache overall F1（新）— 预期介于两者之间

Caption 改成：
> "Three systems share the same CRAG balanced split. AttrSC's typed hard gate (C1) absorbs the F1 swing that pure-semantic baselines suffer."

如果数据支持 H1，论文 §IV.D 加一段 "**Threshold robustness**" 强调这一点。

### 4.3 Backup Plan

若 H1 **不成立**（GPTCache 在 CRAG 上 F1 振幅也很小）：
1. 不更新 Fig 4，保持现状
2. 在 §II.C motivation paragraph 加 caveat：CRAG 难度比 PopQA 温和，C1 在 CRAG 上的增益主要体现在 FP rate（40 pp 振幅）而非 F1 振幅
3. 写一段 limitation：motivation 数据来自 HotpotQA/PopQA，CRAG 上 baseline 同样面对 FP 问题，但 F1 受 oracle fallback 保护

---

## 5. Risks & Open Questions

| 风险 | 影响 | 缓解 |
|------|------|------|
| GPTCache 在 CRAG 上 F1 振幅小（H1 fail） | motivation 在 CRAG 上不强 | 见 §4.3 Backup Plan |
| vCache MLE threshold 与外部 θ_ω 参数冲突 | 不能直接 sweep | 用 `vcache_static` 模式（人工设 threshold），不用 MLE auto-tune |
| 16 runs 实验运行时数据 drift / OOM | 部分 run 失败 | 每个 run 写独立 out dir + checkpoint；失败的 run 单独 retry |
| CRAG ContentDB 与 baseline encoder 不匹配 | retrieval 质量退化 | 使用 `attrhc/data/contentdb.py` 的 `search_basic()` API，剥离 attribute fields |

---

## 6. Status Log

- 2026-06-07: Plan created. Awaiting decision to execute based on Fig 4 reviewer feedback.
- (执行后填写)
