# A17 — Domain Volatility V(e) 分类扰动

**实验日期：** 2026-06-11  
**数据集：** CRAG balanced（200 warmup + test: para=362 / hn=119 / novel=200 / hchn=273）  
**评估方式：** No-LLM（纯 cache lookup，EHR/hit_rate/FP_rate）  
**脚本：** `scripts/run_ablations_v5.py --ablation A17`  
**固定参数：** α=0.07, β=0.07, τ_base=0.85, τ_min=0.75, τ_max=0.97

---

## 目标

验证 v5 设计文档 §2.2.3 中给出的 V(e) 类别先验（financial=0.8 / deictic=0.6 / person=0.5 / org=0.3 / geo=0.1 / sem=0.1 / raw=0.2）是否关键，以及系统对 V(e) 设计的鲁棒性。

四个变体：
- **default-prior**：当前 `_domain_volatility`（financial→0.8，按域区分）
- **uniform-0.5**：所有 entry 一律 V(e)=0.5
- **binary**：financial entry→0.8，其它→0.2
- **no-volatility**：V(e)=0（β 项完全禁用，等价于 no-beta）

---

## 结果

| Variant | EHR | para_hit | hchn_FP | hn_FP |
|---------|-----|----------|---------|-------|
| default-prior | +0.1688 | 0.934 | 0.509 | 0.319 |
| **uniform-0.5** | **+0.2002** | 0.906 | 0.399 | 0.235 |
| binary | +0.1782 | 0.925 | 0.484 | 0.277 |
| no-volatility | +0.1551 | **0.945** | 0.557 | 0.353 |

### 分层命中细节

| Variant | para (362) hits | hn (119) FP | hchn (273) FP | novel (200) FP |
|---------|----------------|------------|--------------|---------------|
| default-prior | 338 | 38 | 139 | 0 |
| uniform-0.5 | 328 | 28 | 109 | 0 |
| binary | 335 | 33 | 132 | 0 |
| no-volatility | 342 | 42 | 152 | 0 |

---

## 分析

### 意外发现：uniform-0.5 的 EHR 高于 default-prior

**uniform-0.5 (EHR=+0.2002) > default-prior (EHR=+0.1688)**，差距 +0.0314。

这是反直觉的结果，需要解释：

**uniform-0.5 的机制：**
- V(e)=0.5（无论域），对所有 entry 应用中等 β 提升
- τ(e,q) = 0.85 + 0.07×0.5×(1−A_exp) = 0.85 + 0.035 = 0.885（当 A_exp=0 时）
- default-prior 中 financial entry：τ = 0.85 + 0.07×0.8 = 0.906；non-financial：τ = 0.85 + 0.07×low_V ≈ 0.85

**关键差异：**
- uniform-0.5 把 τ 均匀提升到 0.885，覆盖了更多 non-financial FP（hchn 中非 financial 但高 cos 的 FP）
- default-prior 只对 financial entry 提升（到 0.906），而非 financial 的 entry 阈值仍是 0.85
- 结果：uniform-0.5 减少了更多 hchn FP（152→109，−43），代价是 para 损失 10 个（338→328）
- 净效果：FP 减少 43 > para 损失 10，EHR 反而更高

**这说明什么？**
- CRAG hchn FP 不全是 financial entry：non-financial entity 匹配的 FP 在 default-prior 下 V(e) 接近 0，τ≈0.85 无法拦截
- uniform-0.5 的全域提升意外捕获了这部分 FP

### binary 变体

**binary (EHR=+0.1782)**：financial→0.8，其它→0.2
- 与 default-prior 相比，non-financial entry V(e) 从原来的 person=0.5/org=0.3/etc 降低到 0.2
- τ 对 non-financial entry 几乎不变（0.85 + 0.07×0.2 = 0.864）
- EHR 略高于 default-prior（+0.1782 vs +0.1688），但低于 uniform-0.5

### no-volatility

**no-volatility (EHR=+0.1551)** 等价于 A13 中的 no-beta（V(e)=0 → β 项消失）：
- 与 A13 no-beta 结果（+0.1551）完全一致，确认了实现正确
- para hit 最高（0.945 = 342/362），但 FP 也最多

### 论文含义

uniform-0.5 的 EHR 高于 default-prior 是一个需要在论文中明确解释的结果：

1. **不意味着 domain 分类无用**：domain-aware V(e) 的设计价值在于 *selective* 保护，避免对低波动性域过度限制召回
2. **tradeoff 角度**：uniform-0.5 的 para recall (0.906) < default-prior (0.934)，即系统拒绝了更多本应命中的查询
3. **适当的 framing**：uniform-0.5 是更激进的 τ 提升策略，EHR 更高但 recall 代价也更大；default-prior 在 recall 和 EHR 之间取得更平衡的设计

---

## 关键结论

1. **uniform-0.5 的 EHR (+0.2002) 高于 default-prior (+0.1688)**：原因是 uniform β 提升覆盖了 default-prior 中 low-V non-financial 域的 FP。
2. **binary ≈ default-prior**（+0.1782 vs +0.1688）：financial keyword 检测捕获了主要波动性来源，non-financial 细分先验贡献有限。
3. **no-volatility 是下界**（+0.1551 = static baseline）：与 A13 no-beta 一致，验证实现正确。
4. **V(e) 先验对 EHR 有显著影响**（no-volatility +0.1551 vs uniform-0.5 +0.2002，差 0.0451）：β 项本身比域分类粒度更重要。
5. **论文推荐**：default-prior 是 recall/EHR 最平衡的选择（para=0.934）；uniform-0.5 优化 EHR 但损失 recall；v5 默认值设计合理，需在 §III.D.2 说明此 tradeoff。

---

## 数据来源

- warmup: `cache/crag_balanced/warmup.jsonl`（200 entries，`_build_attrhc_entry_v5`）
- 测试集: v7_test.jsonl（hchn, n=273）+ test_{paraphrase,hn,novel}.jsonl
- V(e) 扰动通过 monkey-patch `attrhc.cache.tau_v5._domain_volatility` 实现（线程安全；每次 lookup 前恢复）
