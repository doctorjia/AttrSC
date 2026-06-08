# v6-v2 数据生成 — Attribute-Constrained Design

> **Spec date:** 2026-06-08
> **Status:** design (awaiting user review)
> **Supersedes:** [2026-06-08-v6v2-prompt-injection-design.md](2026-06-08-v6v2-prompt-injection-design.md) (refuted by pilot)

## 背景

v6-v2 calibration-aware warmup + 800 test 设计在 prompt injection 路线证伪后,需要新数据生成策略。原 prompt injection 假设错了 — paraphrase yield 1.16/warmup 不是 LLM 行为问题,而是 LLM 给的 5 paraphrase 在 BGE 0.85 disjointness 下互为高 cos 而被拒。

新路线: **不依赖 post-hoc BGE disjointness**,而是用 `RuleBasedDecomposer` 抽出的 **typed attribute keywords 作为强约束**,让 LLM 直接生成"语义对齐 + 属性 keyword 包含/排除"的 query。这样:

- paraphrase 自然 cos > 0.85(LLM 知道要 synonym 改写)
- hn 自然 cos > 0.85(改一个 attribute,其他保持)
- novel 答必须能在 content db 找到(直接给 doc 给 LLM)

## 目标

生成 200 warmup × (10 para + 2 hn) = 2400 条 warmup 数据 + 200 src × (2 para + 2 hn + 1 novel) = 1000 条 test 数据,attribute constraint **后验验证** 满足率 ≥ 95%。

## 规模

| | Warmup | Test |
|---|---|---|
| 源 warmup qid 数 | 200 | 0(复用 200 warmup,产出隔离) |
| paraphrase/warmup | 10 → 2000 | 2 → 400 |
| hn/warmup | 2 → 400 | 2 → 400 |
| novel/warmup | 0 | 1 → 200 |
| **总产出** | **2400** | **1000** |

**总 LLM 调用**: 3400 calls × gpt-5.5 ≈ $12-15

## 流程(5 阶段,全部 nohup 后台运行)

### Stage 0 — Decompose warmup [nohup, ~3 min]
- 输入: `cache/crag_warmup_gold.jsonl`
- 对 200 qid 跑 `RuleBasedDecomposer`,抽 `EntitySubGoal` / `TimeSubGoal` / `NumericSubGoal` / `GeoSubGoal`
- 输出: `cache/crag_balanced_v2/warmup_attrs.jsonl`,每行 `{qid, attrs: {entity: [...], time: [...], numeric: [...], geo: [...]}}`
- **verbatim 保留**: 抽出的 keyword 直接复用,不分大小写(LLM 看到 "hofv" 就要求 paraphrase 保留 "hofv")

### Stage 1 — Build content DB (4-typed-attr schema) [nohup, ~5 min]
- 源: `cache/crag_with_swap/` (200 warmup qid 的 contexts)
- 流程:
  1. 对 200 qid, 取每个 qid 最长 1 个 context passage → 200 passages
  2. BGE encode → 200 doc embeddings
  3. `ContentDB.add(doc_id, text, embedding, meta={"src_qid": ...})`
  4. 用 `RuleBasedDecomposer` 抽每 doc 的 entity/time/numeric/geo → 存 `doc.meta["attrs"]`
  5. `ContentDB.save()` → `cache/crag_balanced_v2/content_db.pkl`
- **关键**: 4-typed-attr schema 对齐 — query 和 doc 用同一套 `{entity, time, numeric, geo}` 字段,未来可作 SkylineRetriever typed hard gate

### Stage 2 — Generate warmup [nohup, ~60 min]
- 2 个 LLM call type × 200 warmup = 2400 calls
  - warmup_paraphrase: 10/warmup × 200 = 2000 calls
  - warmup_hn: 2/warmup × 200 = 400 calls
- 输出:
  - `cache/crag_balanced_v2/warmup/calibration_paras.jsonl` (target 2000)
  - `cache/crag_balanced_v2/warmup/calibration_hn.jsonl` (target 400)

### Stage 3 — Generate test [nohup, ~30 min]
- 3 个 LLM call type × 200 warmup = 1000 calls
  - test_paraphrase: 2/warmup × 200 = 400
  - test_hn: 2/warmup × 200 = 400
  - test_novel: 1/warmup × 200 = 200
- 输出:
  - `cache/crag_balanced_v2/test/test_paraphrase.jsonl` (target 400)
  - `cache/crag_balanced_v2/test/test_hn.jsonl` (target 400)
  - `cache/crag_balanced_v2/test/test_novel.jsonl` (target 200)

### Stage 4 — Audit + save [同步, ~2 min]
- 后验 attribute satisfaction verification(用 `RuleBasedDecomposer` 重抽 LLM 输出)
- cos 验证(用 BGE):
  - paraphrase: cos_to_src > 0.85
  - hn: cos_to_src > 0.85
  - novel: 不需要 cos_to_src
- 输出:
  - `cache/crag_balanced_v2/audit/{paraphrase,hn,novel}_audit.json`
  - `cache/crag_balanced_v2/summary.json`

## 3 个 mode 的 attribute constraint 设计

### paraphrase
- 抽 src attrs: 合并所有 typed sub-goals 到 `attrs: list[str]`
- LLM prompt: `MUST_CONTAIN every one of these keywords verbatim: [HOFV, 2024-XX-XX, 100, New York]`
- 答: **复用 src gold answer**(`cache/crag_warmup_gold.jsonl` 的 `answer` 字段)
- 验证(后验): 用 `RuleBasedDecomposer` 抽 LLM 输出 → 必须包含 src 的所有 attrs(任一 attr missing 就 reject,无需重发)

### hn
- 删 1 个 attr:**按 src idx % 4 轮换** entity/time/numeric/geo
  - 例: src 0,4,8... → 删 entity; src 1,5,9... → 删 time; src 2,6,10... → 删 numeric; src 3,7,11... → 删 geo
  - **fallback**: 若 src 没有该 type 的 attr,fallback 到 entity_swap
- LLM prompt: `MUST_NOT contain [HOFV] (the entity), but keep the other 2 attrs and the same query intent. The new Q has a different correct answer.`
- 答: 让 GPT-5.5 自己生成(给 prompt: "given Q+A_src, generate a different correct answer for the modified Q")
- 验证(后验): decomposer 抽 LLM 输出 → 必须 **不**包含被删的那个 attr,必须 **包含** 其他 attrs
- 补充验证: cos_to_src > 0.85(BGE)
- **swap target 来源**: LLM 自身知识(prompt 里说 "select a different reasonable entity like AAPL or DBX")

### novel
- **不基于 src warmup**;独立生成
- 流程: 从 ContentDB 随机抽 1 doc → 给 GPT-5.5 看这个 doc → 让它生成 1 个 Q+A (答必须是 doc 里能找到的 span)
- 验证(后验): 用 BGE 计算 Q embedding vs doc embedding → cos > 0.5(确保 Q 真问这个 doc)

## 数据 schema

**每行 jsonl** (以 warmup paraphrase 为例):
```json
{
  "src_qid": "03201e9b-...",
  "src_q": "what was the price of hofv stock at the end of the last day?",
  "src_a": "$3.12",
  "q": "What was HOFV's closing price on the most recent trading day?",
  "a": "$3.12",
  "mode": "paraphrase",
  "cos_to_src": 0.93,
  "attrs_satisfied": true,
  "missing_attrs": []
}
```

**hn schema 区别**:`a` 字段是 GPT-5.5 生成的新答(不是 src_a),加 `swap_type: "entity_swap"` 字段记录删的 type

**novel schema 区别**:加 `doc_id` 字段记录 answer 出处

**Per-mode audit** 记录每次 attempt 的 pass/fail 详情:
```json
{
  "src_qid": "...", "attempt": 1, "raw_q": "...", 
  "passed": false, "reason": "missing attr: HOFV", "cos_to_src": 0.91
}
```

**summary.json 顶层**:
```json
{
  "warmup_paraphrase": {
    "n_target": 2000, "n_accepted": 2000, "yield_pct": 100.0,
    "attribute_satisfaction_rate": 0.97, "avg_cos_to_src": 0.92
  },
  "warmup_hn": {...}, "test_paraphrase": {...}, "test_hn": {...}, "test_novel": {...}
}
```

## 文件结构

```
cache/crag_balanced_v2/
├── warmup_attrs.jsonl            # Stage 0
├── content_db.pkl                # Stage 1
├── warmup/
│   ├── calibration_paras.jsonl   # Stage 2 (target 2000)
│   └── calibration_hn.jsonl      # Stage 2 (target 400)
├── test/
│   ├── test_paraphrase.jsonl     # Stage 3 (target 400)
│   ├── test_hn.jsonl             # Stage 3 (target 400)
│   └── test_novel.jsonl          # Stage 3 (target 200)
├── audit/
│   ├── paraphrase_audit.json
│   ├── hn_audit.json
│   └── novel_audit.json
└── summary.json
```

## 脚本结构

- `scripts/build_v6v2_attrs.py` (Stage 0): 跑 decomposer, 写 warmup_attrs.jsonl
- `scripts/build_v6v2_content_db.py` (Stage 1): 抽 contexts + BGE encode + 抽 doc attrs + save
- `scripts/gen_v6v2_data.py` (Stage 2+3): 主生成器, 5 mode LLM calls + 后验 verify + 写 audit + summary
- `scripts/run_v6v2_pipeline.sh` (driver): nohup 串行启动 4 个 stage, 写日志

## 后验 attribute verification 逻辑

**verify_attrs(new_q, src_attrs) -> (passed, missing, extra)**:
1. 用 `RuleBasedDecomposer(new_q)` 抽 LLM 输出的 typed sub-goals → 合并到 `new_attrs: set[str]`
2. 对 src 的每个 attr(verbatim string): 检查是否在 new_attrs 里
3. **case-insensitive substring match**(允许 paraphrase 里 "HOFV stock" 包含 "HOFV" 的不严格子串)
4. 返回: passed (all src attrs present), missing (list of missing src attrs)

**reject policy**: 任一 src attr missing → reject, 写 audit reason = "missing attr: X"。**不重发 LLM 请求**(节省 token)。 max_retries 只用于 LLM call 失败(429/500/timeout), 不是 verify 失败。

## 错误处理

- LLM 429/500: 走 sleep+retry 3 次, 然后 skip 这个 src
- LLM 输出 parse 失败: skip, 写 audit
- attribute verify 失败: 写 audit reason, skip, **不重试**
- novel doc 抽不到: skip 这个 src
- 整个 stage 中断: 下次跑时读已存在的 jsonl, skip 已 done 的 src_qid (idempotent 重跑)

## 验证 / 测试

1. **Stage 0 unit test**: 1 个 example warmup qid → 跑 decomposer → 验证 attrs 字段 schema
2. **Stage 1 unit test**: 1 个 doc → 跑 enricher → 验证 doc.meta["attrs"] 存在
3. **Pilot**: 5 warmup qid × 全 5 mode → 验证 audit 文件 + summary 字段 + cos 计算
4. **质量断言**: attribute_satisfaction_rate ≥ 0.95;avg_cos_to_src ∈ [0.85, 0.99] (paraphrase/hn)

## 不实现(YAGNI)

- ❌ Cross-mode disjointness(per-mode pool + exempt_qid) — prompt injection 路线不需要
- ❌ Avoid-block injection — hypothesis 已证伪
- ❌ 系统 prompt 注入 — 改 user prompt 已经足够
- ❌ 跨 warmup attribute 共享 — 每个 src 独立约束
- ❌ Retry-on-attribute-failure — 节省 token, audit 记录足矣
- ❌ DocEnricher 的所有 attribute types(只用 4 个 typed + text)

## 文件改动清单

- 新增: `scripts/build_v6v2_attrs.py`
- 新增: `scripts/build_v6v2_content_db.py`
- 新增: `scripts/gen_v6v2_data.py`
- 新增: `scripts/run_v6v2_pipeline.sh`
- 新增: `tests/test_v6v2_attrs.py` (Stage 0 unit)
- 新增: `tests/test_v6v2_content_db.py` (Stage 1 unit)
- 修改: 无(本任务不动 attrhc/* 代码)

数据全在 `cache/crag_balanced_v2/` 下,不影响现有 `cache/crag_balanced/`。
