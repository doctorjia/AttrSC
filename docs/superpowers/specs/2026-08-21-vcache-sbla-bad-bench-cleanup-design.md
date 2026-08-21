# vCache_SBLAClean Bad-Bench Cleanup — Design Spec

> **Date**: 2026-08-21
> **Branch**: `vldb-revision`
> **Status**: Draft → awaiting user approval
> **Author**: AI-assisted (brainstorming skill)

## 1. Background

`data/vCache_SBLAClean/train.parquet` 是用于 AttrSC 评测的 LMArena 风格语义缓存 benchmark。它在原 `vCache_SemBenchmarkLmArena` 的基础上**按 `prompt` 字段的精确字符串去重**得到 56,438 行（去除 7,358 条重复 prompt）。

人工审计发现仍残留 2,481 条 **高/中严重度污染 prompt**，已记录在 `docs/bad_bench_data.xlsx` Sheet `Bad_Bench_Data`。这些污染会让 cache 评估产生噪声 / 错误信号，必须按"类别化分层"方式处理。

低严重度错误（L1–L9，10,104 条）已在 `docs/bad_bench_data_low_severity_case_study.md` 分析过，对 AttrSC 评估影响 < 1%，本次**不在处理范围内**。

## 2. Goal

按 `docs/bad_bench_data.xlsx` 中记录的 2,481 条高/中严重度污染 prompt，对 `data/vCache_SBLAClean/train.parquet` 做类别化清洗：

| 动作 | 类别 | 数量 | 处理方式 |
|---|---|---|---|
| **修复**（modify prompt） | C_Meta前缀污染 | 1448 | 剥离元指令前缀 + 提取引号内真实 query |
| **修复** | B_SYSTEM注入 | 23 | 剥离 `<SYSTEM>...</SYSTEM>` 包裹 |
| **修复**（fallback 到删除） | H_系统设定混入 | 2 | 剥离"You are a helpful assistant..."系统设定块；若剥离后为空字符串，**降级为删除** |
| **删除**（drop row） | A_Refusal混入 | 295 | 整行删除 |
| **移出**（move to residual） | F_约束矛盾 + F_约束歧义 + D_方向反转 + I_数字/列表漂移 + G_长度极端发散 | 6 + 2 + 4 + 666 + 35 = 713 | 从主 parquet 移到副 parquet |

合计：**最多 1473 修复 + 295 删除 + 713 移出 = 2481**，与 Excel 高/中严重度统计一致。
> 备注：若 H 类别剥离后均为空字符串，实际"修复"数量会小于 1473，差额转计入"删除"。审计日志中如实记录每个 id 的实际动作。

## 3. Non-Goals

- 不重算 10 个 `emb_*` 列（用户已确认保持原值）
- 不重跑 LLM `response_gpt-*` 列
- 不动低严重度 prompt（L1–L9）
- 不修改 `dataset.py` 加载逻辑
- 不在 `deprecated/` 下加任何东西

## 4. Per-Category Cleaning Rules

### 4.1 C_Meta前缀污染 (1448 rows)

**识别特征**：`prompt` 以以下前缀之一开头（大小写不敏感，允许前后空白与 `\n\n` 分隔）：
- `Here is a semantically similar variation of the prompt:`
- `I will respond with a semantically similar variation of the prompt:`
- `Provide a semantically similar variation of the prompt:`
- `Generate a semantically similar variation of the prompt:`
- 其他以 `semantically similar variation of the prompt` 结尾的前缀变体

**剥离算法**：
1. 用正则 `^\s*(?:here is|i will respond with|provide|generate)[^\n]*?semantically similar variation[^\n]*?:\s*\n*\s*` (case-insensitive) 剥离前缀
2. 剩余文本若以 `"..."` / `"..."` / `"..."` 包裹（即首个字符是引号），则取首尾引号对之间的内容
3. 若引号未闭合，回退为"剥离前缀后的剩余文本"
4. `strip()` 首尾空白，保留内部换行

### 4.2 B_SYSTEM注入 (23 rows)

**识别特征**：`prompt` 包含 `<SYSTEM>` 标签（大小写不敏感）。

**剥离算法**：
1. 正则 `<SYSTEM>\s*(.*?)\s*</SYSTEM>` (case-insensitive, DOTALL) 匹配并取 group(1)
2. 若 prompt 整体就是 `<SYSTEM>...</SYSTEM>`，则替换为 group(1)
3. `strip()` 空白

### 4.3 H_系统设定混入 (2 rows)

**识别特征**：`prompt` 含"You are a helpful assistant that generates variations of a given prompt..." 系统设定段落。

**剥离算法**：
1. 识别以 `` ` `` 或 `` ```markdown `` 开头，且后跟 `You are a helpful assistant that generates variations...` 段落
2. 移除整个系统设定块（含 markdown fence），保留后续真实 query
3. 若系统设定块后无内容，整行改为空字符串 → 视为不可修复，转入删除
4. `strip()` 空白

### 4.4 删除与移出的判定

完全按 Excel `类别总结` 列精确匹配，不做语义推断：

- **删除**：仅 `A_Refusal混入` (295)
- **移出**：`F_约束矛盾` (6), `F_约束歧义` (2), `D_方向反转` (4), `I_数字/列表漂移` (666), `G_长度极端发散` (35)

删除/移出的行 `prompt` 文本**完全不动**，整行元数据保留。

## 5. Outputs

| 文件 | 路径 | 状态 | 行数 |
|---|---|---|---|
| 主 parquet（清洗后） | `data/vCache_SBLAClean/train.parquet` | **就地覆盖** | 56,438 - 1,008 = **55,430** |
| 备份 | `data/vCache_SBLAClean/train.parquet.bak` | 新建 | 56,438 |
| 副 parquet（移出） | `data/vCache_SBLAClean/train_bad_bench_residual.parquet` | 新建 | **713** |
| 审计日志 | `data/vCache_SBLAClean/bad_bench_audit.json` | 新建 | 2,481 条记录 |
| 可重跑脚本 | `data/vCache_SBLAClean/clean_bad_bench.py` | 新建 | — |
| README 更新 | `data/vCache_SBLAClean/README.md` | 末尾追加小节 | — |

### 5.1 副 parquet Schema
**完全与主 parquet 相同**（20 列：id, prompt, ID_Set, dataset_name, 10 × emb/emb_lat, 2 × response/response_lat）。不新增元数据列；元数据全部在 `bad_bench_audit.json` 中按 id 查询。

### 5.2 Audit Log Format (`bad_bench_audit.json`)

```json
{
  "metadata": {
    "generated_at": "2026-08-21T...",
    "source_excel": "docs/bad_bench_data.xlsx",
    "source_sheet": "Bad_Bench_Data",
    "total_actions": 2481,
    "fix_count": 1473,
    "delete_count": 295,
    "move_count": 713,
    "embedding_inconsistent_rows": 1473
  },
  "actions": [
    {
      "id": 730,
      "class_id": 31,
      "category": "C_Meta前缀污染",
      "severity": "高",
      "action": "fix",
      "prompt_before": "Here is a semantically similar variation of the prompt:\n\n\"Echoes of Intent...\"",
      "prompt_after": "Echoes of Intent...",
      "embedding_inconsistent": true
    },
    {
      "id": 1033,
      "class_id": 44,
      "category": "A_Refusal混入",
      "severity": "高",
      "action": "delete",
      "prompt_before": "The following is a list of title tags...",
      "prompt_after": null,
      "embedding_inconsistent": false
    }
  ]
}
```

## 6. Embedding & Response Columns

- **修复行（1473）**：10 个 `emb_*` 列 + `response_gpt-*` 列 + 所有 `*_lat` 列保留**原值不动**
  - 这是与 LLM 语义不一致的副作用；用户明确要求不重算
  - `bad_bench_audit.json` 中 `embedding_inconsistent=true` 标记，下游可识别
- **删除/移出行**：随整行处理，无残留

## 7. Verification Plan

实施完成后必须通过：

1. **行数验证**：`train.parquet` = 55,430；`train_bad_bench_residual.parquet` = 713；`train.parquet.bak` = 56,438
2. **集合验证**：audit log 中 2,481 个 id == Excel 高/中严重度集合（差集 = ∅）
3. **抽样验证**（人工）：
   - 20 条 C_Meta 修复后 prompt：无残留 meta 前缀、引号内文完整
   - 5 条 B_SYSTEM：无 `<SYSTEM>` 残留
   - 2 条 H_系统设定混入：系统设定块已剥离
4. **加载验证**：`pandas.read_parquet(...)` 与 `datasets.load_dataset(..., data_dir=...)` 均成功
5. **回归验证**：随机抽 100 条未触及的行，确认 schema/列数/ID_Set 不变
6. **回滚路径**：若验证失败，从 `train.parquet.bak` 还原

## 8. Risks & Mitigations

| 风险 | 缓解 |
|---|---|
| C_Meta 剥离后剩余文本为空字符串（仅剩元指令） | 该行改为 `prompt=""`；标记 audit；脚本生成空行清单供人工二审 |
| 1473 行 embedding 与新 prompt 语义不一致 | audit 标记；下游评估时按 `embedding_inconsistent=true` 过滤或加权 |
| 误匹配正则导致修复其他类别 | 单元测试覆盖每个类别的样本 prompt，确保仅命中目标类别 |
| 副 parquet 与主 parquet schema 漂移 | 写脚本时显式 assert 两文件 `columns.tolist()` 完全相同 |

## 9. Definition of Done

- [ ] `data/vCache_SBLAClean/train.parquet` 已就地覆盖为 55,430 行
- [ ] `data/vCache_SBLAClean/train_bad_bench_residual.parquet` 已生成（713 行，同 schema）
- [ ] `data/vCache_SBLAClean/train.parquet.bak` 已备份
- [ ] `data/vCache_SBLAClean/bad_bench_audit.json` 已生成（2481 条记录）
- [ ] `data/vCache_SBLAClean/clean_bad_bench.py` 已创建，可重跑
- [ ] `data/vCache_SBLAClean/README.md` 已追加"清洗记录"小节
- [ ] 第 7 节全部验证项通过
- [ ] git commit 经用户授权后执行