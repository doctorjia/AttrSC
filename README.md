# AttrHC — Attribute Historical Cache for RAG

Reference implementation of the AttrHC design: a semantic cache for retrieval-augmented generation that combines

1. **Decomposition-driven lookup planning** (Lookup-ALL / Lookup-PARTIAL / Lookup-NONE) over typed sub-goals;
2. **Skyline-based dropout** with four query-independent dimensions `(r, c, b, e)` maintained via a `(1-1/e-ε)`-greedy hypervolume subset selection;
3. **Historical-query content verifier** with bounded one-step re-retrieval and EWMA confidence feedback.

## Layout

| Path | Role |
|---|---|
| `attrhc/encoders/` | type-specific encoders (text BGE, time, numeric, geo) |
| `attrhc/decompose/` | adaptive query decomposition (LLM + spaCy fallback) |
| `attrhc/cache/` | `CacheEntry`, `AttrHC` (ALL/PARTIAL/NONE), greedy set cover, plan index |
| `attrhc/cache/skyline/` | Pareto skyline + greedy HSSP HV dropout |
| `attrhc/retrieval/` | dense `ContentDB` + `DenseRetriever` (numpy / FAISS-optional) |
| `attrhc/evaluator/` | LLM-as-judge ASR / HCVR / overall scorer |
| `attrhc/rag/` | end-to-end `AttrHCPipeline` |
| `attrhc/llm/` | backends: `MockLLM`, `QwenLocal`, `OpenAICompat` (DeepSeek/Anthropic via base_url) |
| `attrhc/metrics/`, `attrhc/utils/` | EM/F1/Recall@k/latency, seeds, jsonl io |
| `baselines/cache/` | LRU / LFU / FIFO / Semantic / Diverse-FIFO / Proximity |
| `data_pipeline/` | CRAG / PopQA / HotpotQA / TimeQA / Loong loaders |
| `experiments/` | Exp1 (end-to-end), Exp2 (cache ablation), aggregator |
| `configs/` | `default.yaml`, `openai_compat.yaml`, `anthropic_compat.yaml` |
| `tests/` | skyline / set-cover / decomposer / lookup / metrics |

## Install

```bash
pip install -e ".[dev]"
python -m spacy download en_core_web_sm
```

## LLM backend selection

```yaml
# configs/default.yaml — local Qwen2.5-7B-Instruct via HuggingFace
llm: { backend: qwen_local, model_id: Qwen/Qwen2.5-7B-Instruct }

# configs/openai_compat.yaml — DeepSeek / vLLM / GPT-4o etc.
llm:
  backend: openai_compat
  model_id: deepseek-chat
  base_url: https://api.deepseek.com/v1
  api_key_env: DEEPSEEK_API_KEY

# configs/anthropic_compat.yaml — Claude through OpenAI-shape proxy
llm:
  backend: anthropic_compat
  model_id: claude-sonnet-4-6
  base_url: https://api.anthropic.com/v1
  api_key_env: ANTHROPIC_API_KEY
```

## Reproducing experiments

### Exp1 — end-to-end QA

```bash
python -m experiments.exp1_e2e \
    --dataset hotpotqa --limit 200 --cache on \
    --backend openai_compat --model deepseek-chat \
    --base-url https://api.deepseek.com/v1 --api-key-env DEEPSEEK_API_KEY
```

Toggle `--cache off` for the RAG-only ablation. Output lands in `results/exp1/<dataset>/`.

### Exp2 — cache strategy ablation

```bash
for s in attrhc lru lfu fifo semantic fifo_div proximity none; do
    python -m experiments.exp2_cache --dataset popqa --strategy "$s" --limit 200
done
```

Output: `results/exp2/<dataset>/summary_<strategy>.json`. Aggregate across all runs:

```bash
python -m experiments.analyze.aggregate --root results --out results/all_summary.csv
```

### Convenience scripts

```bash
LIMIT=300 BACKEND=openai_compat MODEL=deepseek-chat \
    BASE_URL=https://api.deepseek.com/v1 \
    bash scripts/run_exp1_all.sh
bash scripts/run_exp2_all.sh
```

## Tests

```bash
pytest tests/
```

## Tracked metrics

EM, F1, ASR (Attribute Satisfaction Rate), HCVR (Hard Constraint Violation Rate), Recall@k, P50 / P95 latency, cache hit rate, ALL/PARTIAL/NONE distribution.

See `PLAN.md` for the staged implementation roadmap and design rationale.
