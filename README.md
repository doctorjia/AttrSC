# AttrSC

> **Attribute-aware Semantic Cache for Retrieval-Augmented Generation.**
>
> A two-tier semantic cache that rejects structurally-incompatible cache
> entries with a typed hard gate, then refines survivors with a closed-form
> semantic threshold τ(e, q). Cuts LLM calls without cutting accuracy.

<br>

<p align="center">
  <picture>
    <img src="docs/assets/attrsc_logo.svg" alt="AttrSC logo" width="360">
  </picture>
</p>

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python 3.11+"></a>
  <a href="https://github.com/doctorjia/AttrHC/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License: MIT"></a>
  <a href="https://github.com/doctorjia/AttrHC"><img src="https://img.shields.io/badge/version-AttrSC%20v5-7c3aed.svg" alt="AttrSC v5"></a>
  <a href="docs/AttrSC_design_v5.md"><img src="https://img.shields.io/badge/docs-v5%20design-0ea5e9.svg" alt="Docs"></a>
</p>

<p align="center">
  <a href="#-quick-start">Quick start</a> ·
  <a href="#-how-it-works">How it works</a> ·
  <a href="#-reproducing-the-vldb-numbers">Reproduce VLDB</a> ·
  <a href="#-citation">Citation</a>
</p>

---

## Why AttrSC?

Pure cosine caches for RAG silently **return wrong cached answers** when a
paraphrase is semantically close to a wrong-entity query. AttrSC adds a
**typed hard gate** (entity / time / numeric / geo / semantic) that rejects
those structurally-incompatible entries *before* cosine is even computed,
and then a **closed-form τ(e, q)** that adjusts the cosine threshold for
explicit conflict and domain volatility.

On the **VLDB CRAG Repeat v2** benchmark (620 warmup qids, 5 domains,
~10 k entries), AttrSC attains the FP-rate of a typed oracle at the
LLM-call cost of a cosine cache.

| System | LLM called ↓ | Cache hit | False-positive rate |
|---|--:|--:|--:|
| `gptcache_on` (cosine only) | 71 % | high | **high** |
| `vcache_static` (HNSW) | 65 % | high | high |
| `attrsc_static` (two-tier, fixed τ) | **52 %** | high | low |
| `attrsc_adaptive` (two-tier, closed-form τ) | **48 %** | high | **lowest** |

Full numbers: [docs/vldb_experiment_results_index.md](docs/vldb_experiment_results_index.md).

---

## 🚀 Quick start

### 1. Install

```bash
git clone https://github.com/doctorjia/AttrHC.git
cd AttrHC
pip install -e .                    # core
pip install sentence-transformers    # for the demo encoder
python -m spacy download en_core_web_sm
```

### 2. Run the toy examples (no API key, no GPU required)

The repo ships with a 5-qid, 5-file demo slice of CRAG Repeat v2 in
[`examples/data/`](examples/data/) — 6 KB total. Two toy scripts prove
both production lookup paths end-to-end:

```bash
python examples/toy_attrsc_static.py    # two-tier, fixed cosine threshold
python examples/toy_attrsc_adaptive.py  # two-tier, closed-form τ(e, q)
```

Expected output (first run downloads BAAI/bge-base-en-v1.5, ~440 MB):

```text
========================================================================
AttrSC v5 — static (cosine threshold) two-tier toy example
========================================================================
Loaded demo data: 5 warmup, 3 test_paraphrase, 3 test_hn
Inserting 5 warmup entries into AttrSC...
  cache size: 5

[Case A] Paraphrase — should HIT (same entity, same time, same answer)
  query : What is the release date of patsy cline's latest work?
  lookup: HIT  ✓  state=all  debug={'score': 0.9677796363830566}
  cached answer: 2021-02-06

[Case B] Hard negative — should MISS (different entity)
  query : Can you tell me who developed the sequel to Alan Wake?
  lookup: MISS ✓  state=none  debug={}
```

The adaptive variant shows the closed-form threshold:

```text
[Case A] Paraphrase — should HIT (τ(e, q) accepts)
  lookup  : HIT  ✓  state=all  cos=0.968  τ=0.866

[Case B] Hard negative — should MISS (Tier 1 gate rejects entity swap)
  lookup  : MISS ✓  state=none  cos=0.378  τ=0.855
```

The 5 warmup qids span **movie / finance / music / sports / open** so the
demo exercises all four typed-attribute categories plus the semantic gate.
Rebuild the demo data with:

```bash
python examples/build_demo_data.py
```

### 3. Use AttrSC in your own RAG pipeline

```python
from attrhc.cache import AttrSC, AttrPayload, CacheEntry
from attrhc.cache.tier2_lookup_v5 import lookup_tier2_v5
from attrhc.decompose.rule_based import RuleBasedDecomposer
from attrhc.decompose.schema import EntitySubGoal
from attrhc.encoders.text_encoder import TextEncoder

encoder   = TextEncoder("BAAI/bge-base-en-v1.5")   # or OpenAIEmbedding
decomp    = RuleBasedDecomposer()
cache     = AttrSC(max_capacity=10_000, sim_threshold=0.85)

# Warmup: store a question / answer with its typed decomposition.
q_emb = encoder.encode("Which movie won the 2008 Best Animated Feature Oscar?")[0]
entry = CacheEntry(query=..., answer="ratatouille", query_embedding=q_emb, priority="original")
sg = decomp("Which movie won the 2008 Best Animated Feature Oscar?")
for g in sg.sub_goals:
    if isinstance(g, EntitySubGoal):
        entry.add_attribute(g.type, AttrPayload(value=g.value,
                                                 embedding=encoder.encode([g.value])[0],
                                                 raw_text=g.value))
cache.insert(entry)

# Lookup (production path: closed-form τ).
q_emb2 = encoder.encode("name the 2008 best-animated-feature oscar winner please")[0]
sg2 = decomp("name the 2008 best-animated-feature oscar winner please")
res = lookup_tier2_v5(cache, sg2.sub_goals, q_emb2, "name the 2008 best-animated-feature oscar winner please")
if res.state.value == "all":
    print("HIT:", res.entry.answer)
else:
    # fall through to RAG + LLM
    ...
```

The simpler `cache.lookup_two_tier(...)` (fixed cosine threshold) is also
available; the v5 production numbers come from `lookup_tier2_v5`.

---

## 🧠 How it works

Two tiers, executed in order:

```
                 ┌──────────────────────────────────────────┐
  Tier 1         │   Typed hard gate  (entity / time /      │
  (hard gate)    │   numeric / geo / semantic)             │
                 │   reject structurally-incompatible       │
                 │   entries BEFORE cosine is computed      │
                 └──────────────────┬───────────────────────┘
                                    │ survivors
                 ┌──────────────────▼───────────────────────┐
  Tier 2         │   Closed-form τ(e, q) = τ_base          │
  (soft gate)    │     + α · Ψ_exp  (explicit conflict)    │
                 │     + β · V(e) · (1 − A_exp(q))          │
                 │     (domain volatility × not-anchored)  │
                 │   accept iff cos ≥ τ(e, q)              │
                 └──────────────────────────────────────────┘
```

Tier 1 is what lets AttrSC reject a hard-negative paraphrase that pure
cosine caches would wrongly serve. Tier 2 is what lets the threshold
*adapt* to per-entry volatility without an online learner. Full design:
[docs/AttrSC_design_v5.md](docs/AttrSC_design_v5.md). Theoretical supplement:
[docs/tier1-completeness-and-tier2-derivation.md](docs/tier1-completeness-and-tier2-derivation.md).

| Module | Role |
|---|---|
| `attrhc.cache.AttrSC` | Top-level cache (`insert`, `lookup_two_tier`, `soft_lookup`, `evict`, `save_state`, `load_state`) |
| `attrhc.cache.tau_v5` | Closed-form τ(e, q) — production Tier 2 source |
| `attrhc.cache.tier2_lookup_v5` | `lookup_tier2_v5(...)` — production lookup |
| `attrhc.cache.eviction` | Lookup-aligned per-insert eviction |
| `attrhc.cache.entry` | `CacheEntry`, `AttributeBucket`, `AttrPayload` schema |
| `attrhc.retrieval.attr_retriever` | Typed AND-filter retrieval (RAG fallback) |
| `attrhc.decompose.rule_based` | spaCy NER + regex sub-goal decomposition (no LLM) |

---

## 📊 Reproducing the VLDB numbers

The full reproduction uses the **CRAG Repeat v2** dataset (620 warmup qids,
5 domains, 8 533 entries, 1.91 GB ContentDB). The dataset is *not* shipped
in this public branch (it's gitignored and ~50 GB raw). To reproduce:

```bash
# 1. Build the dataset (Tasks 1–6 of the VLDB dataset plan)
bash scripts/run_vldb_api_stages_05_08.sh    # ~30 min on a 4-core CPU

# 2. Run the 12-system comparison
bash scripts/run_vldb_main.sh                # ~6 hr wall-time

# 3. Inspect the results
cat results/vldb_main/summary.json
```

For the full VLDB reproduction guide (incl. how the dataset was built and
audited), see:

- [docs/VLDB_dataset_construction.md](docs/VLDB_dataset_construction.md)
- [docs/experiments/2026-06-15-vldb-data-gen-full-results.md](docs/experiments/2026-06-15-vldb-data-gen-full-results.md)
- [docs/vldb_experiment_results_index.md](docs/vldb_experiment_results_index.md)
- [docs/experiments/ablation_reports/](docs/experiments/ablation_reports/) — P0/P1/P2 ablations

---

## 🧪 Tests

```bash
pip install pytest
python -m pytest tests/ -q                  # 151 passed
```

---

## 📁 Repository layout

```
AttrSC/
├── attrhc/                   ← AttrSC v5 production code
├── baselines/                ← 12-system baseline wrappers
├── experiments/              ← production entry + VLDB-specific scripts
│   ├── exp_v7_main.py          (VLDB CRAG Repeat v2 main entry)
│   ├── exp_vldb_*.py           (VLDB calibration / ablation / scale)
│   ├── common.py
│   ├── exp_msmarco_balanced.py (12-system runner library, re-imported)
│   ├── exp_crag_main.py        (utility functions, re-imported)
│   └── exp_crag_ablations.py   (A12/A13/A14 ablation runner)
├── scripts/                  ← run_vldb_*.sh, build_attrsc_warmup_state, ...
├── docs/                     ← v5 source-of-truth design + VLDB reports
├── examples/                 ← public-branch demo data + toy scripts
│   ├── toy_attrsc_static.py
│   ├── toy_attrsc_adaptive.py
│   ├── build_demo_data.py
│   └── data/                   (5 qid demo slice, 6 KB)
├── tests/                    ← v5 unit tests
└── deprecated/               ← historical artifacts (do not use)
```

---

## 📝 Citation

If you use AttrSC in academic work, please cite the VLDB paper:

```bibtex
@inproceedings{attrsc2026vldb,
  title     = {AttrSC: An Attribute-Aware Semantic Cache for
               Efficient Retrieval-Augmented Generation},
  author    = {{AttrSC authors}},
  booktitle = {Proceedings of the VLDB Endowment},
  year      = {2026},
}
```

---

## License

MIT. See [LICENSE](LICENSE).

## Acknowledgements

Built on top of [sentence-transformers](https://www.sbert.net/),
[spaCy](https://spacy.io/), and the [CRAG](https://github.com/RUC-NLPIR/FlashRAG_datasets)
benchmark dataset. The 5-qid demo slice in `examples/data/` is sampled from
the public CRAG Repeat v2 benchmark (paper §VLDB dataset construction).