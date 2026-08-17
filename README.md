# AttrSC

> **Attribute-aware semantic caching for efficient LLM systems.**
>
> AttrSC is a data-management layer that safely reuses complete LLM responses.
> It combines a typed compatibility gate with a closed-form semantic threshold
> so that repeated requests can avoid redundant model execution without serving
> structurally incompatible answers.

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

## Why AttrSC?

A conventional semantic cache is an approximate key-value store: it embeds an
incoming request, finds a nearby cached request, and reuses the stored response
when cosine similarity exceeds a global threshold. That policy is efficient but
unsafe when two requests are lexically close and differ in an entity, date,
number, location, or requested operation.

AttrSC treats response reuse as a typed data-management decision:

- a typed hard gate rejects structurally incompatible cache entries before
  cosine similarity is evaluated;
- a closed-form threshold `tau(e, q)` accounts for explicit conflict and domain
  volatility among the surviving entries;
- lookup-aligned eviction retains entries according to measured reuse utility,
  recency, attribute rarity, and priority.

The contribution is the cache itself: its entry schema, matching semantics,
acceptance policy, and capacity management. AttrSC does not own the application
that produces a response on a miss. A caller may invoke an LLM, agent, tool
workflow, or any other response generator and then insert the resulting
query-response pair.

## Quick start

### Install

```bash
git clone https://github.com/doctorjia/AttrHC.git
cd AttrHC
pip install -e .
pip install sentence-transformers
python -m spacy download en_core_web_sm
```

### Embed AttrSC in an LLM application

```python
from attrhc.cache import AttrPayload, AttrSC, CacheEntry
from attrhc.decompose.schema import AttrType, EntitySubGoal
from attrhc.encoders.text_encoder import TextEncoder

encoder = TextEncoder("BAAI/bge-base-en-v1.5")
cache = AttrSC(max_capacity=10_000, sim_threshold=0.85)

stored_query = "Who founded Microsoft?"
stored_goal = EntitySubGoal(type=AttrType.ENTITY, value="Microsoft")
entry = CacheEntry(
    query=stored_query,
    answer="Bill Gates and Paul Allen",
    query_embedding=encoder.encode([stored_query])[0],
    priority="original",
)
entry.add_attribute(
    AttrType.ENTITY,
    AttrPayload(
        value=stored_goal.value,
        embedding=encoder.encode([stored_goal.value])[0],
        raw_text=stored_goal.value,
    ),
)
cache.insert(entry)

query = "Who were the founders of Microsoft?"
query_goals = [EntitySubGoal(type=AttrType.ENTITY, value="Microsoft")]
result = cache.lookup_two_tier(
    query_goals,
    encoder.encode([query])[0],
    cosine_threshold=0.85,
)

if result.state.value == "all":
    response = result.answer
else:
    response = your_llm_or_application(query)
    # Build and insert a CacheEntry after applying the caller's admission policy.
```

`AttrSC.lookup_two_tier(...)` is the maintained standalone path. The
closed-form threshold remains implemented in `attrhc.cache.tau_v5`; its v5
lookup wrapper retains an unresolved legacy helper dependency and is
intentionally not repaired in this removal.

## How it works

```text
request
  |
  v
typed decomposition
  |
  v
Tier 1: entity / time / numeric / geo / semantic / operation compatibility
  |
  v
Tier 2: accept the best survivor iff cosine(e, q) >= tau(e, q)
  |                                      |
 HIT                                     MISS
  |                                      |
reuse stored response               caller computes response
```

This design makes cache acceptance explicit and auditable. It also keeps model
execution outside the cache contract, so the same cache can front different LLM
providers and application architectures.

| Module | Role |
|---|---|
| `attrhc.cache.AttrSC` | Cache insertion, lookup, statistics, persistence, and eviction |
| `attrhc.cache.entry` | `CacheEntry`, `AttributeBucket`, and `AttrPayload` schema |
| `attrhc.cache.tau_v5` | Closed-form adaptive threshold |
| `attrhc.cache.tier2_lookup_v5` | Retained adaptive lookup wrapper with a known legacy integration break |
| `attrhc.cache.eviction` | Lookup-aligned capacity management |
| `attrhc.decompose.rule_based` | Local typed request decomposition |
| `attrhc.encoders` | Request and attribute encoders |

## Evaluation scope

MS MARCO v2.1 is the primary public request workload, and CRAG Repeat v2 is a
supplemental controlled stress test. They are used to evaluate cache-decision
quality: correct reuse, unsafe reuse, abstention, LLM calls avoided, lookup
latency, and capacity behavior.

The maintained validation surface is the focused cache test suite. Older toy
and end-to-end application runners remain in the tree as legacy integration
surfaces; they are not part of the supported standalone cache contract.

## Tests

```bash
python -m pytest tests/test_attrhc_two_tier.py \
  tests/test_answer_signature.py \
  tests/test_eviction.py -q
```

## Documentation

- [`docs/AttrSC_design_v5.md`](docs/AttrSC_design_v5.md) — cache design and API
- [`docs/cache_eviction_theory.md`](docs/cache_eviction_theory.md) —
  lookup-aligned eviction
- [`docs/tier1-completeness-and-tier2-derivation.md`](docs/tier1-completeness-and-tier2-derivation.md)
  — typed-gate scope and threshold derivation

## Repository layout

```text
AttrSC/
├── attrhc/cache/             # semantic cache data structures and policies
├── attrhc/decompose/         # typed request decomposition
├── attrhc/encoders/          # request and attribute encoders
├── baselines/                # semantic-cache baselines
├── experiments/              # cache experiments and legacy integrations
├── examples/                 # legacy illustrative runners and small local trace
├── tests/                    # unit and experiment tests
├── docs/                     # current design and experiment reports
└── deprecated/               # retained historical artifacts
```

## License

MIT. See [LICENSE](LICENSE).

## Acknowledgements

Built with [sentence-transformers](https://www.sbert.net/),
[spaCy](https://spacy.io/), [MS MARCO](https://huggingface.co/datasets/microsoft/ms_marco),
and [CRAG](https://github.com/RUC-NLPIR/FlashRAG_datasets).
