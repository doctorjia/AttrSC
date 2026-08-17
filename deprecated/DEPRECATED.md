# Deprecated AttrSC assets

This directory contains historical AttrSC designs, experiments, reports, and
results that are not part of the standalone semantic-cache contract.

Current work belongs in `attrhc/cache/`, `attrhc/decompose/`,
`attrhc/encoders/`, the maintained cache experiments, and the current
documents under `docs/`.

## Current source of truth

| File | Role |
|---|---|
| `docs/AttrSC_design_v5.md` | Canonical semantic-cache design |
| `docs/cache_eviction_theory.md` | Lookup-aligned capacity management |
| `docs/tier1-completeness-and-tier2-derivation.md` | Typed-gate scope and adaptive-threshold derivation |

Canonical cache code:

- `attrhc/cache/attrhc.py`
- `attrhc/cache/entry.py`
- `attrhc/cache/tau_v5.py`
- `attrhc/cache/tier2_lookup_v5.py`
- `attrhc/cache/eviction.py`
- `attrhc/decompose/`
- `attrhc/encoders/`

## Historical material

- `docs/` — superseded designs, plans, and experiment reports
- `experiments/` — obsolete experiment drivers and adapters
- `scripts/` — obsolete dataset and experiment utilities
- `tests/` — tests for removed or superseded paths
- `results/` — historical result snapshots
- `legacy_root/` — files formerly kept at repository root
- `reports/` — generated historical summaries

Deprecated Python modules that remain importable emit `DeprecationWarning`
when practical. They must not be used as production lookup paths.

## Removal update: 2026-08-17

AttrSC was narrowed to an attribute-aware semantic response cache for LLM
systems. Historical code and documents that implemented or specified the
bundled retrieval store were removed. Remaining legacy consumers were
intentionally not adapted; they are outside the supported cache boundary.

The skyline and three-signal cache utilities remain only where required for
historical ablations or bulk capacity experiments. Production lookup uses the
typed hard gate plus either the fixed threshold or the closed-form
`tau(e, q)` policy.
