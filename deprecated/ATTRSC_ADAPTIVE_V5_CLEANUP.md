# AttrSC Adaptive v5 Cleanup

Date: 2026-06-22

This cleanup treats `attrsc_adaptive` as the canonical production adaptive
system, formerly named `attrsc_adaptive_v5`.

## Current Naming

| Current name | Meaning | Status |
|---|---|---|
| `attrsc_adaptive` | Closed-form tau(e, q) threshold, no online learner | production |
| `attrsc_adaptive_v0` | Per-entry online learner + AEJ | deprecated ablation |
| `attrsc_adaptive_LLM` | v0 + Path 2 high-cos LLM verifier | deprecated ablation |
| `attrsc_adaptive_escalation` | v0 + selective LLM verifier | deprecated ablation |
| `attrsc_adaptive_v8` | Per-signal stacking learner | deprecated ablation |

Backward-compatible aliases are still accepted by `experiments.exp_v7_main`:

| Alias | Canonical target |
|---|---|
| `attrsc_adaptive_v5` | `attrsc_adaptive` |
| `attrsc_adaptive_path2` | `attrsc_adaptive_LLM` |

## Moved To deprecated/

These files are no longer part of the current main experiment surface.

| Old path | New path | Reason |
|---|---|---|
| `scripts/run_v6v2_main_attrhc_adaptive.sh` | `deprecated/scripts/run_v6v2_main_attrsc_adaptive_v0.sh` | old online-learner adaptive rerun |
| `scripts/run_v6v2_main_attrhc_path2.sh` | `deprecated/scripts/run_v6v2_main_attrsc_adaptive_LLM.sh` | old Path 2 LLM adaptive rerun |
| `scripts/run_v6v2_main_attrhc_escalation.sh` | `deprecated/scripts/run_v6v2_main_attrsc_adaptive_escalation.sh` | old selective-LLM adaptive rerun |
| `scripts/run_v8_main.sh` | `deprecated/scripts/run_attrsc_adaptive_v8.sh` | old v8 stacking rerun |
| `experiments/exp_aej_weight_grid.py` | `deprecated/experiments/exp_aej_weight_grid.py` | AEJ weight sweep for deprecated v0 path |
| `experiments/exp_fpr_decouple.py` | `deprecated/experiments/exp_fpr_decouple.py` | W7 AEJ/FPR diagnostic, not part of v5 runtime |
| `tests/test_aej.py` | `deprecated/tests/test_aej.py` | AEJ is ablation-only |
| `tests/test_attrhc_adaptive.py` | `deprecated/tests/test_attrsc_adaptive_v0.py` | old online learner adaptive tests |
| `tests/test_v6v2_calibration_injection.py` | `deprecated/tests/test_v6v2_calibration_injection.py` | warmup calibration for deprecated v0 path |

## Kept In Place With Deprecated Banners

These modules remain under `attrhc/` because explicit ablation systems and
old aliases still import them. Moving them physically would break
reproducibility without reducing the production runtime surface.

| Module | Why it is deprecated | Why it remains importable |
|---|---|---|
| `attrhc.cache.online_learner` | v0 per-entry learner superseded by `tau_v5` | `attrsc_adaptive_v0` ablation |
| `attrhc.cache.tier2_lookup` | v0 adaptive Tier 2 lookup | `attrsc_adaptive_v0` ablation |
| `attrhc.cache.aej` | AEJ labels are not used by v5 tau | v0/escalation/LLM ablations |
| `attrhc.verifier.aej` | selective verifier is not v5 runtime | escalation/LLM ablations |
| `attrhc.cache.online_learner_v8` | v8 stacking superseded by v5 tau | `attrsc_adaptive_v8` ablation |
| `attrhc.cache.tier2_lookup_v8` | v8 lookup wrapper | `attrsc_adaptive_v8` ablation |
| `attrhc.cache.warmup_calibrator` | v0 population calibration only | old v6v2 calibration reproduction |
| `attrhc.cache.answer_signature` | AEJ/FPR diagnostic helper | deprecated FPR diagnostic |

## Default Runs

`scripts/run_vldb_main.sh` and `experiments.exp_v7_main` now default to the
current main systems only:

```text
gptcache_off gptcache_on
vcache_static vcache_verified
gencache category_cache context_cache cortex krites
attrsc_off attrsc_static attrsc_adaptive
```

Deprecated adaptive variants can still be run explicitly with `SYSTEMS=...`
or `--systems ...`.
