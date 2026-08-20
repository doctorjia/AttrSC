# vCache assumption-relaxation report notes

## Report spine

- Question: how to relax query IID and per-entry sigmoid assumptions while retaining a semantic-cache error bound?
- Main answer: retain pointwise guarantees only for deterministic reuse certificates; use cluster/block finite-sample risk control for the remaining workload.
- Primary risk: request-weighted wrong cached replies divided by cached replies on a declared target workload.
- Confidence statement: with probability at least `1-alpha` over the calibration clusters, the selected policy's target risk is at most `delta`, after adding shift, mixing, and label-error slack.

## Chart map

| Section | Question | Family / type | Fields | Supported claim | Palette |
|---|---|---|---|---|---|
| Audit failure modes | Are known benchmark problems only a similarity-curve issue? | Comparison / horizontal bar | category, rows, severity | Errors span prompt role, numeric, refusal, system, constraint, and direction dimensions | single-root |

## Certificate check

For a fixed policy `lambda`, cluster error count `E`, hit count `H`, and block cap `M`, define `Z=(E-delta H)/M`. Since `0 <= E <= H <= M`, `Z` lies in `[-delta, 1-delta]`, an interval of length one. Hoeffding plus a union bound over the finite policy family gives the simultaneous sampling term. If the target and calibration cluster laws are within total variation `rho`, the expectation of any range-one statistic shifts by at most `rho`. Mixing and label-quality terms are added only when separately upper-bounded.

The resulting statement controls `E_Q[E] / E_Q[H]` when `E_Q[H] > 0`. It is a request-weighted workload guarantee, not a distribution-free guarantee conditional on every individual query.

## Validation notes

- Parsed `artifact.json` successfully.
- Reconciled all five support CSV row counts and order fields against the embedded snapshot.
- Confirmed the nine manual category counts sum to 2,481.
- Confirmed every chart/table/block `sourceId` resolves in both source inventories.
- Checked the range-one algebra for `delta` 0.01, 0.05, and 0.10.
- Portable builder passed artifact validation and packaging.
- Browser verification is `structural_only` because no compatible Chromium executable is installed; source dialogs and responsive viewports were not browser-tested.

## Required caveats

- Cluster independence/exchangeability, mixing, covariate shift, and DRO shift are alternative deployment regimes; they must not be asserted simultaneously without evidence.
- Importance weighting is valid only when the stated covariate-shift condition and weight estimation assumptions hold.
- `rho`, `eps_mix`, and `eps_label` are not tunable decorations. Unknown terms force abstention or removal of the certified claim.
- The theorem is a design-level proof sketch; an archival version must formalize policy selection, variable cluster size, delayed labels, propensities, multiple groups, and adaptive recalibration.
