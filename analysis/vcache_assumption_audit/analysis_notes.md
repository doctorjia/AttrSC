# vCache assumption audit — supporting notes

## Report spine

- Question: Does the released SemBenchmarkLMArena evidence violate vCache's IID and per-entry sigmoid assumptions?
- Decision-useful answer: the released benchmark is hierarchically generated rather than row-wise IID, and it contains concrete per-entry monotonicity/label contradictions; aggregate sigmoid signal remains and must be acknowledged.
- Population: all 63,796 Parquet rows for construction/duplicate checks; 2,481 high/medium manual audit rows for quality-rate comparisons; a 5,307-pair incomplete-label panel for shape sensitivity only.
- Similarity: released `emb_text-embedding-3-small` cosine.
- Correctness: benchmark same-`ID_Set` label for exact-duplicate contradiction tests; manual high/medium flags for answer-changing examples and proxy diagnostics.

## Chart map

| Section | Question | Family / type | Fields | Supported claim | Palette |
|---|---|---|---|---|---|
| IID role shift | Are source and generated rows distributed alike? | Comparison / horizontal bar | role, error_rate, rows, errors | Generated variants have a 1.94x high/medium flag rate | single-root |
| Sigmoid proxy | Is the incomplete manual proxy monotone in similarity? | Ordered trend / line | mean_similarity, unflagged_proxy_rate | Proxy bins fall twice before rising; Eq. 9 has large bin residuals | single-root |

## Validation notes

- Recomputed row/class counts directly from the Parquet projection.
- Recomputed Excel category/severity totals directly from both sheets.
- Verified the class-slot identity `(id - 1) // 24 + 1 == ID_Set` for every row.
- Verified all 2,525 cross-class raw-identical pairs with released embeddings; median cosine is 1.0 and minimum is 0.999296.
- Verified a lower-s same-class positive peer for each of 1,234 eligible exact-duplicate cached-entry candidates; all 1,234 are strict ordering inversions.
- Confirmed the physical-order adjacency result is close to the random-permutation expectation, so serial grouping is not used as anti-IID evidence.
- The manual workbook is not exhaustive. Unflagged rows are used only as a proxy and never described as complete gold correctness.
- HTML chart titles are neutral; interpretation is adjacent in narrative blocks.

## Required caveats

- The exact-duplicate construction proves possible local violations and label inconsistency; it does not estimate their realized frequency under every online insertion/tie-breaking policy.
- Aggregate AUC is descriptive and in-sample on a selected affected-class panel.
- The released benchmark's class label is not the same as answer-equivalence gold once within-class semantic drift is admitted.
