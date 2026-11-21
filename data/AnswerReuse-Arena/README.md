---
license: cc-by-4.0
---

# AnswerReuse-Arena

## License and source attribution

This benchmark derives from [Arena Human Preference 140K](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k).
Source user prompts are distributed under CC BY 4.0. Original benchmark
annotations and metadata are also released under CC BY 4.0 to the extent the
authors hold the relevant rights. Retained model-generated responses remain
subject to their respective providers' terms; this release does not relicense
those responses. The benchmark applies query selection, exact-text
deduplication, canonical-answer selection, and similarity-based annotations.
See the published dataset card for the complete source revisions and files.

## Construction

`AnswerReuse-Arena` extends `vCache_LMArenaHardNegatives` to every unique LM Arena
query that participates in at least one semantic-similar query pair.

Inclusion uses the normalized `qwen3-embedding:8b` query vectors and the strict
condition:

- `query_sim > 0.8`
- answer similarity is **not an inclusion filter**

For every retained unique query pair, the benchmark also computes answer
cosine using the same normalized embedding model. It stores the score and
defines pair equivalence as `answer_sim >= 0.8`; pairs with `answer_sim < 0.8`
remain in the benchmark and are labeled non-equivalent.

The scan is exact and blockwise. After collecting both endpoints of every
qualifying pair, rows are deduplicated by exact prompt text. The lowest source
row ID supplies the canonical selected answer when an exact prompt occurs more
than once.

A query that was paired only with an exact duplicate source row is still
included. Its duplicate self-edge is omitted from `semantic_pairs.parquet`, so
its unique-query neighbor counts are zero; the manifest reports this boundary
case separately.

Columns:

1. `id`: contiguous benchmark row ID.
2. `prompt`: unique query text.
3. `ID_Set`: a unique value per prompt; query similarity does not imply answer
   equivalence.
4. `dataset_name`: `AnswerReuse-Arena` for new builds; the frozen original
   snapshot retains `attrsc lm arena` to preserve its SHA-256 identity.
5. `response_gpt-4.1-nano`: the selected LM Arena answer, stored under the
   vCache-compatible response column.
6. `source_row_id`: canonical zero-based row in the LM Arena QA source.
7. `source_occurrence_count`: retained source endpoints with the same exact
   prompt.
8. `semantic_neighbor_count`: number of qualifying unique-query pairs incident
   to this query.
9. `equivalent_neighbor_count`: incident pairs with `answer_sim >= 0.8`.
10. `non_equivalent_neighbor_count`: incident pairs with `answer_sim < 0.8`.
11. `max_query_sim`: maximum query cosine among those pairs.

Files:

- `train.parquet`: the benchmark rows.
- `semantic_pairs.parquet`: unique query-pair IDs, source row IDs, query cosine,
  answer cosine, and `is_equivalent`.
- `dataset_manifest.json`: thresholds, provenance, counts, validation, and
  checksum.
- `dataset.py`: Hugging Face datasets loader.

Rebuild from the repository root:

```bash
python scripts/build_attrsc_lmarena_dataset.py --overwrite
```
