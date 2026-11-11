# Seed 42 offline operational confusion

Original decisions, HIT labels, and token ledgers are unchanged.
MISS availability is exhaustively scored against earlier admitted answers using historical frozen Qwen vectors.

| Method | TP | FP | TN | FN | Hit Precision | Operational FPR | Net Tokens Saved / Query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| attrsc | 5236 | 6525 | 27515 | 3304 | 44.5200% | 19.1686% | 120.7755 |
| gptcache | 5673 | 7000 | 27141 | 2766 | 44.7645% | 20.5032% | 136.6601 |

Operational FPR = FP / (FP + TN); wrong retrieval remains FP even when a correct answer exists elsewhere in cache.
Historical embedding compatibility details are in embedding-compatibility.json; this is a supplemental offline oracle, not a bitwise replay of live embeddings.
