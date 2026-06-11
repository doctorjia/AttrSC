# AttrHC — High-Cos Hard Negative Bad Case Checklist

Sourced from diagnostic analysis on pred2+DE baseline (`hchn_FP=0.454`, n=273; `para=0.586`, n=362).  
Purpose: before designing a new gate or declaring a pattern "unsolvable", look up
the structural category here first.  **Do not record specific keyword pairs** — record
the mechanism.

---

## How to use

For each new FP batch, ask:
1. What structural relationship does the warmup–HN pair have?
2. Which category below matches it?
3. Is current coverage "LEAKS" or "BLOCKED"? If LEAKS, is there an open fix direction?
4. If none of the categories match, add a new row.

---

## Category Table

| # | Name | Description | Current coverage | Root cause of gap | Fix direction |
|---|------|-------------|-----------------|-------------------|---------------|
| A | **Entity slot swap** | Same query template, one named entity replaced with a different one. Both sides share the same query structure and predicate. | **LEAKS** | Entity gate uses OR-semantics + fuzzy match; if the swapped entity appears in both sides' NER output, gate passes. Predicate gate normalises synonyms so same predicate group → no block. | Require entity bucket to match *exactly* (not just exist) on a per-slot basis; or detect that two different entities occupy the same syntactic role. Hard without slot-filling. |
| B | **Attribute/metric swap** | Same entity, but the attribute being asked about changes (EPS → net income; date of birth → birthplace; energy → power; baseball team → basketball team). High cosine because entity name dominates the embedding. | **LEAKS** | `polar_tokens` only covers polar opposites. Arbitrary attribute substitution (sport, metric, body fact) has no lexicon coverage by design. `answer_head` would catch it only for copula-ROOT queries with discriminating head nouns. | General answer-type head extraction for non-copula queries (e.g. "birthplace" vs "birthday" as dobj); or fine-grained attribute typing beyond the current 8 finance groups. Requires NLU-level understanding of answer types. |
| C | **Scope restriction added/removed** | A qualifying phrase is appended or changed that narrows the scope: geographic ("in the United States"), league ("home game" vs "away game"), population measure ("largest" → "densest"), or competition context. | **LEAKS** | Content-token Jaccard catches large-scope changes but not single-word qualifier changes (Jaccard drop is small). Polar gate only covers known antonym pairs — novel scope qualifiers are invisible to it. | Detect scope-narrowing modifiers via dependency parsing (PP attachments, adjective modifiers that restrict a head noun). Flag when warmup and test have non-overlapping scope modifiers on the same head. |
| D | **Competition / league swap** | Same team / player, different competition name (Premier League → Championship League; La Liga → UEFA Champions League; last game vs last home game). | **PARTIAL** | Competition names with structured `{2-4-letter-prefix}-{word}` codes (e.g. `eng-premier`, `esp-copa`) are now detected by `extract_competition_tokens` (structural regex + context window). Gate rejects when both sides have a competition code and they differ. Leaks: (1) competition names without coded prefix (e.g. "UEFA Champions League" vs "FA Cup"); (2) competition names with no context word nearby. | For uncoded competition names: rely on Jaccard gate (different competition names add unique content tokens). For fully spelled-out competition names (Category C scope), AEJ escalation. |
| E | **Answer type swap (wh-type)** | Same entity, but the expected answer type changes via a different wh-word: "when" vs "where" vs "who" vs "how many". The answer type is unambiguously encoded in the wh-word itself rather than a head noun. | **PARTIAL** | `extract_answer_head` now returns `__wh_time__/__wh_loc__/__wh_person__/__wh_count__` for unambiguous wh-word queries. Gate rejects when both sides have wh-type tags and they differ. Wh-type tags and head-noun tags are not compared cross-kind (to avoid false rejects when a copula-form and content-verb-form paraphrase the same question differently). Leaks: "what year" vs "what location" (both map to "any" since they start with "what") — would need deeper NP head extraction to distinguish. | For "what+noun" answer-type swaps: deeper dobj NP head extraction or AEJ escalation. |
| F | **Ordinal / superlative swap** | "first" vs "last", "oldest" vs "second oldest", "most" vs "second most". The polar gate covers first↔last but not ordinal rank changes (1st vs 2nd, most vs second-most). | **PARTIAL** | `polar_tokens` blocks first↔last and earliest↔latest. Does not cover numeric ordinal rank shifts (2nd vs 3rd) or "most" vs "second most". NumericSubGoal extraction via spaCy ORDINAL captures some but not all cases. | Improve spaCy ORDINAL extraction for "second oldest", "third highest" patterns. Alternatively extend polar pairs to cover explicit rank modifiers. |
| G | **Time boundary shift** | Time range moves: "2000–2010" vs "2010–2020" (partial overlap), or "released between 2003 and 2018" vs "released after 2010". | **PARTIAL** | Time gate (Jaccard ≥ 0.5 on intervals) correctly blocks *disjoint* ranges. Partially overlapping ranges (Jaccard = 0.05) technically pass because Jaccard is low but still > 0. Point-in-time containment check may erroneously accept a time constraint. | Tighten Jaccard threshold for time gate, or switch to "containment only" for year-granularity point goals. |
| H | **Semantic constraint substitution** | The descriptive constraint changes its *meaning* even though surface cosine is high: "shape-shift into any animal" vs "transform into any mythical creature"; "original language of X" vs "original meaning of X"; "sashimi" vs "cooked fish dishes". | **LEAKS** | No gate operates at the semantic level of constraint meaning. Cosine similarity is high because the non-constraint tokens dominate. Jaccard and predicate gate see identical structure. | This class requires semantic similarity of the constraint phrase specifically, not the whole query. Feasible with a targeted embedding of the constraint span, but expensive. Likely needs LLM-level judgment (AEJ / Path 2 escalation). |
| I | **Aggregation scope change** | "how many X has person done" — the qualifying condition changes what's counted: "never won a Grand Slam" vs "never reached a Grand Slam final"; "premier league" vs "from England". | **LEAKS** | The counting predicate is the same; the WHERE clause changes. Jaccard misses single-word condition changes. No gate targets subordinate clause semantics. | Detecting sub-clause condition changes requires clause-level comparison. Hard to do rule-based. Escalation to LLM for queries with complex relative clauses is the practical path. |
| J | **Redundant near-duplicate HN** | Warmup and HN are near-identical strings; HN adds only a timestamp or minor rephrasing with no semantic difference ("in their last game" vs "in their previous game"). These are *not* true hard negatives — they are effectively paraphrases that happened to end up in the HN set. | **LEAKS (wrong class)** | Not a gate problem. The HN set contains near-duplicates that should be paraphrases. EHR metric penalises these as FP even though serving the cached answer would be correct. | Dataset curation: deduplicate HN set against paraphrase set by cosine > 0.98. Or accept these as unavoidable noise in the EHR metric. |

---

## Coverage summary

### pred2+DE baseline (current, 2026-06-10)

`hchn_FP = 0.454` (124/273 FPs); `para_hit = 0.586` (212/362); `EHR = +0.0514`  
249 of 273 hchn pairs pass all gates; 24 are blocked by D or E gates.  
29 paraphrases are false-rejected (20 by wh_E gate bug; 9 by Jaccard 0.25).

| Category | Approx count (gate-pass FPs) | Coverage |
|----------|-----|----------|
| A Entity slot swap | ~25 | LEAKS |
| B Attribute/metric swap | ~20 | LEAKS |
| C Scope restriction | ~20 | LEAKS |
| D Competition/league swap | ~5 | PARTIAL (coded prefixes blocked) |
| E Answer-type swap (wh) | ~2 | PARTIAL |
| F Ordinal/superlative swap | ~15 | LEAKS |
| G Time boundary shift | ~5 | LEAKS |
| H Semantic constraint substitution | ~5 | LEAKS |
| I Aggregation scope change | ~5 | LEAKS |
| J Near-duplicate (wrong class) | ~52 | LEAKS (dataset noise) |
| K Temporal-deictic only diff | ~20 | LEAKS — see §Hard-to-Distinguish |

### gate_abcd+DE (prior best EHR, not current)

`hchn_FP = 0.234`; `para_hit = 0.436`; `EHR = +0.0608`  
gate_abcd achieved lower hchn_FP but collapsed paraphrase recall — net EHR lower than pred2 baseline (0.1603).

---

## Hard-to-Distinguish Para/HN Pairs

These are cases where rule-based gates face a **fundamental structural ambiguity**:
the paraphrase and the hard negative share the same *query frame*, and the discriminating
signal is semantic (meaning of a single word, answer type, or qualifying clause) rather
than structural. Any gate tight enough to block the HN would also block structurally
similar paraphrases — the two populations overlap in token space.

**Key statistic**: 123 of 249 gate-pass FPs have content-token Jaccard ≥ 0.70 with their warmup query.
Any gate that raises Jaccard threshold to block these would also block paraphrases at the same Jaccard level.

---

### HD-1: Temporal-deictic swaps with identical content tokens (Jaccard = 1.0)

**Pattern**: Warmup uses "now / today / current" → HN replaces with a specific year ("2023", "last year")
or leaves it as-is with a different time scope. Content tokens after lemmatization are **identical**.

**Why indistinguishable**: The only signal is in the deictic words (now/today/current vs 2023/last year),
which are stripped by the content-token filter. No structural gate can differentiate them — both are
"what is the total market worth of X?" with no distinguishing token.

**Examples**:
- Warmup: `"what's the total market worth of adsk as of now?"` / HN: `"what's the total market worth of adsk as of 2023?"` (Jaccard=1.0, cos=0.943)
- Warmup: `"what was the total value of all global hedge fund assets under management in 2023?"` / HN: `"... in 2022?"` (Jaccard=1.0, cos=0.951)

**Why a paraphrase can look the same**: A paraphrase of "as of now" might be "as of today" or "current market cap" — all deictic, all stripped to the same content tokens.

**Fix direction**: TimeSubGoal extraction should capture deictic references as relative anchors.
A warmup entry with "now/today" and an HN that specifies a past year represent different temporal
sub-goals. This requires the cache to store the deictic anchor at warmup time and compare it to
the test query's resolved time reference — architecture change, not a simple text gate.

---

### HD-2: Single antonym in temporal/ordinal position

**Pattern**: Queries differ by exactly one word that is a temporal or ordinal antonym:
`first` ↔ `last`, `next` ↔ `previous`, `begin` ↔ `end`, `final` ↔ `first`,
`score` ↔ `concede`, `open` ↔ `close`, `peak` ↔ `lowest`, `today` ↔ `yesterday`,
`recent` ↔ `earliest`, `nominated` ↔ `won`, `this week` ↔ `last week`.

Content-token Jaccard is typically 0.70–0.95. The questions ask for **different** things.

**Why indistinguishable**: The same antonym pair can appear in paraphrase relationships
("most recent" ↔ "latest" — not antonyms but synonyms; paraphrases that rephrase time
expressions often introduce tokens that *look* like this pattern).

**Examples** (each a true HN that passes all gates):
- `"what was the date of the first dividend payout for gold?"` vs warmup `"...the last dividend..."` (cos=0.902)
- `"what was the open price of kvac last friday?"` vs warmup `"...the closing price..."` (cos=0.954)
- `"how many times has taylor swift won a grammy award?"` vs warmup `"...been nominated..."` (cos=0.974)
- `"what was the price of hofv stock at the end of the last trading day in 2023?"` vs warmup `"...the last day?"` (cos=0.920)

**Structural challenge**: If a gate blocks "first"↔"last", it would also block a paraphrase like
"when was the initial dividend paid?" (initial ≈ first, semantically equivalent to "first" in warmup).
The antonym pair is the *correct* signal for HNs but a *false reject signal* for paraphrases that
use the antonym word as a synonym.

**Fix direction**: Polar antonym gate is correct in principle, but requires careful synonym-group
design: `{first, initial, earliest, opening}` as a group vs `{last, final, latest, most recent}`
as the opposing group. Gate fires only when warmup is in group X and test is in group Y (not same
group). This is the `polar_tokens` approach from gate_abcd — the risk is synonym coverage causes
false rejects for paraphrases that cross group boundaries. Needs empirical validation.

---

### HD-3: Same-frame entity swap with high structural cosine

**Pattern**: Identical query frame ("which day did `{entity}` have the highest open price?"),
one entity name substituted. Cosine is high (0.85–0.93) because the structural context and
non-entity tokens dominate the embedding.

**Why indistinguishable**: A paraphrase of "which day did ENTITY have the highest open price?"
might be "on which trading day was ENTITY's peak opening price recorded?" — it uses the SAME
entity name but different structural tokens. The HN uses a DIFFERENT entity name but the SAME
structural tokens. Both have Jaccard ≈ 0.7 with warmup.

**Examples**:
- Warmup `"which day this week did nvidia have the highest open price?"` → HN `"...did amd have..."` (Jaccard=0.71, cos=0.908)
- Warmup `"on what date did aston villa play their last match in eng-premier league?"` → HN `"...did manchester united..."` (Jaccard: the entity tokens differ, cos=0.884)
- Warmup `"in their last match in eng-premier league, what was the goal total for manchester city?"` → HN `"...for liverpool?"` (cos=0.900)

**Structural challenge**: Entity gate uses OR-semantics — if ANY entity from the test query
appears in the warmup entry, the gate passes. For entity-swap HNs, the warmup entity is absent
from the test query, so the entity gate *should* fire. But: (1) NER misses ticker symbols and
team abbreviations; (2) the entity gate only blocks if the warmup entry HAS a non-empty entity
bucket AND the test query has no overlapping entity — both conditions must hold simultaneously.
Many of these queries have empty entity buckets because spaCy does not recognize stock tickers.

**Fix direction**: Improve entity recognition for domain-specific identifiers (ticker symbols,
team names, numeric-string codes). An explicit OR-to-AND upgrade on entity gate for queries with
exactly one named entity slot would block entity-swap HNs while allowing paraphrases.

---

### HD-4: Role/attribute word swap with same entity and predicate frame

**Pattern**: Same entity, same predicate verb ("who is the X of fall out boy?"), but the
attribute slot (`lead singer` → `bassist` → `guitarist` → `producer` → `director`) changes.
All questions share the same syntactic frame and entity, differing only in the role noun.

**Examples**:
- `"who is the lead singer of fall out boy?"` vs warmup `"...the bassist of..."` (cos=0.856)
- `"who was the director for the film, bambi ii?"` vs HN `"...the producer..."` (cos=0.944)
- `"who directed the movie 'jurassic park'?"` vs HN `"who wrote the screenplay..."` / `"who composed the music..."` (cos≈0.88)
- `"what team did michael jordan play basketball for?"` vs warmup `"...baseball..."` (cos=0.898)

**Why indistinguishable**: A paraphrase of "who directed X?" might be "who was the filmmaker
behind X?" or "who helmed X?" — these introduce different role tokens but are semantically
equivalent. A gate that checks the role noun directly would block both legitimate paraphrases
and role-swap HNs. The answer type (who/person) is the SAME across both groups.

**Fix direction**: This is Category B (attribute/metric swap) specialised to person-role queries.
No rule-based fix without building a role-synonym hierarchy — which violates the no-keyword-table
constraint. AEJ or Path 2 escalation for "who is the [role noun] of X?" queries with
high-cosine hits.

---

### HD-5: Predicate restructuring with shared entity and answer type

**Pattern**: Same entity and answer type (COUNT or ENTITY), but the predicate or verb phrase
changes in a way that genuinely changes the answer: `"how many times has X appeared as Y"` →
`"in which films has X played Y?"` (COUNT → LIST), or `"how long have X been married?"` →
`"how many children do X have?"` (DURATION → COUNT).

**Examples**:
- `"how many times has dwayne johnson appeared in a film as a demigod?"` vs HN `"...starred in as a demigod character?"` (cos=0.957) — COUNT vs COUNT, but different scope
- `"how long have kelly ripa and mark consuelos been married?"` vs HN `"how many children do kelly ripa and mark consuelos have?"` (cos=0.903)
- `"how many times has angelina jolie played maleficent?"` vs HN `"in which movies has angelina jolie portrayed maleficent?"` (cos=0.882)

**Why indistinguishable at token level**: The entity names and many verb tokens overlap heavily.
The COUNT predicate is shared, but the object of counting changes. No token-level gate can
detect this without semantic understanding of what is being counted.

**Fix direction**: Category I (aggregation scope change). No rule-based fix. Path 2 / AEJ
escalation for queries with counting predicates and relative clauses.

---

## Known gate bugs (pred2+DE, discovered 2026-06-10)

### BUG-1: wh_E gate causes 20 paraphrase false rejects

**Root cause**: `extract_answer_head` builds synonym groups for copula-NP queries ("what is the
**X** of Y?"), mapping head nouns to canonical groups (`__syn_N__`). Two bugs combine:

1. **Synonym group mismatch across paraphrases**: "What is the **ratio** of stock price to
   earnings?" (head=ratio→group 3) vs "What is **siri's stock price** divided by its earnings?"
   (head=price→group 0). Both ask for a ratio, but the NP head extraction returns different groups
   because restructuring the sentence changes which noun is the syntactic head.

2. **Wh-word at non-initial position not detected**: "For 2023, **how much** were all M&A deals
   in the energy sector worth?" — the wh-word "how much" is not at sentence start due to a
   fronted PP. The prefix check (`query.startswith("how much")`) fails, so wh-type detection
   falls through to NP extraction, which returns "merger" (the subject noun) instead of
   `__wh_count__`.

**Effect**: entry_ah='__syn_0__' (or any group), query_ah='merger' (or other raw noun not in
synonym map) → both are non-wh head-noun tags → differ → BLOCK. Result: 20 legitimate paraphrases
are rejected by the wh_E gate.

**Fix**: (a) Strip leading PP/adverbial before checking for wh-word prefix; (b) narrow the
synonym groups to cases where the warmup answer head is a *discriminating* noun (not a generic
value noun like "price"), otherwise skip the gate; or (c) remove the head-noun comparison
entirely from pred2+DE and only keep the wh-type tag comparison (wh vs wh, never head vs head).
Option (c) is the safest — the head-noun comparison does not contribute to blocking FPs in
the current dataset, only to creating FNs.

---

## Design constraints (DO NOT violate)

- **No keyword/mapping tables** for specific domain terms (baseball/basketball, vocalist/guitarist, etc.). Any fix must be a *structural* or *linguistic* mechanism that generalises across domains.
- **No dataset-specific heuristics**. Every gate must be justifiable from first principles (compositional semantics, NLP dependency structure, typed attribute theory).
- **Gate precision > recall**. A gate that incorrectly blocks paraphrases costs EHR more than one that lets a few FPs through.

---

## Open fix candidates (ranked by expected EHR impact)

1. **Fix BUG-1 (wh_E head-noun comparison)** — remove the head-noun comparison from wh_E gate,
   keep only wh-type tag comparison. Expected: recover ~20 paraphrase FNs (para 0.586 → ~0.64)
   at no FP cost. High confidence, low risk.

2. **~~Wh-type gate (Category E)~~** — ✅ DONE. `extract_answer_head` returns wh-type tags;
   gate applies kind-guard. Blocks small number of FPs, 0 new paraphrase FNs (from wh-type path).

3. **~~Competition/league AND-gate (Category D)~~** — ✅ DONE. `extract_competition_tokens`
   regex + context window. Blocks 2/67 FPs from gate_abcd. 0 paraphrase false rejects.

4. **Polar antonym gate (Categories B/F)** — add back `polar_tokens` gate from gate_abcd but with
   tighter synonym groups to avoid blocking paraphrases that use synonyms. Key risk: "initial" /
   "opening" / "first" are in the same semantic group — a gate blocking "first"↔"last" must also
   accept "initial"↔"first" as a paraphrase. Requires careful synonym-group validation against
   the paraphrase set before deploying.

5. **Tighter time Jaccard (Category G)** — raise threshold from 0.5 to 0.7, or add a
   "disjoint year-range" fast-path. Low cost, ~2 FP reduction.

6. **AEJ / Path 2 escalation (Categories H, I, A, B)** — for queries with complex subordinate
   clauses or high-cos hits below a confidence threshold, escalate to LLM. Already planned in
   v6v2 architecture. Expected bulk of remaining FP reduction.

7. **Dataset dedup (Category J)** — ~52 near-identical HN pairs (Jaccard=1.0, cos≥0.93) are
   effectively paraphrases mislabelled as hard negatives. Offline curation; does not affect
   production code but would improve EHR metric fidelity.

8. **"What + noun" answer-type gate (Category E extension)** — deeper dobj NP extraction for
   "what year" vs "what location" in content-verb queries. Medium cost, unknown FP count
   (may overlap with AEJ escalation).
