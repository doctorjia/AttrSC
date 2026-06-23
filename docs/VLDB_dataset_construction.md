# VLDB Dataset Construction Plan — CRAG Repeat v2

> **For agentic workers:** This is a data-construction plan, not a code
> implementation. Stages are run via shell scripts; validation is statistical
> (row counts, yield rates, file sizes), not unit tests. Steps use checkbox
> (`- [ ]`) syntax for tracking.

**Dataset name:** CRAG Repeat v2

**Goal:** Build the CRAG Repeat v2 dataset at the maximum scale permitted by the
5-domain-balanced CRAG warmup pool (620 questions) and the full Task 3
retrieval corpus (50 pages per query), so that the v6-v2 main experiment can
serve as a competitive VLDB benchmark with ~7.7K queries and ~30-50K
documents. Pair the dataset with a **persistent warmup state** that lets
subsequent experiments skip the warmup-injection cost entirely.

**Architecture:** Reuse the existing 3-stage data pipeline
([scripts/run_v6v2_pipeline.sh](scripts/run_v6v2_pipeline.sh)) but swap two
inputs: (1) the warmup source becomes the 5-domain-balanced 620-warmup pool
(simple + simple_w_condition, music is the limiting domain at 124 qids) and
(2) the content DB source becomes the Task 3 archive
(`/root/crag_task_3_dev_v4.tar.bz2`, 50 pages/query). The 5-mode LLM generator
and 4-typed-attr schema stay unchanged. A new Stage 6 produces a serialized
warmup state (cache + learner) that downstream experiments can load to skip
the gold-warmup injection step.

**Tech Stack:** Python 3.11, `bzip2` + `tarfile` for Task 3 extraction,
spaCy `en_core_web_sm` for decomposition, `BAAI/bge-base-en-v1.5` for
embedding, `gpt-4.1-mini` via OpenAI-compat API for paraphrase / hn / novel
generation, `pickle` for warmup state persistence.

### Dataset Layout

- **Output directory:** `cache/crag_repeat_v2/`
- **File layout** (5 files):
  - `warmup/calibration_paras.jsonl` — 5,270 paraphrases for learner fit
  - `warmup/calibration_hn.jsonl` — 372 hard negatives for learner fit
  - `test/test_paraphrase.jsonl` — 1,054 test paraphrases
  - `test/test_hn.jsonl` — 372 test hard negatives
  - `test/test_novel.jsonl` — 200 test novel queries
- **ContentDB:** `cache/crag_task3_content_db.pkl` (Task 3 corpus, 30-50K docs)
- **Warmup state:** `cache/attrsc_warmup_v5.pkl` (reused across experiments)

## Decisions (locked, 2026-06-15)

| Question | Decision | Rationale |
|---|---|---|
| LLM model | **gpt-4.1-mini** | Full dataset cost drops to **$3.54** (vs $116 for gpt-5.5); pilot 4.1-mini yield 90%+ para is sufficient |
| Warmup pool size | **620 (5-domain balanced)** | Music domain caps at 124 qids, so `124 × 5 = 620`; gives cleanest ablation across domains |
| Warmup state format | **Single pickle** (`cache/attrsc_warmup_v5.pkl`) | Trivial to gitignore, ~10-50 MB, round-trip safe for all stateful components |
| Dataset scope | **Test + warmup base** (Path B) | Publishes the 5-file CRAG Repeat v2 schema; calibration paras/hn are an internal artifact of warmup-injection |
| Two-stage workflow | **YES** (build once → save state → reuse) | Saves ~1-1.5 hr per experiment run by skipping warmup injection |

---

## Motivation & VLDB Scale Targets

The current v6-v2 dataset (built from the first 200 warmup questions of CRAG
balanced) produces only 2,464 items across 5 modes and covers a corpus of
9,703 unique documents. For VLDB, this is below the typical "scale" bar
(10K+ queries, 100K+ docs) needed to compete with MS MARCO / BEIR / KILT.

The full CRAG source contains 2,706 questions across 8 question types and 5
domains. After 5-domain balance, the warmup pool caps at 620 (music is the
limiting domain at 124 qids). The Task 3 archive stores **50 HTML pages per
query** (vs Task 1+2's 5 pages), giving ~10× more corpus. Path A+B exploits
both to land at **~7.7K queries / ~30-50K documents** — within VLDB's
"lower-mid-scale" tier (a 3.1× scale-up, with the corpus 3-5× larger).

### Target vs Current (final state of this plan)

| Item | Current (200-warmup pilot) | Target (620-warmup VLDB dataset) | Δ |
|---|---:|---:|---:|
| Warmup unique qids | 200 | 620 | ×3.1 |
| Warmup calibration paras | 1,658 | 5,270 | ×3.2 |
| Warmup calibration hn | 125 | 372 | ×3.0 |
| Test paraphrase | 362 | 1,054 | ×2.9 |
| Test hn | 119 | 372 | ×3.1 |
| Test novel | 200 | 200 | ×1 |
| **Total test queries** | **681** | **1,626** | ×2.4 |
| **Total dataset (warmup+test)** | **2,464** | **7,716** | ×3.1 |
| Unique documents | 9,703 | ~30,000-50,000 | ×3-5 |
| ContentDB pkl size | 1.6 MB | ~2-4 GB | ×1500-2500 |

These projections assume the yield rates from the pilot run hold at
scale (paraphrase 83-90%, hn 30%, novel 100%). The hn yield is the dominant
uncertainty — see [§ Risk Mitigation](#risk-mitigation).

### Cost (gpt-4.1-mini, $0.40/$1.60 per M tokens)

| Mode | Attempts (target × 1/yield) | Token in | Token out | Cost in | Cost out | Total |
|---|---:|---:|---:|---:|---:|---:|
| Calib paras | 6,200 | 899K | 1,240K | $0.36 | $1.98 | $2.34 |
| Calib hn | 1,240 | 252K | 124K | $0.10 | $0.20 | $0.30 |
| Test paras | 1,240 | 180K | 248K | $0.07 | $0.40 | $0.47 |
| Test hn | 1,240 | 252K | 124K | $0.10 | $0.20 | $0.30 |
| Novel | 200 | 275K | 10K | $0.11 | $0.02 | $0.13 |
| **Total** | — | 1.86M | 1.75M | $0.74 | $2.80 | **$3.54** |

The whole dataset fits under a $4 LLM budget. The dominant cost is gpt-4.1-mini's
output tokens on calibration paraphrases (1.24M tokens, $1.98), since we
generate ~10 candidates per warmup qid for the learner-fit step.

### Post-build update (2026-06-15/16)

Dataset actually built 2026-06-15/16. Actual numbers: **8,533 entries**
(86% paraphrase yield / **75.5% hn yield** / 100% novel), 29,689 docs,
**$0.84** actual LLM cost. The hn yield was much higher than the 30%
pilot estimate (gpt-4.1-mini follows constraints better than gpt-5.5),
so we hit the **upper end of every projection**. See
[2026-06-15-vldb-data-gen-full-results.md](experiments/2026-06-15-vldb-data-gen-full-results.md)
and `cache/crag_repeat_v2/validation_report.md`.

---

## Scope

**In scope:**

- Reusing the existing data-gen scripts with new inputs
- Extracting and indexing the Task 3 corpus
- Generating the 5-mode data
- Producing an updated `summary.json` and audit files
- **New:** A persistent warmup state (cache + learner snapshot) so
  downstream experiments can skip warmup injection
- **New:** Two new scripts: `scripts/build_attrsc_warmup_state.py` and a
  small `AttrSC.save_state` / `load_state` addition to
  [attrhc/cache/attrhc.py](attrhc/cache/attrhc.py)
- Updating docs (`CLAUDE.md` dataset table + the 200-warmup pilot results doc)

**Out of scope:**

- Adding KILT / NQ-Open (this is Path C, deferred to a separate plan)
- Modifying the data-gen prompt templates or attr-verify logic
- Changing the Tier 1 / Tier 2 cache or eviction code
- Touching `deprecated/` or historical reports
- Re-running warmup injection on every experiment (handled by state load)

---

## File Structure

### New / modified files

| Path | Action | Role |
|---|---|---|
| `cache/crag_task3_raw/` | **Create** | Unpacked Task 3 chunks (11 jsonl, ~60 GB) |
| `cache/crag_task3_content_db.pkl` | **Create** | ContentDB with 30-50K docs, 4-typed-attr in `doc.meta["attrs"]` |
| `cache/CRAG_warmup_620.jsonl` | **Create** | 620-warmup source (5-domain balanced) |
| `cache/crag_repeat_v2/warmup_attrs.jsonl` | **Overwrite** | Decomposed attrs for 620 warmup qids |
| `cache/crag_repeat_v2/content_db.pkl` | **Overwrite** | ContentDB for 620 warmup qids' contexts |
| `cache/crag_repeat_v2/warmup/calibration_paras.jsonl` | **Overwrite** | 5,270 paraphrase rows |
| `cache/crag_repeat_v2/warmup/calibration_hn.jsonl` | **Overwrite** | 372 hn rows |
| `cache/crag_repeat_v2/test/test_paraphrase.jsonl` | **Overwrite** | 1,054 rows |
| `cache/crag_repeat_v2/test/test_hn.jsonl` | **Overwrite** | 372 rows |
| `cache/crag_repeat_v2/test/test_novel.jsonl` | **Overwrite** | 200 rows |
| `cache/crag_repeat_v2/summary.json` | **Overwrite** | 5-mode yield summary |
| `cache/crag_repeat_v2/audit/{paraphrase,hn,novel}_audit.json` | **Overwrite** | Per-mode audit trails |
| `cache/attrsc_warmup_v5.pkl` | **Create** | **NEW** Serialized warmup state (cache + learner), 10-50 MB |
| `scripts/build_attrsc_warmup_state.py` | **Create** | **NEW** Stage-6 driver: runs warmup injection once, saves pickle |
| `attrhc/cache/attrhc.py` | **Modify** | Add `__getstate__` / `__setstate__` (drop/restore `_thread.lock`) |
| `experiments/exp_v6v2_main.py` | **Modify** | Add `--warmup-state` flag to skip warmup injection when set |
| `docs/experiments/2026-06-15-v6v2-full-data-gen-results.md` | **Create** | Full-run results + comparison vs pilot |
| `CLAUDE.md` (Datasets section) | **Modify** | Update line "CRAG v6v2" with new counts |
| `docs/experiments/2026-06-08-v6v2-data-gen-results.md` | **Modify** | Add a "Scale-up to 620 warmup" addendum at the top |

### Files **not** touched (verified safe)

- `attrhc/` — all cache/retrieval code unchanged *except* the two-method addition
  in [attrhc/cache/attrhc.py](attrhc/cache/attrhc.py) for pickle support
- `experiments/exp_v6v2_main.py` runners — unchanged (only the CLI args)
- `scripts/gen_v6v2_data.py` — unchanged (parameterized via CLI flags, no edits needed)
- `scripts/build_v6v2_attrs.py` and `scripts/build_v6v2_content_db.py` — unchanged
- `deprecated/` — historical paths stay frozen

---

## Tasks

The plan has 5 tasks. Each is a discrete unit that produces verifiable output.

### Task 1: Extract and validate the Task 3 archive

**Files:**
- Create: `cache/crag_task3_raw/` (11 JSONL chunks, ~60 GB total)
- Create: `cache/crag_task3_extraction_log.txt`

- [ ] **Step 1.1: Verify the archive is intact**

```bash
ls -lh /root/crag_task_3_dev_v4.tar.bz2
file /root/crag_task_3_dev_v4.tar.bz2
bzip2 -t /root/crag_task_3_dev_v4.tar.bz2
```

Expected output: file size ~7.7 GB, `bzip2 compressed data`, `bzip2 -t` exits 0
(no corruption).

- [ ] **Step 1.2: Extract to cache/crag_task3_raw/**

```bash
mkdir -p cache/crag_task3_raw
nohup tar -xjf /root/crag_task_3_dev_v4.tar.bz2 -C cache/crag_task3_raw/ \
  > cache/crag_task3_extraction_log.txt 2>&1 &
TAR_PID=$!
echo "Extraction PID: $TAR_PID"
```

This is a single-threaded bz2 decompression of 7.7 GB → ~60 GB. Expected wall
time: **30-60 min** on a single core. The file is large; do **not** run with
`wait` in an interactive session — launch with nohup and check back.

- [ ] **Step 1.3: Verify extraction**

After `TAR_PID` exits, run:

```bash
ls -la cache/crag_task3_raw/crag_task_3_dev_v4/ | head -20
du -sh cache/crag_task3_raw/
```

Expected:
- 11 JSONL files named `crag_task_3_dev_v4_{0..10}.jsonl`
- Each ~5.5 GB (uncompressed)
- Total directory size: ~60 GB

- [ ] **Step 1.4: Spot-check schema consistency across chunks**

```bash
python3 -c "
import json
for chunk_idx in [0, 5, 10]:
    path = f'cache/crag_task3_raw/crag_task_3_dev_v4/crag_task_3_dev_v4_{chunk_idx}.jsonl'
    with open(path) as f:
        first = json.loads(f.readline())
    keys = sorted(first.keys())
    n_sr = len(first.get('search_results', []))
    sr_keys = sorted(first['search_results'][0].keys()) if n_sr else []
    print(f'chunk {chunk_idx}: top-level={keys}')
    print(f'             n_search_results={n_sr}, sr[0] keys={sr_keys}')
"
```

Expected: every chunk reports the same 10 top-level keys and the same 5
`search_results[0]` keys; `n_search_results=50` per row. (Confirmed by
exploration: the v4 Task 3 schema is identical across all 11 chunks.)

- [ ] **Step 1.5: Commit (if changes were committed) and tag a snapshot**

```bash
# cache/ is gitignored; just create a marker file for tracking
echo "$(date -Iseconds) Task 3 extracted, $(du -sh cache/crag_task3_raw/ | cut -f1)" \
  > cache/crag_task3_extraction_log.txt
```

No git commit needed — everything under `cache/` is gitignored. The
extraction log is a local artifact for reproducibility.

---

### Task 2: Build a ContentDB from the Task 3 corpus

**Files:**
- Create: `scripts/build_v6v2_content_db_v3.py` (new variant; or extend the existing one with a `--corpus-glob` flag)
- Create: `cache/crag_task3_content_db.pkl` (~7-10 GB)
- Create: `cache/crag_task3_content_db_stats.json` (doc count, attr coverage)

- [ ] **Step 2.1: Read the existing builder to understand the doc format**

```bash
head -100 scripts/build_v6v2_content_db.py
```

Confirmed from inspection: the existing builder expects a `search_results`
list per warmup qid and writes one `doc` per `(page_url, page_result)` pair,
with `doc.meta["attrs"]` populated from the warmup qid's decomposition. It
hard-codes the corpus path as `cache/crag_repeat_v2/warmup_attrs.jsonl`'s
sibling — we need a Task 3 variant.

- [ ] **Step 2.2: Add a `--corpus-glob` flag to the builder**

Open [scripts/build_v6v2_content_db.py](scripts/build_v6v2_content_db.py) and
add a flag:

```python
# In argparse section
p.add_argument("--corpus-glob",
               default="datasets/CRAG/data/crag_task_1_and_2_dev_v4.jsonl.bz2",
               help="Either a single .jsonl[.bz2] or a glob for Task 3 chunks")
# Replace the hard-coded open() with globbed iteration:
from glob import glob
import bz2
def _open_corpus(paths):
    for p in paths:
        if p.endswith(".bz2"):
            yield from bz2.open(p, "rt")
        else:
            yield from open(p)
```

This adds a single new flag, leaves the default (Task 1+2) untouched, and
adds ~5 lines. Existing VLDB dataset runs keep working without changes.

- [ ] **Step 2.3: Smoke-test the builder on 2 warmup qids**

```bash
python -m scripts.build_v6v2_content_db \
  --corpus-glob "cache/crag_task3_raw/crag_task_3_dev_v4/crag_task_3_dev_v4_0.jsonl" \
  --out cache/crag_task3_content_db_smoke.pkl \
  --n-warmup 2
```

Expected: pkl with ~2 qids × 50 pages = ~100 docs, each with `doc.meta["attrs"]`
populated. Size ~5-10 MB.

- [ ] **Step 2.4: Run the full ContentDB build**

This requires Task 3 to be extracted (Task 1 complete) and a full 620-warmup
attrs file to exist (Task 3 — but we can do this with the existing 200-warmup
attrs first as a smaller version, then re-run after Task 3).

```bash
nohup python -m scripts.build_v6v2_content_db \
  --corpus-glob "cache/crag_task3_raw/crag_task_3_dev_v4/crag_task_3_dev_v4_*.jsonl" \
  --attrs cache/crag_repeat_v2/warmup_attrs.jsonl \
  --out cache/crag_task3_content_db.pkl \
  > logs/build_task3_content_db.log 2>&1 &
echo "PID: $!"
```

Expected wall time: **1.5-3 hours** (620 qids × 50 pages × HTML parse +
attr attach; the I/O on ~60 GB of JSONL is the bottleneck).

- [ ] **Step 2.5: Verify doc count and coverage**

After the build finishes, run:

```bash
python -c "
import pickle, json
with open('cache/crag_task3_content_db.pkl', 'rb') as f:
    db = pickle.load(f)
print(f'docs: {len(db)}')
# Spot-check attr coverage
n_with_attrs = sum(1 for d in db if d.meta.get('attrs'))
print(f'docs with attrs: {n_with_attrs}/{len(db)}')
# Attr type distribution
from collections import Counter
attr_types = Counter()
for d in db:
    for a in (d.meta.get('attrs') or {}).keys():
        attr_types[a] += 1
print(f'attr type distribution: {dict(attr_types)}')
" | tee cache/crag_task3_content_db_stats.json
```

Expected:
- `docs` count: **22,000-30,000** (620 qids × 50 pages, ~70-95% unique)
- `docs with attrs`: ≥ 95% (attr-decomposition may fail on some pages; acceptable)
- `attr type distribution`: roughly balanced across entity / time / numeric / geo

- [ ] **Step 2.6: Commit the script change**

```bash
git add scripts/build_v6v2_content_db.py
git commit -m "feat(content_db): add --corpus-glob flag for Task 3 corpus"
```

---

### Task 3: Decompose all 620 warmup qids

**Files:**
- Overwrite: `cache/crag_repeat_v2/warmup_attrs.jsonl` (620 lines, ~2-3 MB)
- Create: `cache/CRAG_warmup_620.jsonl` (the input warmup source — 620 qids)

- [ ] **Step 3.1: Build the 620-warmup source file**

Following the VLDB dataset warmup-pool logic from
[docs/experiments/2026-06-08-v6v2-data-gen-results.md](docs/experiments/2026-06-08-v6v2-data-gen-results.md),
which derives warmup from `cache/crag_balanced/warmup.jsonl` (200 qids), we
need to scale to a 5-domain-balanced 620-warmup pool (music is the limiting
domain at 124 qids; `124 × 5 = 620`):

```bash
python -c "
import bz2, json, random
from collections import defaultdict

DOMAINS = ['finance', 'movie', 'open', 'sports', 'music']
WARMUP_TYPES = {'simple', 'simple_w_condition'}

# Load full CRAG v4
rows = []
with bz2.open('/root/datasets/CRAG/data/crag_task_1_and_2_dev_v4.jsonl.bz2', 'rt') as f:
    rows = [json.loads(l) for l in f]

# Filter to warmup-eligible
warmup_pool = [r for r in rows
               if r.get('question_type') in WARMUP_TYPES and r.get('answer')]

# Per-domain pool size
for dom in DOMAINS:
    n = sum(1 for r in warmup_pool if r['domain'] == dom)
    print(f'{dom}: {n}')

# 5-domain balanced selection, capped at music's 124
PER_DOMAIN = min(sum(1 for r in warmup_pool if r['domain'] == d) for d in DOMAINS)
print(f'Per-domain cap: {PER_DOMAIN}  =>  total: {PER_DOMAIN * len(DOMAINS)}')

rng = random.Random(42)
selected = []
for dom in DOMAINS:
    pool = [r for r in warmup_pool if r['domain'] == dom]
    rng.shuffle(pool)
    selected.extend(pool[:PER_DOMAIN])
rng.shuffle(selected)

# Convert to attrsc warmup format
out = []
for r in selected:
    out.append({
        'qid': str(r['interaction_id']),
        'question': r.get('query') or r.get('question') or '',
        'answers': [r.get('answer') or ''],
        'meta': {k: r[k] for k in ('domain', 'question_type', 'static_or_dynamic', 'split', 'query_time') if k in r},
    })

with open('cache/CRAG_warmup_620.jsonl', 'w') as f:
    for row in out:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')
print(f'Wrote {len(out)} warmup qids to cache/CRAG_warmup_620.jsonl')
"
```

Expected: 620 qids, balanced 124 per domain × 5 domains (music caps it). All
5 domains strictly equal.

- [ ] **Step 3.2: Re-run the decomposition with the 620-warmup attrs file**

```bash
nohup python -m scripts.build_v6v2_attrs \
  --warmup cache/CRAG_warmup_620.jsonl \
  --out cache/crag_repeat_v2/warmup_attrs.jsonl \
  > logs/build_v6v2_attrs_620.log 2>&1 &
echo "PID: $!"
```

Expected wall time: **3-5 min** for 620 qids (decomposition is local spaCy
+ dateparser + regex; no LLM).

- [ ] **Step 3.3: Verify attr coverage and 5-domain balance**

```bash
python -c "
import json
from collections import Counter
rows = [json.loads(l) for l in open('cache/crag_repeat_v2/warmup_attrs.jsonl')]
print(f'attrs rows: {len(rows)}')
domains = Counter(r['meta'].get('domain') for r in rows)
print(f'domain distribution: {dict(domains)}')
# Attr-type presence
attr_types = Counter()
for r in rows:
    for a in r.get('attrs', {}).keys():
        attr_types[a] += 1
print(f'attr type presence: {dict(attr_types)}')
"
```

Expected: 620 rows, 5-domain strictly equal (124 each), all 4 attr types
(entity / time / numeric / geo) represented with non-zero counts
(entity >> others, as expected for CRAG factoid QAs).

- [ ] **Step 3.4: Re-run ContentDB build against the 620 attrs (Task 2.4 redux)**

If Task 2.4 was run with the 200-warmup attrs (which it was, if executed
in order), repeat with the 620 attrs to get the full corpus. The output
file path and command are identical to Task 2.4; only the `--attrs` argument
changes (auto-loaded by default; the new attrs file at the default path is
picked up).

```bash
nohup python -m scripts.build_v6v2_content_db \
  --corpus-glob "cache/crag_task3_raw/crag_task_3_dev_v4/crag_task_3_dev_v4_*.jsonl" \
  --out cache/crag_task3_content_db.pkl \
  > logs/build_task3_content_db_full.log 2>&1 &
echo "PID: $!"
```

---

### Task 4: Run the 5-mode LLM data generator

**Files:**
- Overwrite: `cache/crag_repeat_v2/{warmup,test}/*.jsonl` (5 files, ~15 MB)
- Overwrite: `cache/crag_repeat_v2/summary.json`
- Overwrite: `cache/crag_repeat_v2/audit/{paraphrase,hn,novel}_audit.json`

- [ ] **Step 4.1: Pilot the generator on 5 warmup × 5 modes (sanity check)**

```bash
nohup python -m scripts.gen_v6v2_data \
  --warmup cache/CRAG_warmup_620.jsonl \
  --attrs cache/crag_repeat_v2/warmup_attrs.jsonl \
  --content-db cache/crag_task3_content_db.pkl \
  --out-dir /tmp/v6v2_pilot_5 \
  --n-warmup 5 \
  --n-warmup-paraphrase 5 \
  --n-warmup-hn 3 \
  --n-test-paraphrase 2 \
  --n-test-hn 2 \
  --n-test-novel 3 \
  --rpm 60 --sleep-s 1 \
  --model gpt-4.1-mini \
  > logs/v6v2_pilot_5.log 2>&1 &
```

Expected wall time: **~3-5 min** for the pilot. Verify:

```bash
ls -la /tmp/v6v2_pilot_5/warmup/ /tmp/v6v2_pilot_5/test/
cat /tmp/v6v2_pilot_5/summary.json
```

Expected: 5 paraphrase + 3 hn in warmup, 2 paraphrase + 2 hn + 3 novel in
test; `summary.json` lists per-mode `n_target`, `n_accepted`, `yield`.

- [ ] **Step 4.2: Launch the full 620-warmup run (background)**

```bash
nohup python -m scripts.gen_v6v2_data \
  --warmup cache/CRAG_warmup_620.jsonl \
  --attrs cache/crag_repeat_v2/warmup_attrs.jsonl \
  --content-db cache/crag_task3_content_db.pkl \
  --out-dir cache/crag_balanced_v2 \
  --n-warmup-paraphrase 10 \
  --n-warmup-hn 2 \
  --n-test-paraphrase 2 \
  --n-test-hn 2 \
  --n-test-novel 200 \
  --rpm 60 --sleep-s 1 \
  --model gpt-4.1-mini \
  > logs/v6v2_full_data_gen.log 2>&1 &
GEN_PID=$!
echo "Generation PID: $GEN_PID"
echo "Monitor: tail -f logs/v6v2_full_data_gen.log"
```

CLI flag rationale (target × yield):
- `--n-warmup-paraphrase 10` → 6,200 attempts (~85% yield → ~5,270 stored)
- `--n-warmup-hn 2` → 1,240 attempts (~30% yield → ~372 stored)
- `--n-test-paraphrase 2` → 1,240 attempts (~85% yield → ~1,054 stored)
- `--n-test-hn 2` → 1,240 attempts (~30% yield → ~372 stored)
- `--n-test-novel 200` → 200 attempts (~100% yield → 200 stored; full novel pool)

**Expected wall time: 1-2 hours** (3.1× the pilot's 9 hrs; gpt-4.1-mini
gives ~3× throughput of gpt-5.5). LLM cost: **$3.54** (see cost table in
[§ Motivation](#motivation--vldb-scale-targets)).

- [ ] **Step 4.3: Monitor and checkpoint**

```bash
# Every 15 min, check progress (this run is short)
tail -50 logs/v6v2_full_data_gen.log
wc -l cache/crag_repeat_v2/warmup/*.jsonl cache/crag_repeat_v2/test/*.jsonl
ps -p $GEN_PID && echo "still running" || echo "exited"
```

The generator writes **incrementally** to each output file (one row per LLM
response after audit), so `wc -l` mid-run gives live progress. The
`audit/{paraphrase,hn,novel}_audit.json` files also grow incrementally.

If the process dies (API rate limit, OOM, network), restart with the same
command — the script's per-mode checkpoint logic reuses already-written rows
and only re-attempts failed qids.

- [ ] **Step 4.4: Verify final counts and yield**

```bash
for f in cache/crag_repeat_v2/warmup/calibration_paras.jsonl \
         cache/crag_repeat_v2/warmup/calibration_hn.jsonl \
         cache/crag_repeat_v2/test/test_paraphrase.jsonl \
         cache/crag_repeat_v2/test/test_hn.jsonl \
         cache/crag_repeat_v2/test/test_novel.jsonl; do
  echo "$(wc -l < $f) $f"
done
cat cache/crag_repeat_v2/summary.json | python3 -m json.tool
```

Expected (within ±10% of projection, see [§ Risk Mitigation](#risk-mitigation)):

```
5270 cache/crag_repeat_v2/warmup/calibration_paras.jsonl
 372 cache/crag_repeat_v2/warmup/calibration_hn.jsonl
1054 cache/crag_repeat_v2/test/test_paraphrase.jsonl
 372 cache/crag_repeat_v2/test/test_hn.jsonl
 200 cache/crag_repeat_v2/test/test_novel.jsonl
```

Total: ~7,716 entries (vs the original 2,464 — 3.1× scale).

- [ ] **Step 4.5: Commit the data**

```bash
# data files are gitignored; commit only the audit/summary
git add cache/crag_repeat_v2/summary.json cache/crag_repeat_v2/audit/
# (these are inside cache/ which is gitignored — skip if true)
```

Verify in `.gitignore` whether `cache/` is excluded. If so, no commit
needed; if not, the data is large and should be excluded manually.

---

---

### Task 5: Validate, document, and update CLAUDE.md

**Files:**
- Create: `docs/experiments/2026-06-15-v6v2-full-data-gen-results.md`
- Modify: `docs/experiments/2026-06-08-v6v2-data-gen-results.md` (add scale-up addendum at top)
- Modify: `CLAUDE.md` (Datasets → CRAG v6v2 line)

- [ ] **Step 5.1: Run schema-level validation across all 5 output files**

```bash
python3 -c "
import json
from collections import Counter
files = {
  'warmup_paras':  'cache/crag_repeat_v2/warmup/calibration_paras.jsonl',
  'warmup_hn':     'cache/crag_repeat_v2/warmup/calibration_hn.jsonl',
  'test_paras':    'cache/crag_repeat_v2/test/test_paraphrase.jsonl',
  'test_hn':       'cache/crag_repeat_v2/test/test_hn.jsonl',
  'test_novel':    'cache/crag_repeat_v2/test/test_novel.jsonl',
}
for name, path in files.items():
    rows = [json.loads(l) for l in open(path)]
    print(f'{name}: {len(rows)} rows')
    # Check required keys
    for k in ('qid', 'question', 'answers', 'type'):
        n_with = sum(1 for r in rows if k in r)
        assert n_with == len(rows), f'{name} missing {k} in {len(rows)-n_with} rows'
    # Type distribution
    types = Counter(r.get('type') for r in rows)
    print(f'  types: {dict(types)}')
    # Original qid distribution (for paras/hn)
    if 'original_qid' in rows[0]:
        orig_qids = set(r['original_qid'] for r in rows)
        print(f'  unique original_qids: {len(orig_qids)}')
"
```

Expected: every file has 100% of required keys; `type` field matches the
stratum; `original_qid` distribution is roughly balanced across warmup qids
(for para/hn files).

- [ ] **Step 5.2: Compute per-stratum yield and write a results doc**

```bash
python3 << 'PYEOF'
import json
from collections import defaultdict
out = {}
files_targets = {
  'warmup_paraphrase': ('cache/crag_repeat_v2/warmup/calibration_paras.jsonl', 6200),
  'warmup_hn':         ('cache/crag_repeat_v2/warmup/calibration_hn.jsonl', 1240),
  'test_paraphrase':   ('cache/crag_repeat_v2/test/test_paraphrase.jsonl', 1240),
  'test_hn':           ('cache/crag_repeat_v2/test/test_hn.jsonl', 1240),
  'test_novel':        ('cache/crag_repeat_v2/test/test_novel.jsonl', 200),
}
for mode, (path, target) in files_targets.items():
    rows = sum(1 for _ in open(path))
    out[mode] = {'n_target': target, 'n_accepted': rows,
                 'yield': rows / target}
print(json.dumps(out, indent=2))
PYEOF
```

Save this output to use in the results doc.

- [ ] **Step 5.3: Write `docs/experiments/2026-06-15-v6v2-full-data-gen-results.md`**

Use the template from
[docs/experiments/2026-06-08-v6v2-data-gen-results.md](docs/experiments/2026-06-08-v6v2-data-gen-results.md)
as a base. Required sections:
- "Purpose" — the VLDB-scale motivation
- "Pipeline" — which scripts were run, in which order
- "Inputs" — the 620-warmup source + Task 3 content DB
- "Results" — the per-mode yield table from Step 5.2
- "Cost" — actual LLM spend (target $3.54 for gpt-4.1-mini)
- "Comparison vs pilot" — table of 200-warmup vs 620-warmup
- "Runtime" — actual wall times per stage
- "Findings" — any deviations from the projection (e.g. hn yield dropped to
  20% on scale, attr-decomposition failed on X qids, etc.)
- "Validation for VLDB" — confirm the 7.7K / 30-50K targets are met

- [ ] **Step 5.4: Add scale-up addendum to the pilot results doc**

Append to the top of
[docs/experiments/2026-06-08-v6v2-data-gen-results.md](docs/experiments/2026-06-08-v6v2-data-gen-results.md):

```markdown
> **Addendum (2026-06-15):** This 200-warmup run was scaled to 620 warmup
> (5-domain balanced) on 2026-06-15 as part of the VLDB-scale dataset
> construction. See [2026-06-15-v6v2-full-data-gen-results.md](2026-06-15-v6v2-full-data-gen-results.md)
> for the full-scale run results (3.1× dataset, 3-5× corpus, $3.54 LLM cost).
```

- [ ] **Step 5.5: Update `CLAUDE.md` (Datasets section)**

Find the "CRAG v6v2" line in the Datasets table of [CLAUDE.md](CLAUDE.md) and
update it. The current line reads:

```
- **CRAG v6v2** (`cache/crag_repeat_v2/`): 1983-entry warmup with separate
  calibration_paras / calibration_hn / test_paraphrase / test_hn / test_novel
  splits. Used by `experiments/exp_v7_main.py` for production v5 numbers.
```

Replace with:

```
- **CRAG Repeat v2** (`cache/crag_repeat_v2/`): 620-entry warmup
  (5-domain balanced from full CRAG simple+simple_w_condition pool, music
  caps at 124) with calibration_paras (5.3K) / calibration_hn (372) /
  test_paraphrase (1.1K) / test_hn (372) / test_novel (200) splits —
  **7,716 total entries**. ContentDB sourced from Task 3 archive
  (`crag_task_3_dev_v4.tar.bz2`, 50 pages/query, ~30-50K unique docs).
  Used by the VLDB-scale main run.
```

- [ ] **Step 5.6: Final commit**

```bash
git add docs/experiments/2026-06-15-v6v2-full-data-gen-results.md
git add docs/experiments/2026-06-08-v6v2-data-gen-results.md
git add CLAUDE.md
git commit -m "docs(data): record v6v2 620-warmup full-scale run (7.7K queries, 30-50K docs)"
```

---

### Task 6: Build & persist the warmup state (NEW)

**Motivation:** the CRAG Repeat v2 / VLDB dataset main experiment needs to inject 620 warmup entries
into the AttrSC cache (decompose, embed, insert, evict to capacity) and fit
a per-entry logistic learner on 5,270 calibration observations. This
warmup-injection step is **local CPU work — no LLM calls** — but still
costs ~5-10 minutes per run. If the user runs 12-system comparison +
ablations + threshold sweeps, that adds up. This task serializes the
resulting cache+learner state to disk so subsequent experiments with the
same dataset can skip warmup injection entirely.

**Files:**
- Create: `scripts/build_attrsc_warmup_state.py` (~80 lines; orchestrator)
- Create: `cache/attrsc_warmup_v5.pkl` (10-50 MB serialized state)
- Modify: `attrhc/cache/attrhc.py:115-125` (add `__getstate__` / `__setstate__`)
- Modify: `experiments/exp_v6v2_main.py:160-200` (add `--warmup-state` flag)

- [ ] **Step 6.1: Add pickle support to `AttrSC`**

Open [attrhc/cache/attrhc.py](attrhc/cache/attrhc.py), find the `__init__`
method (around line 110), and add `__getstate__` / `__setstate__` to drop
and restore the `_thread.lock` (which is the only non-picklable field):

```python
def __getstate__(self) -> dict:
    state = self.__dict__.copy()
    # `_lock` is a `_thread.lock` and cannot be pickled
    state.pop("_lock", None)
    return state

def __setstate__(self, state: dict) -> None:
    self.__dict__.update(state)
    # Re-create the lock on load; the lock is transient
    self._lock = threading.Lock()
```

This is the **only** cache-side change required. `PlanIndex`, `CacheEntry`,
and `PerEntryOnlineLearner` are already picklable (verified by quick
`pickle.dumps` round-trip).

- [ ] **Step 6.2: Add convenience `save_state` / `load_state` methods**

In the same file, add:

```python
def save_state(self, path: str | Path) -> None:
    """Serialize the entire cache (entries + PlanIndex + counters) to disk."""
    with open(path, "wb") as f:
        pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

@classmethod
def load_state(cls, path: str | Path) -> "AttrSC":
    """Load a previously-saved AttrSC instance."""
    with open(path, "rb") as f:
        cache = pickle.load(f)
    return cache
```

- [ ] **Step 6.3: Create `scripts/build_attrsc_warmup_state.py`**

This is a thin orchestrator that mirrors the warmup-injection logic from
[experiments/exp_msmarco_balanced.py:711-822](experiments/exp_msmarco_balanced.py#L711-L822)
but persists the result:

```python
"""Build & persist AttrSC warmup state for the v6v2 dataset.

Runs the gold-warmup injection once and saves the populated cache +
learner to a single pickle. Subsequent experiments can load the state with
`AttrSC.load_state(path)` and skip the warmup-injection cost (~5-10 min).

Usage:
    python -m scripts.build_attrsc_warmup_state \\
        --warmup-base   cache/crag_repeat_v2/warmup_base.jsonl \\
        --calib-paras   cache/crag_repeat_v2/warmup/calibration_paras.jsonl \\
        --calib-hn      cache/crag_repeat_v2/warmup/calibration_hn.jsonl \\
        --capacity      200 \\
        --out           cache/attrsc_warmup_v5.pkl
"""
from __future__ import annotations
import argparse, json, logging, time
from pathlib import Path

from attrhc.cache.AttrSC import AttrSC
from attrhc.cache.online_learner import PerEntryOnlineLearner
from attrhc.decompose.rule_based import RuleBasedDecomposer
from attrhc.encoders.bge import BGESmallEncoder
from experiments.exp_msmarco_balanced import _inject_warmup_with_calibration
from experiments.common import _build_attrhc_entry  # may need to add if missing

log = logging.getLogger(__name__)


def _load_warmup_set(base: str, paras: str, hn: str) -> list[dict]:
    """Merge warmup base + calibration paras + calibration hn into one list,
    matching the format expected by _inject_warmup_with_calibration."""
    out: list[dict] = []
    with open(base) as f:
        for line in f:
            r = json.loads(line)
            r["type"] = "original"
            r["priority"] = "original"
            r["src_qid"] = r["qid"]
            out.append(r)
    with open(paras) as f:
        for line in f:
            r = json.loads(line)
            r["type"] = "paraphrase"
            r["priority"] = "derived"
            r["src_qid"] = r.get("original_qid", r["qid"])
            out.append(r)
    with open(hn) as f:
        for line in f:
            r = json.loads(line)
            r["type"] = "hard_neg"
            r["priority"] = "derived"
            r["src_qid"] = r.get("original_qid", r["qid"])
            out.append(r)
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--warmup-base", required=True)
    p.add_argument("--calib-paras", required=True)
    p.add_argument("--calib-hn", required=True)
    p.add_argument("--capacity", type=int, default=200)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    log.info("Loading warmup set...")
    warmup_set = _load_warmup_set(args.warmup_base, args.calib_paras, args.calib_hn)
    log.info("Warmup set: %d rows (originals + paras + hn)", len(warmup_set))

    log.info("Loading encoder + decomposer...")
    text_enc = BGESmallEncoder()
    decomposer = RuleBasedDecomposer()

    log.info("Building AttrSC cache (capacity=%d)...", args.capacity)
    cache = AttrSC(max_capacity=args.capacity, sim_threshold=0.85)
    learner = PerEntryOnlineLearner()

    t0 = time.perf_counter()
    qid_to_entry_id = _inject_warmup_with_calibration(
        cache, decomposer, text_enc, warmup_set, learner
    )
    elapsed = time.perf_counter() - t0
    log.info("Warmup injection done in %.1fs: cache.size=%d", elapsed, len(cache.entries))

    log.info("Persisting state to %s", args.out)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cache.save_state(out)
    log.info("State saved. Subsequent experiments can use: --warmup-state %s", out)


if __name__ == "__main__":
    main()
```

Expected wall time: **5-10 minutes** on CPU (BGE embeddings of ~620 originals
+ 5,642 derived queries + learner fit on 5,270 observations). No LLM calls.

- [ ] **Step 6.4: Add `--warmup-state` flag to the experiment harness**

In [experiments/exp_v6v2_main.py](experiments/exp_v6v2_main.py), add a new
argparse flag:

```python
p.add_argument("--warmup-state", default=None,
               help="Path to a pre-built warmup state pickle. If provided, "
                    "skips warmup injection and loads the cache directly.")
```

Then in the experiment setup, gate the warmup-injection block:

```python
if args.warmup_state:
    log.info("Loading warmup state from %s", args.warmup_state)
    cache = AttrSC.load_state(args.warmup_state)
    learner = PerEntryOnlineLearner()  # learner is re-loaded with cache state
else:
    log.info("Injecting warmup (no --warmup-state provided)...")
    cache, learner = _build_warmup_in_block(args, ...)
```

The cache state (entries + PlanIndex + lookup count) round-trips through
pickle. The per-entry learner state lives on the entry objects
(`learner_observations`, `learner_coefs`, `learner_pending`), so it is
**already** restored by `AttrSC.load_state`. Only the population-level
`learner._pop_coefs` is lost on a default `PerEntryOnlineLearner()` — call
`learner.fit_all_after_warmup(cache)` after load to re-fit it (it's a
5-second local call).

- [ ] **Step 6.5: Run the warmup state builder once**

```bash
# First, concatenate warmup base + calibration paras + calibration hn into
# the input the script expects (warmup_base.jsonl is just warmup.jsonl with
# type='original' added — copy from cache/crag_balanced/warmup.jsonl):
cp cache/crag_balanced/warmup.jsonl cache/crag_repeat_v2/warmup_base.jsonl

# Build the state
nohup python -m scripts.build_attrsc_warmup_state \
  --warmup-base cache/crag_repeat_v2/warmup_base.jsonl \
  --calib-paras cache/crag_repeat_v2/warmup/calibration_paras.jsonl \
  --calib-hn    cache/crag_repeat_v2/warmup/calibration_hn.jsonl \
  --capacity    200 \
  --out         cache/attrsc_warmup_v5.pkl \
  > logs/build_warmup_state.log 2>&1 &
```

Expected wall time: **5-10 min**. Verify:

```bash
ls -lh cache/attrsc_warmup_v5.pkl
python3 -c "
import pickle
with open('cache/attrsc_warmup_v5.pkl', 'rb') as f:
    cache = pickle.load(f)
print(f'Loaded cache: {len(cache.entries)} entries, '
      f'{cache._lookup_count} lookups so far')
print(f'PlanIndex type: {type(cache.index).__name__}')
"
```

Expected: 10-50 MB pickle, ~200 entries (after `_dropout` to capacity=200),
PlanIndex has them, learner per-entry state round-trips.

- [ ] **Step 6.6: Smoke-test the experiment with the loaded state**

```bash
# Quick run with one config to verify the state loads + serves correctly
python -m experiments.exp_v6v2_main \
  --warmup-state cache/attrsc_warmup_v5.pkl \
  --crag-dir cache/crag_balanced_v2 \
  --db-cache cache/crag_task3_content_db.pkl \
  --threshold 0.85 \
  --capacity 200 \
  --configs attrsc_adaptive \
  --out /tmp/v6v2_state_smoke \
  --backend openai_compat --model gpt-4.1-mini
```

Expected: experiment starts ~5-10 min faster than a fresh run (no warmup
injection), and lookup behavior is identical (same per-entry thresholds).

- [ ] **Step 6.7: Commit the warmup state feature**

```bash
git add attrhc/cache/attrhc.py
git add scripts/build_attrsc_warmup_state.py
git add experiments/exp_v6v2_main.py
git commit -m "feat(cache): add save/load state for warmup injection (skip on re-runs)"
```

---

## Validation Criteria

A run is considered successful if **all** of the following hold:

| Criterion | Threshold |
|---|---|
| `warmup/calibration_paras.jsonl` rows | ≥ 4,500 (target 5,270, ≥85% of 5,270) |
| `warmup/calibration_hn.jsonl` rows | ≥ 280 (target 372, ≥75% of 372) |
| `test/test_paraphrase.jsonl` rows | ≥ 900 (target 1,054) |
| `test/test_hn.jsonl` rows | ≥ 280 (target 372) |
| `test/test_novel.jsonl` rows | ≥ 180 (target 200) |
| `crag_task3_content_db.pkl` docs | ≥ 20,000 |
| `summary.json` exists and is valid JSON | yes |
| `audit/{paraphrase,hn,novel}_audit.json` all present | yes |
| Every row has `qid`, `question`, `answers`, `type` | 100% |
| Para / hn rows have valid `original_qid` linking to a warmup qid | 100% |
| Novel rows have non-empty `question` and `answers` | 100% |
| `cache/attrsc_warmup_v5.pkl` exists and loads cleanly | yes (Task 6) |
| `cache/attrsc_warmup_v5.pkl` size | 10-50 MB |
| `AttrSC.load_state(...).entries` count | ~ capacity (200 by default) |
| Per-entry learner observations round-trip | yes (smoke test) |

If any criterion fails, the run is partial — the doc should clearly mark
which strata under-delivered and why.

---

## Risk Mitigation

### R1: 5-domain balance caps warmup at 620 (RESOLVED)

**Decision (2026-06-15):** use **620 (5-domain balanced)**. The full
warmup pool has `min(per-domain size) = 124` (music); strict balance gives
`124 × 5 = 620`. This is the new default throughout the plan. Domain
balance is essential for the VLDB ablation tables (5-domain recall
comparison) and music being the smallest pool is the binding constraint.

If a follow-up wants to scale beyond 620, the only way is to relax domain
balance (e.g. cap at 200 per domain for the four large domains and accept
music=124). Not recommended for v1.

### R2: hn yield drops further at scale (was 30% in pilot)

The pilot at 200 warmup achieved 30% hn yield. At 620 warmup, the LLM may
struggle with the larger prompt context, and the rate of "different answer
but same attrs except one swapped" generation may drop. A drop to 20% yield
would still produce ~248 warmup hn and ~248 test hn (passing the 280/280
thresholds in [Validation Criteria](#validation-criteria)) but the runtime
would grow proportionally.

**Mitigation:** monitor `n_accepted / n_target` per hn mode in
`audit/hn_audit.json` after the first 100 qids. If yield < 20% by then,
kill the run and either:
- Lower `--n-warmup-hn` and `--n-test-hn` from 2 to 1 (halving the cost)
- Or accept the lower volume and adjust the final doc accordingly

### R3: ContentDB build runs out of memory at 60 GB

Loading the full 60 GB Task 3 corpus into a single Python process to build
the ContentDB can OOM on machines with < 64 GB RAM. The current
[scripts/build_v6v2_content_db.py](scripts/build_v6v2_content_db.py) reads
in a streaming fashion, but the spaCy + BGE embedding steps may hold
intermediate state.

**Mitigation:** if OOM occurs, process the 11 chunks in two batches (chunks
0-5 and 6-10), writing each to a separate `.pkl` and merging in a final
step. Add a `--chunk-range` flag (0-10) to the builder; default 0-10.

### R4: LLM runtime fragility (RESOLVED)

With gpt-4.1-mini at 620 warmup, the data-generation run is **1-2 hours**
(not 30-60 hours). A tmux/screen session is no longer strictly necessary;
a background `nohup` process with a few check-ins is sufficient.

**Mitigation:** the gen_v6v2_data.py script's per-mode checkpoint logic
still handles restarts (already-written rows are skipped on re-run). If
the run dies, the partial output is still usable (see partial-run
criteria in [Validation Criteria](#validation-criteria)).

### R5: Task 3 extraction fills the disk (REVISED)

60 GB of extracted JSONL plus ~3 GB of ContentDB (smaller, 620 qids × 50
pages × ~70% unique ≈ 22-30K docs) plus existing data (~5 GB). Total
cache/ growth: **~70 GB**. Verify disk space before Task 1.2:

```bash
df -h cache/
```

If `Available < 75 GB`, consider extracting to a different filesystem
(`/data/` or `/scratch/`) and symlinking `cache/crag_task3_raw/`.

### R6: Warmup state pickle breaks across AttrSC code changes

If `attrhc/cache/attrhc.py` or `CacheEntry` schema changes after a state
pickle is saved, loading the old pickle will fail with `AttributeError`
or worse (silent corruption).

**Mitigation:** include the AttrSC version + dataset version in the pickle
filename, e.g. `cache/attrsc_warmup_v5_620_20260615.pkl`. On load, verify
the `attrhc.__version__` (added in this task) matches the saved version;
warn-and-skip if mismatched rather than crashing.

---

## Timeline

| Stage | Task | Wall time | Cumulative | LLM cost |
|---|---|---:|---:|---:|
| 0 | Setup, file inspection | 30 min | 0.5 hr | $0 |
| 1 | Task 3 extraction | 30-60 min | 1-2 hr | $0 |
| 2 | ContentDB build (smoke + full) | 2-3 hr | 3-5 hr | $0 |
| 3 | Warmup decomposition (620) | 3-5 min | 3-5 hr | $0 |
| 4 | Data generation (5 modes) | 1-2 hr | 4-7 hr | **$3.54** |
| 5 | Validation + docs | 1-2 hr | 5-9 hr | $0 |
| 6 | Build warmup state pickle | 5-10 min | 5-9 hr | $0 |
| **Total one-time setup** | | | **5-9 hr** | **$3.54** |
| Per experiment run after that | (load + 12 systems) | 1-2 hr | — | depends on configs |

**The bulk of the work is now one-time:** 5-9 hours of build + $3.54 LLM
cost. Each subsequent experiment reuses `cache/attrsc_warmup_v5.pkl` and
runs in 1-2 hours (vs the original 3-4 hours with warmup injection).
For 10 experiment runs, this saves **10-20 hours** of repeated CPU work.

---

## Related Documents

- [docs/AttrSC_design_v5.md](docs/AttrSC_design_v5.md) — current production
  AttrSC spec (v5, 2026-06-10)
- [docs/cache_eviction_theory.md](docs/cache_eviction_theory.md) — lookup-
  aligned eviction (per-insert path)
- [docs/retrieval_theory.md](docs/retrieval_theory.md) — typed AND-filter
  retrieval (RAG path)
- [docs/experiments/2026-06-08-v6v2-data-gen-pilot.md](docs/experiments/2026-06-08-v6v2-data-gen-pilot.md) —
  pilot at 5 warmup
- [docs/experiments/2026-06-08-v6v2-data-gen-results.md](docs/experiments/2026-06-08-v6v2-data-gen-results.md) —
  full pilot at 200 warmup (the run this plan scales up)
- [scripts/run_v6v2_pipeline.sh](scripts/run_v6v2_pipeline.sh) — the
  3-stage pipeline driver that orchestrates Tasks 0-4

---

## Two-Stage Workflow (overview)

This plan implements a deliberate two-stage workflow so the dataset build
and warmup injection are **paid for exactly once**, then reused across all
subsequent experiments:

### Stage 1 — One-time dataset + warmup state build (Tasks 1-6)

```bash
# All 6 tasks run in sequence; cumulative ~5-9 hr wall time, $3.54 LLM cost
python -m scripts.gen_v6v2_data  --warmup cache/CRAG_warmup_620.jsonl ...   # Task 4
python -m scripts.build_attrsc_warmup_state \
  --warmup-base cache/crag_repeat_v2/warmup_base.jsonl \
  --calib-paras cache/crag_repeat_v2/warmup/calibration_paras.jsonl \
  --calib-hn    cache/crag_repeat_v2/warmup/calibration_hn.jsonl \
  --out         cache/attrsc_warmup_v5.pkl                                    # Task 6
```

Output:
- 5 dataset files in `cache/crag_repeat_v2/`
- `cache/attrsc_warmup_v5.pkl` — 10-50 MB serialized state

### Stage 2 — Many experiment runs (each ~1-2 hr, $0 LLM cost)

```bash
# Each experiment loads the pre-built state and skips warmup injection
python -m experiments.exp_v6v2_main \
  --warmup-state cache/attrsc_warmup_v5.pkl \
  --crag-dir cache/crag_balanced_v2 \
  --db-cache cache/crag_task3_content_db.pkl \
  --threshold 0.85 --capacity 200 \
  --configs attrsc_adaptive,v5_full,v5_tier1_only,... \
  --out results/run_N
```

Saves **5-10 min per run** by skipping:
- 620 × spaCy decomposition
- 5,642 × BGE embedding (warmup + calibration paras + hn)
- 5,270 × learner observation update + `fit_all_after_warmup`

For a 12-system comparison run, this is **~5-10 min saved × 1 = 5-10 min**.
For 10 such runs (config sweep, ablation, capacity sweep), this is
**50-100 min saved**. More importantly, the dataset cost is **paid once**
and never re-incurred.

### When the state needs to be rebuilt

Rebuild `cache/attrsc_warmup_v5.pkl` if any of:
- The dataset schema changes (Tasks 1-5 rerun)
- The AttrSC cache class changes (e.g. `__init__` signature, new eviction
  policy) — version check in Step 6.1 will catch this
- The `PerEntryOnlineLearner` fit algorithm changes
- The `--capacity` value in Task 6 differs from what experiments use
  (the cache is post-eviction, so capacity matters)

For routine re-runs with the same dataset and code: **do not rebuild**.
Just point `--warmup-state` at the existing pickle.

---

## Open Questions for the User (RESOLVED 2026-06-15)

All previously-open questions are now resolved:

| # | Question | Decision |
|---|---|---|
| 1 | R1: 620 (balanced) or 1,161 (unbalanced)? | **620** (5-domain balanced) |
| 2 | R2: Lower hn target if yield < 20%? | **Yes**, drop to 1 if so (per-mode) |
| 3 | R5: Disk space available? | Verify ≥ 75 GB free before Task 1.2 |
| 4 | LLM model: gpt-4.1-mini or gpt-5.5? | **gpt-4.1-mini** ($3.54 total) |
| 5 | Reuse pilot's 1658 paras? | No need; per-mode checkpoint skips re-generation automatically |
| 6 | Two-stage workflow with state cache? | **Yes** (Tasks 6 added) |
| 7 | Warmup state format: single pickle vs sharded? | **Single pickle** |

No further questions before launching Task 4. The 1-2 hour data-generation
run is short enough to monitor manually; partial-run criteria in
[Validation Criteria](#validation-criteria) cover any mid-run interruptions.
