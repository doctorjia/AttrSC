# GenCache baseline reproduction

The `gencache` experiment configuration reproduces the generative caching
path from Chakraborty et al., *Generative Caching for Structurally Similar
Prompts and Responses* (NeurIPS 2025). It is an evaluation baseline and does
not change the standalone AttrSC production boundary.

## Implemented path

`baselines/gencache/` implements all three stages of GenCache:

1. **Cluster database.** Prompt/response exemplars are grouped only when both
   prompt cosine exceeds `T_p` and response cosine exceeds `T_r`.
2. **Bootstrap / CodeGenLLM.** The modified default (`nu=1`) stores the first
   exemplar as a deterministic constant-response bootstrap program behind the
   cluster-similarity guard. Once the cluster grows, the model replaces that
   bootstrap with a restrictive prompt-structure guard and a Python program
   that maps an input prompt to a newly constructed response.
3. **ValidLLM.** The candidate program is executed on every guard-matching
   exemplar. ValidLLM returns one binary semantic-equivalence judgment per
   output. The program is stored only when at least a `gamma` fraction passes.
   Otherwise its reason is fed back to CodeGenLLM for reflection and retry.

At lookup, prompt similarity selects a cluster. A hit requires a stored
program, a positive guard result, and a successful program execution with a
non-empty result other than the `None`/`null` failure sentinel. The wrapper
does not return the database value directly; single-example mode executes its
bootstrap program. Set `nu=4` to reproduce the original synthesis prerequisite.

## Reproduction defaults

| Parameter | CLI flag | Default |
|---|---|---:|
| Prompt threshold `T_p` | `--gencache-prompt-sim` | `0.8` |
| Response threshold `T_r` | `--gencache-output-sim` | `0.75` |
| Minimum exemplars `nu` | `--gencache-min-examples` | `1` |
| Validation fraction `gamma` | `--gencache-gamma` | `0.5` |
| Code-generation attempts `rho` | `--gencache-max-reflections` | `30` |

The experiment's configured generation backend fills both the CodeGenLLM and
ValidLLM roles, matching the paper's use of the same GPT-4o model family for
both roles. The roles remain separate objects and their calls/token use are
tracked independently. Per-query program-generation token deltas are emitted
through `pre_gen_prompt_tokens` and `pre_gen_completion_tokens`.

## Program execution guard

Upstream writes generated code to `runnable_code.py` and invokes Python
directly. This reproduction preserves the command-line program contract but
adds deterministic safety controls: AST validation, a small standard-library
import allow-list, isolated Python mode, a fresh temporary working directory,
a minimal environment, a timeout, and an output-size limit. Any rejected,
timed-out, failing, or sentinel-producing program becomes a cache miss.

## Implementation index

- `baselines/gencache/gencache_wrapper.py` — cluster lifecycle, synthesis
  trigger, validation retries, lookup, and accounting.
- `baselines/gencache/program_cache.py` — CodeGenLLM, ValidLLM, source parsing,
  validation schema, and guarded program execution.
- `experiments/exp_msmarco_balanced.py` — dataset-independent GenCache runner.
- `experiments/exp_crag_main.py`, `experiments/exp_v7_main.py` — GenCache
  parameter wiring for the retained legacy experiment harnesses.
- `tests/test_gencache.py` — program generation, reflection, validation, guard,
  execution, and non-answer-reuse regression tests.

## Primary references

- [Official GenCache repository](https://github.com/sarthak-chakraborty/GenCache)
- [NeurIPS 2025 paper](https://openreview.net/forum?id=MHGViOjZ27)
