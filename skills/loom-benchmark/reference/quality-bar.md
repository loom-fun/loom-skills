# Quality bar for Loom-generated kernels and models

This bar applies to every model and every GPU, whatever the setup: a single Windows or Linux machine with one GPU or APU,
DevLab, or a fleet campaign.
- **What the agent runs** is in `SKILL.md` §1 (gates), `loom-optimize` (the loop) and `loom-port-llm` (when a port is done).
- **This file** says what those checks have to establish, and which bar a change must clear before it becomes a default
  path.

## 1. Principles

1. **Compare against a slower path you trust.**
   - Candidates:
     - a serial schedule;
     - a scalar or reference kernel;
     - f32 internals;
     - a freshly started server;
     - llama.cpp;
     - an f32/f64 reference.
   - A change that claims to be exact must be identical to it.
   - Any other change must pass the numeric bar (§3).
2. **Invariants are identities with zero tolerance.**
   - The same request with the same seed gives the same bits regardless of:
     - what the server served before;
     - how the prompt was chunked or cached;
     - timing;
     - whether drafting is on, when the package's drafting is exact by design.
   - A feature that is switched off compiles to the same programs as before it existed.
   - Near-ties are accepted only against an independent engine (the golden gate), never between two Loom paths.
3. **Test the edges on purpose.**
   - Boundaries: tile, chunk, window, ring, page, prefill/GEMM thresholds, partial tiles, zero length.
   - Workloads: long context, multi-turn, tool calls, images, concurrent streams, cancellation.
   - Hostile conditions: poisoned memory and perturbed timing.

Supporting rules:
- **Compare where an error is born.** Check kernels on their f32 accumulators or intermediates, not only the rounded f16
  output: a one-ulp f32 difference can round away in f16 on most rows and still flip a near-tie later. Check models on
  full-vocabulary logits where an instrument exists, and on tokens otherwise.
- **Masked data must not matter.** Garbage or NaN placed in masked or out-of-range positions must leave every output
  unchanged. Matrix units can return a different result when they are fed nonzero data paired with a zero weight.
- **A check that cannot run is not a pass.** Report CANNOT, and say what is missing.
- **Evidence is an artifact.** "Exact", "lossless" and "verified" need a log or JSON path that someone opened, not a summary
  line.
- **Never loosen.** Thresholds only tighten, goldens are never re-recorded to accept a change, and a lossy mode stays off
  by default.

## 2. Bug classes and the checks that catch them

| Class | Typical cause | Checks |
|---|---|---|
| Ordering and races | two launches of one `command.concurrent` region touch the same buffer; the region orders nothing, launches inside one `scf.if` arm included | static: `loom-optimize/conc_lint.py` (an unordered reader and writer of one buffer is an error). Dynamic: history/timing check (§4), and a build with concurrent regions serialised must give the same logits |
| Out-of-bounds and tail rows | padded rows store through a clamped index and overwrite a live row; a partial tile reads past the end | kernel tests at sizes that are not multiples of the tile or threshold and at exact multiples, with outputs pre-filled with a sentinel; rows past the live range must still hold the sentinel |
| Numerics that look exact but are not | a twin kernel with a different tile span, approximate math in one of two paths, a different reduction order | kernel parity on f32 intermediates, bitwise for exact claims; masked-operand invariance; the same input rows at different tile offsets |
| State leaking across requests | slot, ring, recurrent or scratch state reused without reset | drafted == undrafted (§4); history/timing check: fresh vs after unrelated traffic vs prefix cache off; a follow-up turn served from the prefix cache vs served cold |
| Config and packaging defaults | a default that breaks a real client; a packaged file that fails its schema | schema validation of packaged files; a real-client smoke test (an agent session that compacts without `max_tokens`, Lemonade, images) before publishing |
| Context-dependent behaviour | a drafter or kernel that only regresses at long context | quality and speed checks across the context range the card claims |

## 3. The numeric bar: promoting a non-exact change to a default path

A change whose output is not bitwise identical to the exact build passes all of these before it becomes a default:

| Check | Pass |
|---|---|
| op error vs an f32/f64 reference, on uneven shapes around chunk boundaries | NMSE ≤ 1e-7, all outputs finite |
| decode | drafted == undrafted (§4); decode itself stays bitwise |
| prefill split | a prompt prefilled in one pass vs split at a cache/chunk boundary gives identical rows |
| all-position logits on a fixed corpus of ≥ 2,000 positions (docs, code, chat, tool calls, one long prompt), against the exact build | mean KLD ≤ max(5e-4, 4 × floor); median ≤ max(2e-4, 4 × floor); top-1 ≥ 98.5% overall and ≥ 99.5% where the reference leads by > 1 logit; the paired-bootstrap 95% CI of the NLL change includes 0, overall and per category |
| greedy on ≥ 50 fixed prompts (256 tokens to 16k of prefill) | identical, except divergences where the reference leads by < 0.25 logit, each one listed |
| tool / agent fixtures at T=0 | no fixture fails that passes on the exact build |
| task backstop | GSM8K (pinned test split) within 3 points of the reference, plus one long-context eval |

- **The floor** is the exact build compared with itself under a different prefill split. Measure it first. A floor of 0
  means the absolute values apply.
- **Thresholds are the same for every model.** The one exception is a checkpoint whose weights were modified (grafted or
  requantized). It passes a one-time relative bar against the unmodified checkpoint, and the kernel/runtime bar above stays
  unchanged, measured against its own exact build.
- **Origin of the numbers.** They follow merged llama.cpp practice (NMSE 1e-7 for f32 ops in `test-backend-ops`; a merged
  chunked delta-net kernel at mean KLD 4.6e-4 and top-1 98.8%), ExLlamaV3's logit-agreement and greedy-equivalence tests
  (4× noise floor, confident positions, 0.25-logit near-ties), and functional fixtures, which caught a tool-call regression
  that aggregate KL missed.

## 4. Identities every package keeps

| Identity | How to check |
|---|---|
| drafted == undrafted, seed for seed, for packages whose drafting is exact by design | `spec_check.py compare --strict` (`gates.sh` `SPEC_STRICT=1`): any difference fails, and the drafting run must have proposed tokens. Other packages keep the near-tie rule documented in `spec_check.py` |
| fresh == after unrelated traffic == prefix cache off == perturbed timing | `history_check.py`: `fresh`, `dirty` (no pause after the traffic), `nocache` and `gaps` arms, then `compare`. Arms that keep the cache on must show prefix-cache hits on repeated prompts, and the `nocache` arm must show none; otherwise the arm is CANNOT. Turning the prefix cache off moves epoch timing even on a fresh server, and is the cheapest trigger for a race |
| batch invariance (a request's output does not depend on what shares its batch) | not promised by default. `history_check.py`'s `batch` arm measures it; `compare --batch-invariant` makes it a failure for a package that promises it. Measured on one hybrid MoE package: greedy output changed under concurrency, while every history arm matched |
| alone == repeated | `determinism.py`, and the consistency gate |
| knob off == previous build | program text or hash equality of the default build |
| masked garbage == masked zero; run == re-run after re-poisoning | kernel tests (§5) |

## 5. Kernel tests that hold the bar

Extend the A/B case from `loom-optimize/ab_kernel.py` as follows:
- **Exact claims compare bitwise** (`atol(0.0) rtol(0.0)`). Where the kernel rounds to f16, also expose the f32 value
  before rounding as an extra output in a test copy of the kernel, and compare that too.
- **Fill outputs and scratch with a sentinel** (a large finite value such as 777.0, or a NaN pattern) instead of zero. After
  the run, check that rows outside the live range still hold it. Run twice with two different fills: the outputs must be
  identical.
- **Fill masked positions with random finite data and with NaN, and compare against a zero fill.** Masked positions are
  padding rows, keys with zero attention weight, positions past a span or window, and inactive experts.
- **Derive shapes from the model config.**
  - Sizes: t = 1, tile − 1, tile, tile + 1, a threshold ± 1, a partial last tile, and the full context.
  - Positions: 0, window − 1, window, window + tile, ring size, chunk boundaries, and the last position.
  - Serving-shaped epochs: mixed prompt, decode and verify spans.
- **Repeat each case after re-poisoning, and keep the reference comparison.** A repeat check alone passes on stale memory.
- **Keep the negative control** that asserts the output differs from its fill.

## 6. When to run what

| When | Run | Cost |
|---|---|---|
| every build | `conc_lint.py`; the compile report and budgets | CPU, seconds |
| every kept change | kernel tests for the kernels that changed; `gates.sh LEVEL=dev`; a quick history check (`fresh` and `nocache` arms) | a few GPU-minutes (all five `history_check.py` arms took about 9 minutes for a 35B-class MoE at 32k on one Strix Halo) |
| before publishing, or once per session of kept changes | `gates.sh LEVEL=full`; every `history_check.py` arm; the §3 bar if any kept change is non-exact | the long run; once, not per change |

## 7. One GPU, Windows or Linux, a limited token budget

The bar is the same for everyone. On a small setup, the expensive checks run less often, and anything that was not run is
labelled.
- **Platforms.** The scripts are Python, and the servers start through `loom-setup/scripts/serve.sh`, which runs on Linux and
  in Git Bash on Windows. Many users drive Loom from Windows, so check that a new check runs there too.
- **Static checks first, on every build.** `conc_lint.py` needs no GPU.
- **One model resident at a time.**
  - The checks start their servers one after another: drafting off, then on; fresh, then the cache-off copy.
  - llama.cpp references are recorded first and then stopped.
  - Cached references (keyed by GGUF and package hash) are reused instead of re-recorded.
- **Kernel tests are cheap.** They take milliseconds of GPU per case; the cost is CPU compile time.
- **Run the long tier once,** before publishing.
- **Spend few agent tokens.** Every check prints one summary line and writes JSON. Read the summary; on FAIL read the
  JSON's first divergence (or `repro`), not the logs. Verdicts are mechanical (PASS, FAIL or CANNOT), and no subagent is
  needed.
- **Say what was not run.** A card or report states which tiers ran, e.g. "static + per-change checks; long tier not run".

## 8. Escaped bugs

A bug found after the checks passed is fixed only once:
- a check that fails on it exists;
- a mutation fixture (the buggy IR, kernel or request sequence) proves that check fails;
- the cause is written down: class (§2), root cause, which check should have caught it, and why it didn't.

A loom-kb fact describing a numerical or ordering hazard names the check that guards it.
