# Review: the checklist for every change to the skills

Every reviewer, human or agent, applies this checklist to every PR that changes `skills/`, `AGENTS.md` or a workflow. The principles
it enforces are in `method/decisions.md` "Principles", which this file does not restate. Read the diff, not the author's summary.
A failed item gets its action as a review comment; the PR merges only when every item passes.

The deterministic part runs first, and in CI as check 5 of `fleet/scope_lint.py`: `python3 skills/loom-kb/kb.py lint --base origin/main` fails on
dates, run ids, job URLs, history words (`previously`, `used to`, `superseded`, `we tried`, `as of`, `(was X)`, campaign and lane
names) and unconditioned verdicts in the skills/ markdown lines the PR adds. It cannot read meaning, so the checklist below
still applies to every line.

## Principle 1: nothing is gospel

| Check | Action |
|---|---|
| A measured result (a lost A/B, `did not help`, a stop reason, an SDK limit) is stated without the device, shapes, design and SDK it was measured on | Rewrite with those conditions and the number. If they are unknown, delete it. |
| `do not re-test X` or `X is settled` without the conditions that would reopen it | Rewrite: same conditions only; a change in device, shapes, design or SDK reopens it. |
| A reference engine's structure (llama.cpp op boundaries, a leader's kernel split) is presented as the design to follow | Rewrite: the reference is the oracle for numerics and behaviour, not for program structure. |
| A leader's number is used as a cap or a stop reason | Reject (decisions.md sections 1 and 6). |

## Principle 2: top down, data flow, fused by default

| Check | Action |
|---|---|
| A design splits work into separate kernels without a stated necessity (a grid-wide dependency, a reduction across workgroups, a register or LDS limit, a measured loss) | Reject the rationale; rewrite from the data flow (what stays in registers, LDS, L2; what crosses DRAM), fused by default. |
| Work is judged per kernel (a kernel's own time, launch count, dispatches per step) instead of bucket bytes and milliseconds | Rewrite to judge the bucket against its budget. |
| A busy GPU, few launch gaps or a high busy % is taken as evidence that fusion cannot help | Reject. |
| Per-op kernels are presented as the target structure rather than a bring-up scaffold with kernel tests | Rewrite: scaffold first, fused target. |

## Principle 3: cheapest tool first

| Check | Action |
|---|---|
| A full-model run, a gate or a DevLab job answers a kernel or one-layer question | Rewrite to the ladder of decisions.md section 3: CPU or symbolic check, kernel test, profile, single-kernel bench, local end to end, DevLab. |
| Trial-and-error rebuilds where a profile, a symbolic check or the host interpreter answers | Rewrite: profile or check first. |
| Integration tests or gates before the unit and kernel tests that can fail first | Rewrite the order. |
| Correctness re-run on a second machine of the same GPU type | Reject (decisions.md section 7). |

## History and stale text

| Check | Action |
|---|---|
| Dated diary text, a story of how something was found, a run id, job URL, PR number or session name that no step needs | Rewrite as the current rule or the conditioned fact. Evidence goes to `bench/decisions.jsonl`, the technique log, the card's evidence or the PR body. |
| `previously`, `used to`, `superseded`, `old`, `(was X)`, `as of` | Delete the old state; keep only what is true now. Text a newer rule replaces is deleted, not kept beside it. |
| A result kept only as history (it lost once, and no condition in it changes a decision today) | Delete it. |
| `never` or `always` about a technique, or `did not help` / `no gain`, without the device, shapes, design, SDK and the number | Rewrite with them, or delete. Process rules (gates, scope, publishing) are not verdicts. |

## Single source

| Check | Action |
|---|---|
| A rule restated that has a single source (a principle, a decisions.md row, a methodology rule) | Replace the copy with a reference to the source. |
| A fact copied into a second KB node | Keep it in the one node topic `kb-authoring` names. |
| A new `skills/loom-kb/lint_allow.json` entry ("fresh" paths or lines, "duplicates") | Approve only when its reason shows the text is evidence where evidence belongs (a result log, a fixture) or a copy the owner sanctioned; otherwise reject the entry and rewrite the text. |
