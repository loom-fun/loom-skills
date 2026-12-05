# loom-skills: instructions for contributing agents

- **Principles.** The owner's three guiding principles are verbatim in `skills/loom-kb/method/decisions.md` "Principles";
  every change follows them, and that file rules every decision.
- **Review.** Every PR that changes `skills/` is reviewed against `skills/loom-kb/method/review.md` (principles, history,
  single source). Apply it to your own diff before opening the PR.
- **Before a PR**, from the repo root:
  - `python3 skills/loom-kb/kb.py lint --base origin/main` (structure, and no dates, run ids, history or unconditioned
    verdicts in the skills/ lines you add);
  - `python3 fleet/scope_lint.py --local --pr-body BODY.md` (the `loom-scope` block of your PR body; decisions.md "Mandate rules").
- **No history in skills.** Skills hold instructions and conditioned facts (device, shapes, design, SDK), never the story of
  how they were found. Evidence goes to `bench/decisions.jsonl`, the technique log, card evidence or the PR body.
