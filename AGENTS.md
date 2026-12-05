# loom-skills: instructions for contributing agents

- **Principles.** The owner's three guiding principles are verbatim in `skills/loom-kb/method/decisions.md` "Principles";
  every change follows them, and that file rules every decision.
- **Review.** Apply `skills/loom-kb/method/review.md` to your own diff before opening a PR; every reviewer applies it too.
- **Before a PR**, from the repo root:
  - `python3 skills/loom-kb/kb.py lint --base origin/main` (uncommitted edits included);
  - `python3 fleet/scope_lint.py --local --pr-body BODY.md` (the `loom-scope` block of your PR body; decisions.md "Mandate rules").
