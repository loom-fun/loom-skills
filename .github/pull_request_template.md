<!-- Declare the mandate (skills/loom-kb/method/decisions.md, "Mandate rules"). -->
```loom-scope
kind: targeted | horizontal | architecture | tooling | docs | card
scopes:
```

## What and why


## Checklist
- [ ] Reviewed the diff against `skills/loom-kb/method/review.md` (principles, history, single source)
- [ ] `python3 skills/loom-kb/kb.py lint --base origin/main` passes
- [ ] `python3 fleet/scope_lint.py --local --pr-body BODY.md` passes
