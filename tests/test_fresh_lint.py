"""Freshness lint of skills/loom-kb/kb.py (`kb.py lint --base`) on added skills/ markdown lines. Positive: dates, run ids,
history and unconditioned verdicts (real skill lines). Negative: conditioned facts, process rules, technical uses of the words."""
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("kb", REPO / "skills/loom-kb/kb.py")
kb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kb)

# (line, rule) pairs the lint must flag
POSITIVE = [
    ("same runner). Loom used to measure well below a local session on DevLab (prefill -25 to -52 %): the DevLab runners'", "history"),
    ("(acceptance loss), GD_SHORT / GD_SHORT_FUSE (superseded by GD_SHORT2), the tuning knobs at their defaults.", "history"),
    ("  installing their per-expert NVFP4 scales. The historical Strix experiment worked around this with an explicit GGUF", "history"),
    ("| A reader viewing [t]x2 i32 token records (HC act kernel; found originally by an in-model A/B with dead rows) | 1 |", "history"),
    ("## Epilogue fusions on Strix Halo (Qwen3.8-27B Q4_K_M, campaign q38pf, lane fuse2)", "history"),
    ("- The rest, ~7 ms in round 2 and ~3.7 ms by round 7, is ~15 families of small kernels: loop controllers, mixes,", "history"),
    ("**Release tags** (owner rule, 2026-11-16). loom-skills: every promotion to `main` (with its loom-fun cards) tags the merge commit", "date"),
    ("## Validated Bolt rollout (2026-11-17)", "date"),
    ("Other families (Nov 2026, this skill tree with int8 activations (`ACT_Q8`, \"Limits\"), re-tuned with the final kernels;", "date"),
    ("- **Two cuts measured and not made** (replayed on the 185 SDK-uplift qualifications of Nov 30-Dec 3 2026, no GPU):", "date"),
    ("  [Paired correctness](https://github.com/loom-fun/loom-skills/actions/runs/45267522252/job/138018261220)", "run-id"),
    ("The rule turns on the passes measured on Strix Halo (DevLab rounds 2a-2d: runs 46753453077 / 46753455735).", "run-id"),
    ("- **Expert gate_up prefetch.** No gain; the kernel is compute-bound already.", "no-gain"),
    ("  (a trial spent 15 min on it for no gain).", "no-gain"),
    ("We tried split-K on Nov 3 and it didn't help, so never use it.", "no-gain"),
    ("Split-K never helps.", "verdict"),
    ("The fused path is always faster than two kernels.", "verdict"),
    ("Split-K never helps if you ask me.", "verdict"),
    ("> We tried split-K and it lost.", "history"),
    ("Measured on `2026-11-03`.", "date"),
    ("Measured Nov. 3rd on the runner.", "date"),
    ("See PR 2074 for the numbers.", "run-id"),
]

# lines the lint must pass: conditioned facts, process rules, technical uses of the trigger words
NEGATIVE = [
    "same runner). The DevLab runners' SMU firmware (BIOS 1.12, SMU 0x0a640600) lowers the memory-fabric clocks (FCLK/UCLK) while the CPU is idle",
    "**Release tags**. loom-skills: every promotion to `main` (with its loom-fun cards) tags the merge commit",
    "The rule without a `when` turns on the gemma-4-E2B opt-in passes measured on Strix Halo (DevLab). Each is a registered choice (`choices.py`);",
    "| The device is ~99 % busy | It says only that launch gaps are small. It is never evidence that fusion or a megakernel cannot help. |",
    "| Is it a win, a tie or a loss? | Each row against its own band; no geomean, a gain never pays for a loss. |",
    "Q4_0 kernels and all previously supported expert formats keep their old paths.",
    "- The tile list's entry (`first_token`) is a *loaded* value, so the compiler no longer knows it is wave-uniform and plans",
    "The script is used to build the fleet at both revisions.",
    "One plain Q4_K_M per model; never Q8_0 or UD quants unless the user asks.",
    "- Expert gate_up prefetch did not help (gfx1151, SDK 0.2.0, Qwen3.5-35B-A3B decode, -1.2 %).",
    "Split-K never helps on gfx1151 at 4k context in this design.",
    "The words `used to`, `we tried` and `did not help` in code spans are citations.",
    "> 3. **Efficiency of time and resources determines the result.** Always start with the fastest tool.",
    "Decode 4 streams | Mark 2 rows | prefill 2048-16 tokens",
    "The flag used to select the device is `--device`.",
    "Report it to the owner in this session; a previously passing gate that fails is a bug.",
    "The order does not matter. A tie never counts as a win; never lose the user's context.",
]


class FindingsTests(unittest.TestCase):
    def test_positive(self):
        for line, rule in POSITIVE:
            rules = {r for _, r, _ in kb.fresh_findings(line + "\n", {1})}
            self.assertIn(rule, rules, line)

    def test_negative(self):
        for line in NEGATIVE:
            self.assertEqual(kb.fresh_findings(line + "\n", {1}), [], line)

    def test_only_added_lines_and_not_fenced(self):
        text = "# t\n## Old (2026-11-01)\n```\nrun 44388427539\n```\nnew line\n"
        self.assertEqual(kb.fresh_findings(text, {6}), [])
        self.assertEqual(kb.fresh_findings(text, {4}), [])   # fenced code
        self.assertEqual([r for _, r, _ in kb.fresh_findings(text, {2})], ["date"])

    def test_section_conditions_cover_a_list(self):
        text = "## Did not help (gfx1151, hrx-loom 0.2.0, Qwen3.5-4B decode)\n- LDS-staged x: no gain (-0.4 %).\n- Unrolling: no gain.\n"
        self.assertEqual(kb.fresh_findings(text, {2, 3}), [])
        label = "## Decode\n- Did not help (decode):\n  - LDS-staged x on gfx1151, SDK 0.3.0: -0.4 %\n"
        self.assertEqual(kb.fresh_findings(label, {2}), [])
        bare = "## Did not help\n- Unrolling: no gain.\n"
        self.assertEqual([r for _, r, _ in kb.fresh_findings(bare, {2})], ["no-gain"])


def git(d, *args):
    subprocess.run(["git", "-C", str(d), *args], check=True, capture_output=True)


@unittest.skipUnless(shutil.which("git"), "needs git")
class DiffTests(unittest.TestCase):
    """kb.fresh_lint on a synthetic repo: existing text never blocks, added text does, lint_allow.json exempts with a reason."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)
        git(self.d, "init", "-q", "-b", "main")
        git(self.d, "config", "user.email", "t@example.com")
        git(self.d, "config", "user.name", "t")
        self.write("skills/a/notes.md", "# a\nMeasured 2026-11-01 (run 44388427539).\n")
        self.write("skills/loom-kb/lint_allow.json", "{}\n")
        self.commit("base")

    def write(self, rel, text):
        p = self.d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")

    def commit(self, msg):
        git(self.d, "add", "-A")
        git(self.d, "commit", "-q", "-m", msg)

    def test_existing_text_does_not_block(self):
        self.write("skills/a/notes.md", "# a\nMeasured 2026-11-01 (run 44388427539).\nUse the fused path on gfx1151.\n")
        self.commit("clean addition")
        self.assertEqual(kb.fresh_lint(self.d, "main~1"), [])

    def test_added_history_fails_and_allow_exempts(self):
        self.write("skills/a/notes.md", "# a\nMeasured 2026-11-01 (run 44388427539).\nWe tried split-K; it previously lost.\n")
        self.write("skills/a/test/expected/README.md", "Generated 2026-12-01.\n")   # a fixture: exempt
        self.commit("history")
        errors = kb.fresh_lint(self.d, "main~1")
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("skills/a/notes.md:3: history", errors[0])
        key = re.search(r'fresh\.lines "([0-9a-f]{12})"', errors[0]).group(1)
        self.write("skills/loom-kb/lint_allow.json", json.dumps({"fresh": {"lines": {key: "reviewed: test"}}}))
        self.commit("allow")
        self.assertEqual(kb.fresh_lint(self.d, "main~2"), [])

    def test_rename_is_not_an_addition(self):
        git(self.d, "mv", "skills/a/notes.md", "skills/a/moved.md")
        self.commit("move")
        self.assertEqual(kb.fresh_lint(self.d, "main~1"), [])

    def test_uncommitted_edits_are_linted(self):
        self.write("skills/a/new.md", "# n\nWe tried split-K.\n")
        self.assertEqual(len(kb.fresh_lint(self.d, "main")), 1)
        self.assertEqual(kb.fresh_lint(self.d, "main", "HEAD"), [])

    def test_line_numbers_follow_git(self):
        self.write("skills/a/n\u00e9.md", "# n\nkeep \u2028 x\n++ b/heading-like content\nWe tried it.\n")
        self.commit("odd")
        errors = kb.fresh_lint(self.d, "main~1")
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("n\u00e9.md:4: history", errors[0])

    def test_glob_star_stays_in_one_directory(self):
        self.assertTrue(kb.fresh_exempt("skills/a/x.md", {"skills/a/*.md": "r"}))
        self.assertFalse(kb.fresh_exempt("skills/a/b/x.md", {"skills/a/*.md": "r"}))
        self.assertTrue(kb.fresh_exempt("skills/a/b/x.md", {"skills/a/**": "r"}))

    def test_scope_lint_runs_it(self):
        sys.path.insert(0, str(REPO / "fleet"))
        import scope_lint
        (self.d / "skills/loom-kb").mkdir(parents=True, exist_ok=True)
        for f in ("kb.py", "resolve.py", "registry.py", "choices.py"):   # scope_lint matches with resolve.py
            shutil.copy(REPO / "skills/loom-kb" / f, self.d / "skills/loom-kb" / f)
        self.commit("kb")
        git(self.d, "checkout", "-q", "-b", "pr")
        self.write("skills/a/notes.md", "# a\nMeasured 2026-11-01 (run 44388427539).\nAs of today it is faster.\n")
        self.commit("pr")
        block, errs = scope_lint.parse_block("```loom-scope\nkind: docs\n```\n")
        res = scope_lint.lint(str(self.d), "main", "pr", block, errs, kb_lint=True, tree=str(self.d),
                              own=json.loads((REPO / "fleet/ownership.json").read_text(encoding="utf-8")))
        self.assertTrue(any(e["rule"] == "kb-lint" and "notes.md:3: history" in e["message"] for e in res.errors), res.errors)

    def test_allowed_path(self):
        self.write("skills/loom-kb/lint_allow.json", json.dumps({"fresh": {"paths": {"skills/a/*.md": "a result log"}}}))
        self.write("skills/a/notes.md", "# a\n| 2026-12-01 | run 45267522252 | pass |\n")
        self.commit("log row")
        self.assertEqual(kb.fresh_lint(self.d, "main~1"), [])


class RealRepoTests(unittest.TestCase):
    def test_review_checklist_is_routed_from_decisions(self):
        self.assertIn("method/review.md", (REPO / "skills/loom-kb/method/decisions.md").read_text(encoding="utf-8"))
        self.assertTrue((REPO / "skills/loom-kb/method/review.md").is_file())
        self.assertIn("skills/loom-kb/method/review.md", (REPO / "AGENTS.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
