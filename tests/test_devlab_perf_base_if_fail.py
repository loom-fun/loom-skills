"""devlab_perf.sh job "base_if_fail": a baseline step runs only when the candidate's step it names did not pass (the real script
lines, a stub step loop; no GPU)."""
import json
import os
import subprocess
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SCRIPT = os.path.join(ROOT, ".github", "scripts", "devlab_perf.sh")


def block(start, end):
    lines = open(SCRIPT).read().splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith(start))
    j = next(k for k in range(i, len(lines)) if lines[k].startswith(end))
    return "\n".join(lines[i:j + 1])


@unittest.skipIf(os.name == "nt", "DevLab shell runs only on Linux")
class BaseIfFail(unittest.TestCase):
    def run_steps(self, results):
        with tempfile.TemporaryDirectory() as tmp:
            exp = os.path.join(tmp, "e.json")
            json.dump({"jobs": [{"name": "j", "base_if_fail": {
                "gates:fun:full": "gates:staging:full", "ktest:fun": "ktest:staging", "logits:fun": "logits:staging",
                "func:fun": "func:staging"}}]}, open(exp, "w"))
            decl = "declare -A res=(" + " ".join(f"[{k}]={json.dumps(v)}" for k, v in results.items()) + ")"
            script = f"""exp={exp}; job=j
{block("q() {", "q() {")}
{decl}
{block("declare -A BASE_IF_FAIL", "eval ")}
for s in gates:fun:full ktest:fun logits:fun func:fun perf:fun:1; do
{block("  bt=${BASE_IF_FAIL", "  fi")}
echo "RUN $s"; done
"""
            r = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            return [ln.split()[1] for ln in r.stdout.splitlines() if ln.startswith("RUN ")]

    def test_passing_candidate_skips_the_baseline(self):
        ran = self.run_steps({"gates:staging:full": "GATES PASS level=full 12s {}", "ktest:staging": "PASS (3/3 passed; 0 skipped)",
                              "logits:staging": "LOGITS PASS 13/13 checks", "func:staging": "pass"})
        self.assertEqual(ran, ["perf:fun:1"])

    def test_failing_or_missing_candidate_runs_the_baseline(self):
        ran = self.run_steps({"gates:staging:full": "GATES FAIL level=full", "ktest:staging": "FAIL (; 2 skipped)",
                              "logits:staging": "ERROR rc=1", "func:staging": "fail: tool_calling"})
        self.assertEqual(ran, ["gates:fun:full", "ktest:fun", "logits:fun", "func:fun", "perf:fun:1"])
        self.assertEqual(self.run_steps({}), ["gates:fun:full", "ktest:fun", "logits:fun", "func:fun", "perf:fun:1"])


if __name__ == "__main__":
    unittest.main()
