"""cold_repeat.py check: every kind's texts must match over >= 2 fresh-server runs (devlab_perf.sh step coldrepeat)."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "skills/loom-benchmark/scripts/cold_repeat.py"


def check(rows):
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
        for kind, sha in rows:
            f.write(json.dumps({"kind": kind, "sha": sha}) + "\n")
    p = subprocess.run([sys.executable, str(SCRIPT), "check", f.name], capture_output=True, text=True)
    return p.returncode, p.stdout.strip().splitlines()[-1]


class ColdRepeat(unittest.TestCase):
    def test_identical_runs_pass(self):
        rc, last = check([(k, "a" if k != "warm" else "b") for _ in range(4) for k in ("cold", "prime", "warm")])
        self.assertEqual(rc, 0, last)
        self.assertIn("DETERMINISM PASS", last)

    def test_one_cold_difference_fails(self):   # the QSA union race: one run's cold text differs
        rows = [(k, "a") for _ in range(3) for k in ("cold", "warm")] + [("cold", "x"), ("warm", "a")]
        rc, last = check(rows)
        self.assertEqual(rc, 1)
        self.assertIn("cold: 4 runs, 2 distinct texts", last)

    def test_warm_differs_from_cold_is_not_a_failure(self):   # a prefix-cache hit may round differently: kinds compare apart
        rc, last = check([(k, k) for _ in range(2) for k in ("cold", "warm")])
        self.assertEqual(rc, 0, last)

    def test_single_run_fails(self):
        rc, last = check([("cold", "a"), ("warm", "b")])
        self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
