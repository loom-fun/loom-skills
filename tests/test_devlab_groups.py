"""devlab-perf.yml / devlab-experiment.yml: the matrix their pick steps build (the real inline Python run on sample files, no GitHub):
jobs (variants) with the same "group" share one runner job; an ungrouped one is its own matrix entry exactly as before."""
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def pick_script(workflow, job):
    # the text of the pick step's heredoc (no YAML parser on the CI image); `job` names the workflow job, which has one pick step
    text = (ROOT / ".github/workflows" / workflow).read_text()
    body = text.split(f"\n  {job}:\n", 1)[1].split("id: pick", 1)[1].split("<<'PY' >> \"$GITHUB_OUTPUT\"\n", 1)[1]
    return textwrap.dedent(body.split("\n          PY\n", 1)[0] + "\n")


def outputs(workflow, job, files, env=None):
    with tempfile.TemporaryDirectory() as tmp:
        for name, doc in files.items():
            (Path(tmp) / name).parent.mkdir(parents=True, exist_ok=True)
            (Path(tmp) / name).write_text(json.dumps(doc))
        os.symlink(ROOT / "skills", Path(tmp) / "skills")
        r = subprocess.run([sys.executable, "-c", pick_script(workflow, job)], cwd=tmp, capture_output=True, text=True,
                           env={**os.environ, **(env or {})})
        assert r.returncode == 0, r.stderr
        return dict(line.split("=", 1) for line in r.stdout.splitlines())


class Groups(unittest.TestCase):
    def test_perf_groups(self):
        doc = {"card": "o/a", "jobs": [{"name": "x", "group": "g"}, {"name": "y", "group": "g"}, {"name": "z"},
                                       {"name": "r", "runner": "r9700"}]}
        inc = json.loads(outputs("devlab-perf.yml", "jobs", {".github/devlab/perf.json": doc})["matrix"])["include"]
        by = {e["job"]: e for e in inc}
        self.assertEqual(sorted(by), ["g", "r", "z"])
        self.assertEqual((by["g"]["jobs"], by["g"]["timeout"]), ("x y", 480))
        self.assertEqual((by["z"]["jobs"], by["z"]["timeout"]), ("z", 240))
        self.assertNotEqual(by["r"]["labels"], by["z"]["labels"])

    def test_perf_group_on_two_runners_is_refused(self):
        doc = {"card": "o/a", "jobs": [{"name": "x", "group": "g"}, {"name": "y", "group": "g", "runner": "r9700"}]}
        with self.assertRaises(AssertionError):
            outputs("devlab-perf.yml", "jobs", {".github/devlab/perf.json": doc})

    def test_group_name_clash_and_unsplittable_names_are_refused(self):
        for doc in ({"card": "o/a", "jobs": [{"name": "x", "group": "z"}, {"name": "z"}]},
                    {"card": "o/a", "jobs": [{"name": "x y", "group": "g"}]}):
            with self.assertRaises(AssertionError):
                outputs("devlab-perf.yml", "jobs", {".github/devlab/perf.json": doc})
        with self.assertRaises(AssertionError):
            outputs("devlab-experiment.yml", "variants", {"e.json": {"variants": [{"name": "a", "group": "b"}, {"name": "b"}]}},
                    {"EXP": "e.json"})

    def test_experiment_groups(self):
        doc = {"card": "o/a", "variants": [{"name": "a", "group": "g"}, {"name": "b", "group": "g"}, {"name": "c"}]}
        out = outputs("devlab-experiment.yml", "variants", {"e.json": doc}, {"EXP": "e.json"})
        inc = json.loads(out["matrix"])["include"]
        self.assertEqual([(e["variant"], e["variants"]) for e in inc], [("g", "a b"), ("c", "c")])


if __name__ == "__main__":
    unittest.main()
