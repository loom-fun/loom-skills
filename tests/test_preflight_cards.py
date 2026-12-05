"""preflight_cards.py: the CPU check of an experiment's card references before any DevLab GPU job starts (no network: a fake HTTP)."""
import importlib.util
import json
import os
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
spec = importlib.util.spec_from_file_location("preflight_cards", os.path.join(ROOT, ".github", "scripts", "preflight_cards.py"))
pc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc)


def fake(codes):
    """get(url, token, method) -> codes[url suffix] (default 200)."""
    def get(url, token, method="GET"):
        return next((c for k, c in codes.items() if url.endswith(k)), 200)
    return get


class Preflight(unittest.TestCase):
    def run_doc(self, doc, codes):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(doc, f)
        try:
            return pc.main(f.name, fake(codes))
        finally:
            os.unlink(f.name)

    def test_refs_of_both_formats(self):
        perf = {"card": "o/a", "jobs": [{"name": "j", "card": "o/b@abc", "variants": [{"name": "fun", "card": "o/c"}, {"name": "x"}]}]}
        self.assertEqual(sorted(pc.card_refs(perf)), ["o/b@abc", "o/c"])   # the job's card overrides the top-level one
        exp = {"card": "o/a", "variants": [{"name": "v", "card": "o/d"}]}
        self.assertEqual(sorted(pc.card_refs(exp)), ["o/d"])   # every variant overrides the top-level card: it is never fetched
        exp["variants"].append({"name": "w"})
        self.assertEqual(sorted(pc.card_refs(exp)), ["o/a", "o/d"])

    def test_experiment_card_takes_no_revision(self):
        self.assertEqual(self.run_doc({"variants": [{"name": "v", "card": "o/a@abc"}]}, {}), 1)
        self.assertEqual(self.run_doc({"jobs": [{"name": "j", "card": "o/a@abc"}]}, {}), 0)

    def test_missing_repo_or_file_fails(self):
        doc = {"card": "o/a", "variants": [{"name": "v", "card": "o/cand"}]}
        self.assertEqual(self.run_doc(doc, {"o/cand/revision/main": 404}), 1)
        self.assertEqual(self.run_doc(doc, {"o/cand/resolve/main/model.json": 404}), 1)
        self.assertEqual(self.run_doc(doc, {}), 0)

    def test_private_or_unreachable_only_warns(self):
        doc = {"card": "o/a"}
        self.assertEqual(self.run_doc(doc, {"o/a/revision/main": 401}), 0)
        self.assertEqual(self.run_doc(doc, {"o/a/revision/main": 0}), 0)

    def test_split_downloads(self):
        doc = {"card": "o/a", "jobs": [{"name": "x"}, {"name": "y"}, {"name": "z", "group": "g"}, {"name": "r", "runner": "r9700"}]}
        self.assertEqual(pc.split_downloads(doc), [("o/a", "strix", ["x", "y"])])
        self.assertEqual(pc.split_downloads({"card": "o/a", "variants": [{"name": "v", "group": "g"}, {"name": "w", "group": "g"}]}), [])


if __name__ == "__main__":
    unittest.main()
