"""New card repo names (loom_factory.target_name): no org prefix, the quant only when the source repo offers several, and a `-loom` suffix.
Cards named before the rule (`<publisher>-<model>-loom`) keep their names and are updated in place, never duplicated."""
import importlib.util
import os
import unittest

ROOT = os.path.join(os.path.dirname(__file__), "..")
_spec = importlib.util.spec_from_file_location("loom_factory", os.path.join(ROOT, ".github", "scripts", "loom_factory.py"))
lf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lf)

TWO = ["Qwen4-35B-A3B-UD-Q4_K_XL.gguf", "Qwen4-35B-A3B-UD-Q6_K_XL.gguf"]


def name(source, bases=None, picked=None, files=(), held=None):
    return lf.target_name(source, "loom-fun", bases or {}, picked, lf.quant_labels(files, lf.source_name(source)), held)


class Quant(unittest.TestCase):
    def test_single_quant_source_has_no_quant_in_the_name(self):
        self.assertEqual(name("Qwen/Qwen4-35B-A3B-GGUF", None, TWO[0], TWO[:1]), ("loom-fun/Qwen4-35B-A3B-loom", None))
        self.assertEqual(name("Qwen/Qwen4-35B-A3B-GGUF"), ("loom-fun/Qwen4-35B-A3B-loom", None))

    def test_several_quants_put_the_picked_one_in_the_name(self):
        for f, want in zip(TWO, ("UD-Q4_K_XL", "UD-Q6_K_XL")):
            self.assertEqual(name("unsloth/Qwen4-35B-A3B-GGUF", None, f, TWO)[0], f"loom-fun/Qwen4-35B-A3B-{want}-loom")

    def test_sidecars_and_shards_are_not_quants(self):
        files = [TWO[0], "mmproj-F16.gguf", "mtp-Q8_0.gguf", "UD/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "UD/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"]
        self.assertEqual(lf.quant_labels(files, "Qwen4-35B-A3B"), ["ud-q4_k_xl"])
        self.assertEqual(name("unsloth/Qwen4-35B-A3B-GGUF", None, TWO[0], files)[0], "loom-fun/Qwen4-35B-A3B-loom")

    def test_file_name_without_the_repo_name_falls_back_to_the_quant_it_ends_in(self):
        self.assertEqual(lf.quant_label("gemma-4-31B-it-Q4_0.gguf", "gemma-4-31B-it-qat"), "Q4_0")
        files = ["gemma-4-31B-it-Q4_0.gguf", "gemma-4-31B-it-Q8_0.gguf"]
        self.assertEqual(name("unsloth/gemma-4-31B-it-qat-GGUF", None, files[0], files)[0], "loom-fun/gemma-4-31B-it-qat-Q4_0-loom")


class Truncation(unittest.TestCase):
    def test_long_name_cuts_the_model_name_and_keeps_quant_and_suffix(self):
        files = ["x" * 200 + "-Q4_K_M.gguf", "x" * 200 + "-Q8_0.gguf"]
        t = name("a/" + "x" * 200, None, files[0], files)[0].split("/")[1]
        self.assertEqual(len(t), 96)
        self.assertTrue(t.endswith("-Q4_K_M-loom"))

    def test_clash_compares_the_final_names(self):
        a, b = "a/" + "x" * 150 + "1", "b/" + "x" * 150 + "2"   # equal after the cut
        bases = {"loom-fun/" + name(a)[0].split("/")[1]: [a]}
        self.assertIn(a, name(b, bases)[1])

    def test_other_publisher_same_model_is_a_clash(self):
        target, problem = name("b/Foo-GGUF", {"loom-fun/Foo-loom": ["a/Foo-GGUF"]})
        self.assertEqual(target, "loom-fun/Foo-loom")
        self.assertIn("a/Foo-GGUF", problem)


class OldStyle(unittest.TestCase):
    OLD = {"loom-fun/unsloth-Foo-loom": ["unsloth/Foo-GGUF"]}

    def test_old_style_card_is_updated_in_place(self):
        self.assertEqual(name("unsloth/Foo-GGUF", self.OLD), ("loom-fun/unsloth-Foo-loom", None))

    FILES = ["Foo-Q4_K_M.gguf", "Foo-Q8_0.gguf"]

    def test_old_style_card_holding_the_picked_quant_is_updated_in_place(self):
        held = {"loom-fun/unsloth-Foo-loom": "q4_k_m"}
        self.assertEqual(name("unsloth/Foo-GGUF", self.OLD, self.FILES[0], self.FILES, held), ("loom-fun/unsloth-Foo-loom", None))

    def test_old_style_card_holding_another_quant_is_left_alone(self):
        held = {"loom-fun/unsloth-Foo-loom": "q8_0"}
        self.assertEqual(name("unsloth/Foo-GGUF", self.OLD, self.FILES[0], self.FILES, held), ("loom-fun/Foo-Q4_K_M-loom", None))

    def test_old_style_card_with_an_unreadable_lock_is_refused_by_name(self):
        _, problem = name("unsloth/Foo-GGUF", self.OLD, self.FILES[0], self.FILES, {"loom-fun/unsloth-Foo-loom": None})
        self.assertIn("loom-fun/unsloth-Foo-loom", problem)

    def test_single_quant_source_reuses_its_old_card_without_a_lock(self):
        self.assertEqual(name("unsloth/Foo-GGUF", self.OLD, self.FILES[0], self.FILES[:1]), ("loom-fun/unsloth-Foo-loom", None))

    def test_old_quants_reads_the_lock_once_per_card_and_only_for_several_quants(self):
        calls, keep = [], lf.get
        lock = {"files": [{"origin": "@checkpoint/Foo-Q8_0.gguf"}, {"origin": "@checkpoint/mmproj-F16.gguf"}]}
        lf.get = lambda url, token=None: (calls.append(url), (lock, None))[1]
        try:
            labels = lf.quant_labels(self.FILES, "Foo")
            self.assertEqual(lf.old_quants("unsloth/Foo-GGUF", "loom-fun", self.OLD, self.FILES[0], labels, None), {"loom-fun/unsloth-Foo-loom": "q8_0"})
            self.assertEqual(len(calls), 1)
            self.assertEqual(lf.old_quants("unsloth/Foo-GGUF", "loom-fun", self.OLD, self.FILES[0], labels[:1], None), {})
            lf.get = lambda *x: 1 / 0
            self.assertEqual(lf.old_quants("unsloth/Foo-GGUF", "loom-fun", self.OLD, self.FILES[0], labels, None), {"loom-fun/unsloth-Foo-loom": None})
        finally:
            lf.get = keep

    def test_new_style_card_with_the_same_quant_is_the_target(self):
        files = ["Foo-Q4_K_M.gguf", "Foo-Q8_0.gguf"]
        bases = {"loom-fun/Foo-Q4_K_M-loom": ["unsloth/Foo-GGUF"], "loom-fun/Foo-Q8_0-loom": ["unsloth/Foo-GGUF"]}
        self.assertEqual(name("unsloth/Foo-GGUF", bases, files[0], files), ("loom-fun/Foo-Q4_K_M-loom", None))

    def test_a_card_of_another_quant_is_not_reused(self):
        files = ["Foo-Q4_K_M.gguf", "Foo-Q8_0.gguf"]
        self.assertEqual(name("unsloth/Foo-GGUF", {"loom-fun/Foo-Q8_0-loom": ["unsloth/Foo-GGUF"]}, files[0], files)[0], "loom-fun/Foo-Q4_K_M-loom")

    def test_two_matching_cards_are_refused_not_picked_by_order(self):
        files = ["Foo-Q4_K_M.gguf", "Foo-Q8_0.gguf"]
        bases = {"loom-fun/unsloth-Foo-loom": ["unsloth/Foo-GGUF"], "loom-fun/Foo-Q4_K_M-loom": ["unsloth/Foo-GGUF"]}
        _, problem = name("unsloth/Foo-GGUF", bases, files[0], files, {"loom-fun/unsloth-Foo-loom": "q4_k_m"})
        self.assertIn("unsloth-Foo-loom", problem)
        self.assertIn("Foo-Q4_K_M-loom", problem)


class AutoSelect(unittest.TestCase):
    def test_select_names_the_picked_quant_when_the_source_offers_several(self):
        import argparse, json, tempfile
        repo = {"id": "unsloth/Foo-GGUF", "gguf": {"chat_template": "x", "architecture": "llama", "total": 8e9}, "trendingScore": 1}
        w = ("Q4_K_M", ["Foo-Q4_K_M.gguf"], 4 * 2**30, ["q4_k_m", "q8_0"])
        keep = (lf.ranked_gguf_repos, lf.pick_weights, lf.published, lf.report)
        try:
            lf.ranked_gguf_repos = lambda *x: [repo]
            lf.pick_weights = lambda *x: w
            lf.published = lambda *x: {}
            lf.report = lambda *x: None
            with tempfile.TemporaryDirectory() as t:
                a = argparse.Namespace(org="loom-fun", top=1, max_gib=64, per_publisher=1, max_attempts=2, attempts_file=None, checkpoint=None, out=os.path.join(t, "s.json"))
                lf.cmd_select(a)
                self.assertEqual(json.load(open(a.out))["pick"]["target"], "loom-fun/Foo-Q4_K_M-loom")
        finally:
            lf.ranked_gguf_repos, lf.pick_weights, lf.published, lf.report = keep


if __name__ == "__main__":
    unittest.main()
