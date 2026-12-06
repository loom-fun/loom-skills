"""New card repo names (loom_factory.target_name): no org prefix, the quant when the card is one of several, and a `-loom` suffix. Cards named before the rule keep their names."""
import os, re, sys, unittest

ROOT = os.path.join(os.path.dirname(__file__), "..")
SRC = open(os.path.join(ROOT, ".github", "scripts", "loom_factory.py"), encoding="utf-8").read()   # parses its arguments at import: run the naming part only
NS = {"re": re, "os": os}
exec(re.search(r"^SHARD = .*$", SRC, re.M).group(0), NS)
exec(SRC[SRC.index("SUFFIX = "):SRC.index("def published(")], NS)
target_name = NS["target_name"]


class Naming(unittest.TestCase):
    def test_name_without_org_prefix_and_with_capital_suffix(self):
        self.assertEqual(target_name("Qwen/Qwen4-35B-A3B-GGUF", "loom-fun", {}), ("loom-fun/Qwen4-35B-A3B-loom", None))

    def test_quant_of_a_named_file(self):
        for f, want in (("Qwen4-35B-A3B-UD-Q4_K_XL.gguf", "Qwen4-35B-A3B-UD-Q4_K_XL-loom"), ("UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-Q6_K_XL-loom")):
            self.assertEqual(target_name("unsloth/Qwen4-35B-A3B-GGUF", "loom-fun", {}, f)[0], "loom-fun/" + want)

    def test_name_is_never_truncated_through_the_suffix(self):
        t = target_name("a/" + "x" * 200, "loom-fun", {})[0]
        self.assertTrue(t.endswith("-loom") and len(t.split("/")[1]) == 96)

    def test_other_publisher_same_model_is_a_clash(self):
        bases = {"loom-fun/Foo-loom": ["a/Foo-GGUF"]}
        self.assertEqual(target_name("b/Foo-GGUF", "loom-fun", bases), ("loom-fun/Foo-loom", "a/Foo-GGUF"))

    def test_source_with_an_old_style_card_updates_it_in_place(self):
        bases = {"loom-fun/unsloth-Foo-loom": ["unsloth/Foo-GGUF"]}
        self.assertEqual(target_name("unsloth/Foo-GGUF", "loom-fun", bases), ("loom-fun/unsloth-Foo-loom", None))


if __name__ == "__main__":
    unittest.main()
