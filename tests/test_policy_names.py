"""fleet/policy_names.py: every policy file a program set's program names is one of that set's data files."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

FLEET = Path(__file__).resolve().parents[1] / "fleet"
sys.path.insert(0, str(FLEET))
import policy_names  # noqa: E402


def rodata(sym, s):
    return f'global.rodata.def @{sym} = bytes("{s.encode().hex()}")\n'


# vision_prepare.loom as gen_component.py writes it: the set's weight policy named as rodata, beside other rodata.
VISION_PREPARE = rodata("vision_scope", "vision") + rodata("vision_policy", "weights.loom")
PREPARE = lambda policy: rodata("policy", policy) + rodata("config", "llm_config.json")


class Package:
    def __init__(self, test, card, files):
        self.dir = Path(tempfile.mkdtemp())
        test.addCleanup(__import__("shutil").rmtree, self.dir)
        for p, t in files.items():
            (self.dir / p).parent.mkdir(parents=True, exist_ok=True)
            (self.dir / p).write_text(t)
        (self.dir / "model.json").write_text(json.dumps({"programs": card}, indent=2) + "\n")

    def card(self):
        return json.loads((self.dir / "model.json").read_text())["programs"]


def shared_vision_sets():
    """Sets p1 (its own weights_p1.loom) and p2 (weights.loom) load one program/vision_prepare.loom."""
    card = {s: {"inputs": [{"path": f"program/{s}/prepare.loom", "data": [w, "llm_config.json"]}, "program/vision_prepare.loom"],
                "libraries": ["program/vision_stages.loom"]}
            for s, w in (("p1", "weights_p1.loom"), ("p2", "weights.loom"))}
    files = {"program/p1/prepare.loom": PREPARE("weights_p1.loom"), "program/p2/prepare.loom": PREPARE("weights.loom"),
             "program/vision_prepare.loom": VISION_PREPARE, "program/vision_stages.loom": rodata("x", "stage")}
    return card, files


class UnresolvedTests(unittest.TestCase):
    def test_shared_program_naming_another_sets_policy(self):
        pkg = Package(self, *shared_vision_sets())
        self.assertEqual(policy_names.unresolved(str(pkg.dir)), [("p1", "program/vision_prepare.loom", "weights.loom")])

    def test_own_set_copy_naming_the_source_policy(self):
        card = {"r9700": {"inputs": [{"path": "program/r9700/prepare.loom", "data": ["weights_r9700.loom", "llm_config_r9700.json"]},
                                     "program/r9700/vision_prepare.loom"], "libraries": []}}
        pkg = Package(self, card, {"program/r9700/prepare.loom": PREPARE("weights_r9700.loom"),
                                   "program/r9700/vision_prepare.loom": VISION_PREPARE})
        self.assertEqual(policy_names.unresolved(str(pkg.dir)), [("r9700", "program/r9700/vision_prepare.loom", "weights.loom")])

    def test_dict_entries_read_the_origin_and_resolve_the_served_name(self):
        card = {"image": {"inputs": [{"path": "service.loom", "origin": "programs/image/service.loom",
                                      "data": [{"path": "weights.loom", "origin": "policies/image-weights.loom"}]}],
                          "libraries": [{"path": "generate.loom", "origin": "programs/image/generate.loom"}]}}
        files = {"programs/image/service.loom": rodata("p", "weights.loom"), "programs/image/generate.loom": rodata("q", "gen")}
        pkg = Package(self, card, files)
        self.assertEqual(policy_names.unresolved(str(pkg.dir)), [])
        (pkg.dir / "programs/image/generate.loom").write_text(rodata("q", "other.loom"))   # a library's name counts too
        self.assertEqual(policy_names.unresolved(str(pkg.dir)), [("image", "generate.loom", "other.loom")])

    def test_path_prefixed_data_compares_by_basename(self):
        card = {"source": {"inputs": [{"path": "program/prepare.loom", "data": ["program/weights.loom", "llm_config.json"]}],
                           "libraries": []}}
        pkg = Package(self, card, {"program/prepare.loom": PREPARE("weights.loom")})
        self.assertEqual(policy_names.unresolved(str(pkg.dir)), [])

    def test_only_loom_names_count(self):
        card = {"source": {"inputs": [{"path": "program/prepare.loom", "data": ["weights.loom"]}], "libraries": []}}
        text = PREPARE("weights.loom") + rodata("v", "vision") + 'global.rodata.def @b = bytes("ff")\n'
        pkg = Package(self, card, {"program/prepare.loom": text})   # llm_config.json is not in the data: not a policy name
        self.assertEqual(policy_names.unresolved(str(pkg.dir)), [])


class FixTests(unittest.TestCase):
    def test_shared_program_is_copied_for_the_renamed_set_only(self):
        pkg = Package(self, *shared_vision_sets())
        before = {p: (pkg.dir / p).read_bytes() for p in ("program/vision_prepare.loom", "program/p1/prepare.loom")}
        self.assertEqual(policy_names.fix(str(pkg.dir)), [("p1", "program/p1/vision_prepare.loom")])
        self.assertEqual(policy_names.unresolved(str(pkg.dir)), [])
        card = pkg.card()
        self.assertIn("program/p1/vision_prepare.loom", card["p1"]["inputs"])
        self.assertIn("program/vision_prepare.loom", card["p2"]["inputs"])
        for p, b in before.items():   # p2's program and every other file stay byte for byte
            self.assertEqual((pkg.dir / p).read_bytes(), b)
        text = (pkg.dir / "program/p1/vision_prepare.loom").read_text()
        self.assertIn("weights_p1.loom".encode().hex(), text)
        self.assertIn("vision".encode().hex(), text)
        self.assertTrue((pkg.dir / "model.json").read_text().startswith('{\n  "programs"'))   # the card keeps its indent

    def test_own_set_program_is_renamed_in_place(self):
        card = {"r9700": {"inputs": [{"path": "program/r9700/prepare.loom", "data": ["weights_r9700.loom"]},
                                     "program/r9700/vision_prepare.loom"], "libraries": []}}
        pkg = Package(self, card, {"program/r9700/prepare.loom": PREPARE("weights_r9700.loom"),
                                   "program/r9700/vision_prepare.loom": VISION_PREPARE})
        self.assertEqual(policy_names.fix(str(pkg.dir)), [("r9700", "program/r9700/vision_prepare.loom")])
        self.assertEqual(pkg.card(), card)
        self.assertEqual(policy_names.unresolved(str(pkg.dir)), [])

    def test_ambiguous_policy_needs_a_map(self):
        card = {"p1": {"inputs": [{"path": "program/p1/prepare.loom", "data": ["weights_a.loom", "weights_b.loom"]},
                                  "program/p1/vision_prepare.loom"], "libraries": []}}
        files = {"program/p1/prepare.loom": PREPARE("weights_a.loom"), "program/p1/vision_prepare.loom": VISION_PREPARE}
        pkg = Package(self, card, files)
        with self.assertRaisesRegex(ValueError, "--map weights.loom=NEW"):
            policy_names.fix(str(pkg.dir))
        policy_names.fix(str(pkg.dir), {"weights.loom": "weights_b.loom"})
        self.assertEqual(policy_names.unresolved(str(pkg.dir)), [])

    def test_check_cli_exit_status(self):
        pkg = Package(self, *shared_vision_sets())
        with patch("builtins.print"):
            self.assertEqual(policy_names.main(["check", str(pkg.dir)]), 1)
            self.assertEqual(policy_names.main(["fix", str(pkg.dir)]), 0)
            self.assertEqual(policy_names.main(["check", str(pkg.dir)]), 0)


class PublishTests(unittest.TestCase):
    def test_uplift_publish_refuses_an_unresolved_policy(self):
        import uplift_publish
        card, files = shared_vision_sets()
        files.update({"model.json.lock": "{}", "llm_config.json": "{}", "tokenizer.json": "{}"})
        pkg = Package(self, card, files)
        out = Path(tempfile.mkdtemp()) / "out"
        self.addCleanup(__import__("shutil").rmtree, out.parent)
        with self.assertRaisesRegex(ValueError, "outside their set's data"):
            uplift_publish.compose(None, pkg.dir, out, {"candidate_available": True})


if __name__ == "__main__":
    unittest.main()
