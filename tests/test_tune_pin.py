"""draft.tune.pin: a model node pins the drafting config the port's draft tuner ships (draft/tune.py drafter_pin). The 1B DSpark
node pins DFlash depth 2 with the 3500-token context gate; a model without the choice is tuned as before (no pin)."""
import importlib.util
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "skills", "loom-kb"))
import choices  # noqa: E402

SLUG = "openbmb-MiniCPM-V-4.7-1B-F16-loom"
TUNE = os.path.join(ROOT, "skills", "loom-port-llm", "starter", "draft", "tune.py")


def load_tune():
    spec = importlib.util.spec_from_file_location("tune_under_test", TUNE)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fleet_cfg(slug):
    return json.load(open(os.path.join(ROOT, "fleet", slug, "llm_config.json")))


class Pin(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tune = load_tune()

    def test_registered(self):
        c = choices.CHOICES["draft.tune.pin"]
        self.assertEqual((c.env, c.type, c.legacy), ("DRAFT_TUNE_PIN", "str", None))

    def test_node_pins_depth_2_with_the_context_gate(self):
        self.assertEqual(self.tune.drafter_pin(fleet_cfg(SLUG), environ={}), ("dflash", 2, 3500))

    def test_other_drafted_models_are_not_pinned(self):
        n = 0
        for slug in sorted(os.listdir(os.path.join(ROOT, "fleet"))):
            p = os.path.join(ROOT, "fleet", slug, "llm_config.json")
            if slug == SLUG or not os.path.isfile(p):
                continue
            cfg = json.load(open(p))
            if not ((cfg.get("drafter") or {}).get("gguf") or cfg.get("mtp")):
                continue
            n += 1
            self.assertIsNone(self.tune.drafter_pin(cfg, environ={}), slug)
        self.assertGreater(n, 0)

    def test_caller_value_wins(self):
        self.assertIsNone(self.tune.drafter_pin(fleet_cfg(SLUG), environ={"DRAFT_TUNE_PIN": ""}))
        self.assertEqual(self.tune.drafter_pin(fleet_cfg(SLUG), environ={"DRAFT_TUNE_PIN": "dflash:3"}), ("dflash", 3, 0))

    def test_bad_value_stops(self):
        for v in ("dflash", "dflash:0", "eagle:2", "dflash:two:3500"):
            with self.assertRaises(SystemExit, msg=v):
                self.tune.drafter_pin(fleet_cfg(SLUG), environ={"DRAFT_TUNE_PIN": v})


if __name__ == "__main__":
    unittest.main()
