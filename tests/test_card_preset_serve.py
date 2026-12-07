"""A preset served with its own pool flags (llm_config.json serve.presets, info devices.<gpu>.presets): e.g. a 1M-context preset on the
elastic pool beside a fixed-pool default. Its Quick start replaces only the pool flags, the card prints its own commands and measured
rows, and make_info.py perf --preset tags the session and the full-context proof."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CARD = os.path.join(ROOT, "skills", "loom-benchmark", "scripts", "card")
FIX = os.path.join(CARD, "test")
sys.path.insert(0, CARD)
import card_lib  # noqa: E402

ELASTIC = ["--pool_backing=elastic", "--memory_bytes=110000000000"]


def preset_entry(info):
    sid = next(iter(info["sources"]))
    return {"context": 1048576,
            "quick_start": {"preset": "chat-1m", "device": card_lib.QUICK_START_DEVICE, "args": ["--preset=chat-1m", *ELASTIC]},
            "session": {"date": "2026-12-06", "source": sid, "runs": {"decode_prefill": 3, "streams4": 3}, "metrics": {"decode": {"loom": 51.39}, "decode_32k": {"loom": 52.25},
                                                                         "streams4": {"loom": 110.1}}},
            "full_context": {"tokens": 1048488, "context": 1048576, "seconds": 927.0, "source": sid}}


class PresetServe(unittest.TestCase):
    def setUp(self):
        self.info = json.load(open(os.path.join(FIX, "r9700_staging", "expected", "info.json")))

    def test_quick_start_replaces_only_the_pool_flags(self):
        facts = {"serve": {"presets": {"chat-1m": {"args": ELASTIC}}}, "presets": ["chat", "chat-1m"], "memory_bytes": None}
        base = card_lib.quick_start({"devices": {}}, facts, "strix-halo")
        self.assertIn("--pool_backing=fixed", base["args"])
        qs = card_lib.preset_quick_start({"devices": {}}, facts, "strix-halo", "chat-1m")
        self.assertEqual(qs["preset"], "chat-1m")
        self.assertEqual(qs["args"][0], "--preset=chat-1m")
        self.assertNotIn("--pool_backing=fixed", qs["args"])
        self.assertEqual(qs["args"][-2:], ELASTIC)
        self.assertEqual([a for a in qs["args"] if not a.startswith(card_lib.POOL_FLAGS + ("--preset=",))],
                         [a for a in base["args"] if not a.startswith(card_lib.POOL_FLAGS)])

    def test_schema_accepts_the_entry(self):
        self.info["devices"]["strix-halo"]["presets"] = {"chat-1m": preset_entry(self.info)}
        card_lib.require_valid(self.info)
        self.info["devices"]["strix-halo"]["presets"]["chat-1m"]["typo"] = 1
        with self.assertRaises(SystemExit):
            card_lib.require_valid(self.info)

    def test_card_prints_the_preset_commands_and_rows(self):
        self.info["devices"]["strix-halo"]["presets"] = {"chat-1m": preset_entry(self.info)}
        with tempfile.TemporaryDirectory() as d:
            shutil.copytree(os.path.join(FIX, "r9700", "pkg"), d, dirs_exist_ok=True)
            mp = os.path.join(d, "model.json")
            m = json.load(open(mp))
            m["presets"]["chat-1m"] = json.loads(json.dumps(m["presets"]["chat"]))
            m["presets"]["chat-1m"]["execution"]["context_capacity"] = 1048576
            json.dump(m, open(mp, "w"))
            json.dump(self.info, open(os.path.join(d, "info.json"), "w"))
            env = dict(os.environ, LOOM_CARD_UPSTREAM="none", LOOM_DEVICE_RESULTS="none")
            subprocess.run([sys.executable, os.path.join(CARD, "render_card.py"), d], check=True, capture_output=True, env=env)
            readme = open(os.path.join(d, "README.md"), encoding="utf-8").read()
        self.assertIn("The `chat-1m` preset serves up to 1,048,576 tokens per request with `--pool_backing=elastic`:", readme)
        self.assertIn("--preset=chat-1m --pool_backing=elastic --memory_bytes=110000000000", readme)
        self.assertIn("decode 51.4 tok/s, decode at 32k context 52.2 tok/s, 4 streams 110.1 tok/s", readme)
        self.assertIn("a 1,048,488-token request of its 1,048,576-token context completed in 927 s", readme)

    def test_perf_preset_tags_the_session(self):
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, "fullctx.log")
            open(log, "w").write("RESULT x fullctx:el: COMPLETED 1048488 tokens of a 1048576-token context in 927s\n")
            out = subprocess.run([sys.executable, os.path.join(CARD, "make_info.py"), "perf", "--help"], capture_output=True, text=True).stdout
            self.assertIn("--preset", out)
            self.assertIn("--fullctx-log", out)


if __name__ == "__main__":
    unittest.main()
