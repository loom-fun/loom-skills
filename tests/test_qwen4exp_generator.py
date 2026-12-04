"""The qwen4exp family generator (starter/qwen4exp): Flash-Next from header-only stubs of the fleet's GGUFs, offline."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STARTER = ROOT / "skills/loom-port-llm/starter"
SLUG = "unsloth-Qwen3.8-Flash-Next-loom"
sys.path.insert(0, str(ROOT / "fleet"))
sys.path.insert(0, str(STARTER))
sys.path.insert(0, str(ROOT / "skills/loom-setup/scripts"))
import sdk_pin  # noqa: E402

try:
    import gguf  # noqa: F401
    HAVE_GGUF = True
except ImportError:
    HAVE_GGUF = False


@unittest.skipUnless(HAVE_GGUF, "needs the gguf package")
class Qwen4expGenerator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import gguf_stub
        cls.tmp = Path(tempfile.mkdtemp())
        g = cls.tmp / "gguf"
        g.mkdir()
        for f in sorted((ROOT / "fleet" / SLUG / "gguf").glob("*.json.gz")):
            gguf_stub.write_stub(gguf_stub.load(str(f)), str(g / f.name[:-len(".json.gz")]))
        cfg = json.load(open(ROOT / "fleet" / SLUG / "llm_config.json"))
        first = g / cfg["gguf"]
        from formats import split_parts
        import gguf
        cfg["gguf"] = str(first)
        cfg["tensors"] = {t.name: {"type": t.tensor_type.name.lower(), "shape": [int(x) for x in t.shape]}
                          for p in split_parts(str(first)) for t in gguf.GGUFReader(p).tensors}
        for k in ("model_id", "draft", "mtp", "vision"):
            cfg.pop(k, None)
        cls.cfg_path = cls.tmp / "cfg.json"
        json.dump(cfg, open(cls.cfg_path, "w"))
        (cls.tmp / "tokenizer.json").write_text("{}")

    @classmethod
    def tearDownClass(cls):
        import shutil
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def build(self, *extra, env=None):
        pkg = self.tmp / f"pkg{len(extra)}{'v' if env else ''}"
        r = subprocess.run([sys.executable, str(STARTER / "build.py"), str(self.cfg_path), str(pkg), "--tokenizer",
                            str(self.tmp / "tokenizer.json"), "--model-id", SLUG, "--context", "262144", "--prefill", "4096",
                            "--memory-gib", "4096", *extra], capture_output=True, text=True, env={**os.environ, **(env or {})})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return pkg

    def test_published_preset_without_catalog(self):
        pkg = self.build("--draft", "mtp", "--draft-depth", "3")
        m = json.load(open(pkg / "model.json"))
        c = json.load(open(pkg / "llm_config.json"))
        self.assertEqual(list(m["presets"]), ["vision-mtp"])
        self.assertEqual(m["presets"]["vision-mtp"]["execution"]["draft_depth"], 3)
        self.assertNotIn("catalog", c)
        self.assertEqual(c["family"]["name"], "qwen4exp")
        self.assertEqual(c["sdk"], sdk_pin.current())   # the skills' SDK (loom-setup/sdk.json): text service v2 needs 0.3 or newer
        self.assertTrue(sdk_pin.sdk_at_least(c["sdk"], (0, 3)))
        files = [e["path"] for s in m["variants"]["ud-q4-k-xl-vision-mtp"]["services"].values()
                 for p in s["parameters"].values() for e in p["files"]]
        self.assertEqual(len(files), 6)
        tpl = (STARTER / "qwen4exp/template/program/config.loom").read_text()
        self.assertEqual((pkg / "program/config.loom").read_text(), tpl)   # the PLE constants regenerate the template's exactly
        self.assertTrue((pkg / "model_target.json").exists())

    def test_text_only_target_only(self):
        pkg = self.build("--draft", "none", env={"VISION": "0"})
        m = json.load(open(pkg / "model.json"))
        self.assertEqual(list(m["presets"]), ["chat"])

    def test_expert_prefill_design(self):
        from qwen4exp import gen_qwen4exp
        cfg = json.load(open(self.cfg_path))
        gen_qwen4exp.check(cfg)   # fills arch_meta from the GGUF
        self.assertIn("config.def @flash_next.expert_prefill = 2 :", gen_qwen4exp.config_loom(cfg))
        cfg["expert_prefill"] = 0
        self.assertIn("config.def @flash_next.expert_prefill = 0 :", gen_qwen4exp.config_loom(cfg))
        cfg["expert_prefill"] = 3
        with self.assertRaises(SystemExit):
            gen_qwen4exp.config_loom(cfg)

    def test_template_kernels_registered(self):
        # Every template kernel file is a library of every program (a missing entry is an unresolved symbol on the GPU).
        tpl = STARTER / "qwen4exp/template"
        programs = json.load(open(tpl / "model.json"))["programs"]
        kernels = {f"program/kernel/{p.name}" for p in (tpl / "program/kernel").glob("*.loom")}
        for name, program in programs.items():
            libraries = {x if isinstance(x, str) else x["path"] for x in program["libraries"]}
            self.assertEqual(kernels - libraries, set(), name)
        self.assertIn("config.def @flash_next.gdn_decode_rows = 4 :", (tpl / "program/config.loom").read_text())

    def test_geometry_guard(self):
        from qwen4exp import gen_qwen4exp
        cfg = json.load(open(self.cfg_path))
        gen_qwen4exp.check(cfg)
        cfg["hidden"] = 4096
        cfg["arch_meta"]["hyper_connection.count"] = 8
        with self.assertRaises(SystemExit) as e:
            gen_qwen4exp.check(cfg)
        self.assertIn("hidden", str(e.exception))
        self.assertIn("hyper_connection.count", str(e.exception))


if __name__ == "__main__":
    unittest.main()


class Qwen4expSidecars(unittest.TestCase):
    def test_shared_mtp_head_preferred(self):
        import re
        sys.path.insert(0, str(STARTER / "qwen4exp"))
        import gen_qwen4exp as g
        names = ["mtp-Qwen3.8-Flash-Next-Q8_0.gguf", "MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf", "MTP/mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf",
                 "MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf", "MTP/mtp-Qwen3.8-Flash-Next-shared-BF16.gguf", "mmproj-BF16.gguf"]
        pick = lambda kind, ns: sorted((n for n in ns if re.fullmatch(g.SIDECARS[kind], n)), key=g.PREFER.get(kind, lambda n: n))[:1]
        self.assertEqual(pick("draft", names), ["MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"])
        self.assertEqual(pick("draft", names[:1]), ["mtp-Qwen3.8-Flash-Next-Q8_0.gguf"])   # a repo with only the full head
        self.assertEqual(pick("vision", names), ["mmproj-BF16.gguf"])
