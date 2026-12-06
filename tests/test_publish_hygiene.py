"""A published package names its files only: build.py writes llm_config*.json through formats.portable_config, local tools read
it back with formats.local_config (pkg_file.py for the shell scripts), and publish_package.py upload refuses weights and
build-machine paths."""
import copy
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STARTER = REPO / "skills/loom-port-llm/starter"
sys.path.insert(0, str(STARTER))
import formats  # noqa: E402

spec = importlib.util.spec_from_file_location("publish_package", REPO / "skills/loom-benchmark/scripts/card/publish_package.py")
pp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pp)

BUILT = {"gguf": "/home/u/w/pkg/parameter/m.gguf", "layers": 2,
         "vision": {"mmproj": "/home/u/w/pkg/parameter/mmproj.gguf", "family": "x"},
         "mtp": {"gguf": "/tmp/w/mtp-Q4.gguf", "layers": [2], "gguf_device": {"radeon-r9700": "/tmp/w/mtp-Q8.gguf"}},
         "drafter": {"gguf": "/home/u/d.gguf"}, "draft": {"kind": "mtp", "depth": 3},
         "weights": {"format": "safetensors", "files": ["/home/u/ck/a.safetensors"]}}


class PortableConfig(unittest.TestCase):
    def test_names_only_and_input_unchanged(self):
        before = copy.deepcopy(BUILT)
        p = formats.portable_config(BUILT)
        self.assertEqual(BUILT, before)   # build.py keeps using cfg's paths after writing llm_config.json
        self.assertEqual(p["gguf"], "m.gguf")
        self.assertEqual(p["vision"], {"mmproj": "mmproj.gguf", "family": "x"})
        self.assertEqual(p["mtp"], {"gguf": "mtp-Q4.gguf", "layers": [2], "gguf_device": {"radeon-r9700": "mtp-Q8.gguf"}})
        self.assertEqual(p["drafter"]["gguf"], "d.gguf")
        self.assertEqual(p["draft"], {"kind": "mtp", "depth": 3})
        self.assertEqual(p["weights"], {"format": "safetensors", "files": ["a.safetensors"]})
        self.assertNotRegex(json.dumps(p), pp.LOCAL_PATH)

    def test_build_and_catalog_write_through_it(self):
        for f in ("build.py", "catalog.py"):
            src = (STARTER / f).read_text()
            dumps = [ln for ln in src.splitlines() if "json.dump(" in ln and '"llm_config.json"' in ln]
            self.assertTrue(dumps, f)
            for ln in dumps:
                self.assertIn("json.dump(portable_config(", ln, f)

    def test_local_config_reads_parameter_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp)
            (pkg / "parameter").mkdir()
            for n in ("m.gguf", "mmproj.gguf", "a.safetensors"):
                (pkg / "parameter" / n).write_bytes(b"")
            cfg = formats.local_config(formats.portable_config(BUILT), str(pkg / "llm_config.json"))
            self.assertEqual(cfg["gguf"], str(pkg / "parameter/m.gguf"))
            self.assertEqual(cfg["vision"]["mmproj"], str(pkg / "parameter/mmproj.gguf"))
            self.assertEqual(cfg["weights"]["files"], [str(pkg / "parameter/a.safetensors")])
            self.assertEqual(cfg["mtp"]["gguf"], "mtp-Q4.gguf")   # not in parameter/: left as written
            # absolute paths (a work dir's cfg.json) stay
            self.assertEqual(formats.local_config(copy.deepcopy(BUILT), str(pkg / "cfg.json"))["gguf"], BUILT["gguf"])
            # the shell scripts' reader
            (pkg / "llm_config.json").write_text(json.dumps(formats.portable_config(BUILT)))
            run = lambda key: subprocess.run([sys.executable, str(REPO / "skills/loom-benchmark/scripts/pkg_file.py"),
                                              str(pkg / "llm_config.json"), key], capture_output=True, text=True, check=True).stdout.strip()
            self.assertEqual(run("vision.mmproj"), str(pkg / "parameter/mmproj.gguf"))
            self.assertEqual(run("weights.files.0"), str(pkg / "parameter/a.safetensors"))
            self.assertEqual(run("assistant.gguf"), "")


class ShellReaders(unittest.TestCase):
    # nightly_gates.sh rewrites the fetched config's names to absolute paths (fix()) before it reads them
    ALLOWED = {".github/scripts/nightly_gates.sh"}

    def test_shell_scripts_read_package_paths_through_pkg_file(self):
        """A shell script that reads a file path out of a package's llm_config*.json gets a bare name now: pkg_file.py resolves it."""
        import re
        # a python one-liner that loads a config (inline path or argv) and takes a file key out of it, on a line naming llm_config
        pat = re.compile(r"json\.load\(.*(\['gguf'\]|mmproj|\['weights'\])")
        bad = []
        for p in sorted(REPO.rglob("*.sh")):
            rel = p.relative_to(REPO).as_posix()
            if rel in self.ALLOWED:
                continue
            bad += [f"{rel}:{n}" for n, ln in enumerate(p.read_text(errors="replace").splitlines(), 1)
                    if "llm_config" in ln and pat.search(ln)]
        self.assertEqual(bad, [])

    def test_bench_common_package_resolves(self):
        import types
        from unittest import mock
        sys.path.insert(0, str(REPO / "skills/loom-benchmark/scripts"))
        import bench_common
        fake = types.SimpleNamespace(Tokenizer=types.SimpleNamespace(from_file=lambda f: None))
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp)
            (pkg / "parameter").mkdir(); (pkg / "parameter/m.gguf").write_bytes(b"")
            (pkg / "llm_config.json").write_text(json.dumps(dict(formats.portable_config(BUILT), chat={}, model_id="m")))
            with mock.patch.dict(sys.modules, tokenizers=fake), mock.patch.object(bench_common, "no_dummy_prefix", lambda t: t):
                cfg = bench_common.Package(str(pkg)).cfg
            self.assertEqual(cfg["gguf"], str(pkg / "parameter/m.gguf"))


class UploadRefuses(unittest.TestCase):
    def pkg(self, tmp):
        out = Path(tmp)
        (out / "program").mkdir()
        (out / "program/llm.loom").write_text("func @f() {}\n")
        (out / "llm_config.json").write_text(json.dumps(formats.portable_config(BUILT)))
        (out / "README.md").write_text("see https://example.org/home/x and ~/tmp/y\n")
        return out

    def problems(self, out, card_only=False):
        local = [p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()]
        return pp.publish_problems(str(out), [f for f in local if not card_only or f in pp.CARD or f == "model.json"])

    def test_clean_package_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self.problems(self.pkg(tmp)), [])

    def test_weights_refused(self):
        for f in ("parameter/m.gguf", "extra.gguf"):
            with self.subTest(f=f), tempfile.TemporaryDirectory() as tmp:
                out = self.pkg(tmp)
                (out / f).parent.mkdir(exist_ok=True); (out / f).write_bytes(b"")
                bad = self.problems(out)
                self.assertEqual(len(bad), 1); self.assertTrue(bad[0].startswith(f + ":"))

    def test_local_paths_refused(self):
        for f, text in (("llm_config_r9700.json", json.dumps(BUILT)), ("info.json", '{"output": "/tmp/w/pub"}'),
                        ("program/r9700/llm.loom", "// from /home/u/w\n")):
            with self.subTest(f=f), tempfile.TemporaryDirectory() as tmp:
                out = self.pkg(tmp)
                (out / f).parent.mkdir(parents=True, exist_ok=True); (out / f).write_text(text)
                bad = self.problems(out)
                self.assertEqual(len(bad), 1); self.assertIn(f + ":1: a build-machine path", bad[0])

    def test_card_only_checks_the_card_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = self.pkg(tmp)
            (out / "llm_config_r9700.json").write_text(json.dumps(BUILT))   # not uploaded by --card-only
            self.assertEqual(self.problems(out, card_only=True), [])
            (out / "info.json").write_text('{"output": "/home/u/pub"}')
            self.assertEqual(len(self.problems(out, card_only=True)), 1)

    def test_upload_stops_before_the_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = self.pkg(tmp)
            (out / "llm_config_r9700.json").write_text(json.dumps(BUILT))
            orig = pp.check_card_text
            pp.check_card_text = lambda *a, **k: None
            try:
                with self.assertRaisesRegex(SystemExit, "(?s)refusing to upload .*llm_config_r9700.json:1"):
                    pp.main(["upload", str(out), "--repo", "x", "--dry-run"])
            finally:
                pp.check_card_text = orig


if __name__ == "__main__":
    unittest.main()
