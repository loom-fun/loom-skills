"""A package whose device preset has its own program set (model.json "programs": chat -> program/, chat-r9700 -> program/r9700/).

On its device the job installs only that preset (loom-fetch --preset=chat-r9700), so
  * the programs a job reports (card_lib.published_programs_sha256) are the published package's programs_sha256, every set included,
    not a hash of the one installed set (which no card has);
  * serve_alone serves the installed device preset even though it is the first and only preset (its name already ends in the suffix)."""
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "skills", "loom-benchmark", "scripts", "card"))
import card_lib  # noqa: E402

SCRIPT = os.path.join(ROOT, ".github", "scripts", "devlab_perf.sh")
SDK = json.load(open(os.path.join(ROOT, "skills", "loom-setup", "sdk.json")))["sdk"]["hrx_loom"]   # the current SDK (never restated)
MODEL = {"programs": {"source": {"inputs": [{"path": "program/prepare.loom", "data": ["weights.loom"]}], "libraries": ["program/llm.loom"]},
                      "r9700": {"inputs": [{"path": "program/r9700/prepare.loom", "data": ["weights_r9700.loom"]}],
                                "libraries": ["program/r9700/llm.loom"]}},
         "presets": {"chat": {"programs": "source"}, "chat-r9700": {"programs": "r9700"}}}


def write(root, files):
    for p, text in files.items():
        f = pathlib.Path(root, p)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)


class PublishedPrograms(unittest.TestCase):
    def test_multi_set_install_hashes_the_whole_published_package(self):
        files = {"program/prepare.loom": "a", "program/llm.loom": "b", "program/r9700/prepare.loom": "c", "program/r9700/llm.loom": "d"}
        with tempfile.TemporaryDirectory() as repo, tempfile.TemporaryDirectory() as inst:
            write(repo, files)
            write(inst, {p: t for p, t in files.items() if p.startswith("program/r9700/")})   # what --preset=chat-r9700 installs
            got = card_lib.published_programs_sha256(MODEL, pathlib.Path(repo).as_uri(), inst)
            self.assertEqual(got, card_lib.programs_sha256(repo))
            self.assertNotEqual(got, card_lib.programs_sha256(inst))

    def test_one_set_is_the_install(self):
        with tempfile.TemporaryDirectory() as inst:
            write(inst, {"program/llm.loom": "x"})
            model = {"programs": {"source": MODEL["programs"]["source"]}}
            self.assertEqual(card_lib.published_programs_sha256(model, "file:///nonexistent", inst), card_lib.programs_sha256(inst))

    def test_a_set_outside_program_is_refused(self):
        model = json.loads(json.dumps(MODEL).replace("program/r9700/", "program_r9700/"))
        with tempfile.TemporaryDirectory() as inst, self.assertRaises(SystemExit):
            card_lib.published_programs_sha256(model, "file:///nonexistent", inst)


def _fn(name):
    lines, on = [], False
    for ln in open(SCRIPT):
        if ln.startswith(name + "()"):
            on = True
        if on:
            lines.append(ln)
            if ln.startswith("}"):
                break
    return "".join(lines)


def _line(prefix):
    return next(ln for ln in open(SCRIPT) if ln.startswith(prefix)).rstrip("\n")


@unittest.skipIf(os.name == "nt", "devlab_perf.sh runs on the Linux DevLab runners only")
class ServeInstalledDevicePreset(unittest.TestCase):
    def test_installed_device_preset_is_served(self):
        with tempfile.TemporaryDirectory() as w:
            os.makedirs(f"{w}/D/v/pkg"); os.makedirs(f"{w}/state"); os.makedirs(f"{w}/sdk")
            json.dump({"presets": {"chat-r9700": {"programs": "r9700"}}}, open(f"{w}/D/v/pkg/model.json", "w"))   # installed alone
            json.dump({"sdk": {"hrx_loom": SDK}}, open(f"{w}/D/v/pkg/llm_config.json", "w"))
            json.dump({"hrx_loom": SDK}, open(f"{w}/sdk/loom-install.json", "w"))
            json.dump({"jobs": [{"name": "j", "require_preset_x": True, "variants": [{"name": "v"}]}]}, open(f"{w}/exp.json", "w"))
            script = f'''
T=python3; here={ROOT}; D={w}/D; out={w}; REC={w}/rec; LOOM_SERVE_STATE={w}/state; B=/nonexistent; LLAMA_PORT=1; PORT=1; url=http://127.0.0.1:1
RDEV=radeon-r9700; RSUF=-r9700; RUNNER=x; mem=34000000000
export REC
mkdir -p {w}/SV; printf '#!/bin/bash\\necho "serve.sh $*" > "$REC"\\n' > {w}/SV/serve.sh; printf '#!/bin/bash\\n' > {w}/SV/stop.sh; chmod +x {w}/SV/*.sh; SV={w}/SV
exp={w}/exp.json; job=j
{_line("qv()")}
sdk_root() {{ SDKR={w}/sdk; }}
step() {{ :; }}
gufo_down() {{ :; }}; mem_guard() {{ :; }}; vllm_down() {{ :; }}
echo '{{}}' > {w}/serve_v.out
{_fn("pkg_preset")}
{_fn("serve_alone")}
serve_alone v; true
cat {w}/rec 2>/dev/null
'''
            out = subprocess.run(["bash", "-c", script], capture_output=True, text=True).stdout
            self.assertNotIn("FAIL", out)
            self.assertIn("--preset=chat-r9700", out)


if __name__ == "__main__":
    unittest.main()
