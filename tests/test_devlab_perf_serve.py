"""devlab_perf.sh serve_alone: every GPU is served as its card's Quick start serves it (device.json card.serve_args).

Strix Halo and the R9700 take --pool_backing=fixed with no --memory_bytes; a variant with its own serve_args --pool_backing, a memory_bytes
or "elastic": true keeps --memory_bytes (the elastic backing). serve_alone is run with the real function text and a stub serve.sh that
records its arguments (no GPU)."""
import json, os, subprocess, tempfile, unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SCRIPT = os.path.join(ROOT, ".github", "scripts", "devlab_perf.sh")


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


def serve_line(variant, rdev="", rsuf="-", mem="17000000000", weights=None, installed_sdk="0.2.0", presets=("chat",)):
    """The serve.sh arguments serve_alone passes for a variant of a package with PRESETS (default: one) on the runner of `rdev` ("" = Strix Halo)."""
    with tempfile.TemporaryDirectory() as w:
        os.makedirs(f"{w}/D/v/pkg"); os.makedirs(f"{w}/state")
        model = {"presets": {name: {} for name in presets}}
        if weights is not None:   # one parameter file of this many bytes, sized by the package's lock (what the card's Quick start decides on)
            model["variants"] = {"v": {"services": {"s": {"parameters": {"model": {"files": [{"origin": "@m/x.gguf"}]}}}}}}
            json.dump({"files": [{"origin": "@m/x.gguf", "size": weights}]}, open(f"{w}/D/v/pkg/model.json.lock", "w"))
        json.dump(model, open(f"{w}/D/v/pkg/model.json", "w"))
        json.dump({"sdk": {"hrx_loom": "0.2.0"}}, open(f"{w}/D/v/pkg/llm_config.json", "w"))
        os.makedirs(f"{w}/sdk")
        json.dump({"hrx_loom": installed_sdk}, open(f"{w}/sdk/loom-install.json", "w"))
        open(f"{w}/sv_serve.sh", "w").write('#!/bin/bash\necho "serve.sh $*" > "$REC"\n')
        os.chmod(f"{w}/sv_serve.sh", 0o755)
        json.dump({"jobs": [{"name": "j", "variants": [variant]}]}, open(f"{w}/exp.json", "w"))
        script = f'''
T=python3; here={ROOT}; D={w}/D; out={w}; REC={w}/rec; LOOM_SERVE_STATE={w}/state; B=/nonexistent; LLAMA_PORT=1; PORT=1; url=http://127.0.0.1:1
RDEV={rdev!r}; RSUF={rsuf}; RUNNER={"r9700" if rdev else "x"}; mem={mem}
export REC
mkdir -p {w}/SV; cp {w}/sv_serve.sh {w}/SV/serve.sh; printf '#!/bin/bash\\n' > {w}/SV/stop.sh; chmod +x {w}/SV/stop.sh; SV={w}/SV
exp={w}/exp.json; job=j
{_line("qv()")}
sdk_root() {{ SDKR={w}/sdk; }}
step() {{ :; }}
gufo_down() {{ :; }}; mem_guard() {{ :; }}
echo '{{}}' > {w}/serve_v.out
{_fn("pkg_preset")}
{_fn("serve_alone")}
serve_alone v >/dev/null 2>&1; true
cat {w}/rec
'''
        return subprocess.run(["bash", "-c", script], capture_output=True, text=True).stdout.strip()


@unittest.skipIf(os.name == "nt", "devlab_perf.sh runs on the Linux DevLab runners only")
class ServeAlone(unittest.TestCase):
    def test_strix_serves_fixed(self):
        got = serve_line({"name": "v"})
        self.assertIn(" none ", got)                          # MEMORY_BYTES=none: serve.sh passes no --memory_bytes
        self.assertTrue(got.endswith("-- --pool_backing=fixed"), got)   # weights unknown: no preload

    def test_r9700_serves_fixed_and_preloaded(self):
        got = serve_line({"name": "v"}, rdev="radeon-r9700", rsuf="-r9700", mem="34000000000")
        self.assertIn(" none ", got)
        self.assertTrue(got.endswith("-- --pool_backing=fixed --parameter_mode=preload"), got)   # no weight limit on the R9700

    def test_strix_preloads_up_to_40_gb_of_weights(self):
        self.assertTrue(serve_line({"name": "v"}, weights=40_000_000_000).endswith("-- --pool_backing=fixed --parameter_mode=preload"))
        self.assertTrue(serve_line({"name": "v"}, weights=40_000_000_001).endswith("-- --pool_backing=fixed"))

    def test_sdk_03_disables_preload_even_when_candidate_config_is_pinned_to_02(self):
        for rdev in ("", "radeon-r9700"):
            with self.subTest(device=rdev or "strix-halo"):
                got = serve_line({"name": "v"}, rdev=rdev, weights=30_000_000_000, installed_sdk="0.3.0")
                self.assertIn(" none ", got)
                self.assertTrue(got.endswith("-- --pool_backing=fixed"), got)

    def test_r9700_serves_its_preset_under_the_current_name(self):
        got = serve_line({"name": "v"}, rdev="radeon-r9700", rsuf="-gfx1201-32gb,-r9700", presets=("chat", "chat-gfx1201-32gb"))
        self.assertIn("--preset=chat-gfx1201-32gb", got)

    def test_r9700_serves_the_preset_of_a_card_published_before_the_naming_rule(self):
        got = serve_line({"name": "v"}, rdev="radeon-r9700", rsuf="-gfx1201-32gb,-r9700", presets=("chat", "chat-r9700"))
        self.assertIn("--preset=chat-r9700", got)

    def test_the_current_name_wins_when_a_card_has_both(self):
        got = serve_line({"name": "v"}, rdev="radeon-r9700", rsuf="-gfx1201-32gb,-r9700", presets=("chat", "chat-r9700", "chat-gfx1201-32gb"))
        self.assertIn("--preset=chat-gfx1201-32gb", got)

    def test_a_variant_base_other_than_chat(self):
        got = serve_line({"name": "v"}, rdev="radeon-r9700", rsuf="-gfx1201-32gb,-r9700", presets=("chat-q8", "chat-q8-gfx1201-32gb"))
        self.assertIn("--preset=chat-q8-gfx1201-32gb", got)

    def test_r9700_without_a_preset_of_its_own_serves_the_first(self):
        got = serve_line({"name": "v"}, rdev="radeon-r9700", rsuf="-gfx1201-32gb,-r9700", presets=("chat", "chat-gfx1150"))
        self.assertIn("--preset=chat ", got + " ")

    def test_strix_serves_the_first_preset_of_a_multi_preset_card(self):
        got = serve_line({"name": "v"}, presets=("chat", "chat-gfx1201-32gb"))
        self.assertIn("--preset=chat ", got + " ")
        self.assertNotIn("gfx1201", got)

    def test_a_job_that_requires_the_device_preset_fails_without_it(self):
        got = serve_line({"name": "v", "require_preset_r9700": True}, rdev="radeon-r9700", rsuf="-gfx1201-32gb,-r9700", presets=("chat", "chat-gfx1150"))
        self.assertEqual(got, "")

    def test_the_fetch_step_takes_the_device_preset_with_its_own_programs_under_either_name(self):
        line = next(ln for ln in open(SCRIPT) if ln.lstrip().startswith("pf=$(python3 -c "))
        code = line.split('python3 -c "', 1)[1].split('" "$out/model_card.json"', 1)[0]
        dev = "radeon-r9700"
        for device_preset in ("chat-gfx1201-32gb", "chat-r9700"):
            with self.subTest(device_preset=device_preset):
                with tempfile.TemporaryDirectory() as w:
                    card = {"presets": {"chat": {"programs": "a"}, device_preset: {"programs": "b"}}}
                    json.dump(card, open(f"{w}/model.json", "w"))
                    got = subprocess.run(["python3", "-c", code, f"{w}/model.json", dev, ROOT], capture_output=True, text=True).stdout.strip()
                    self.assertEqual(got, f"--preset={device_preset}")
                    same = {"presets": {"chat": {"programs": "a"}, device_preset: {"programs": "a"}}}
                    json.dump(same, open(f"{w}/model.json", "w"))
                    got = subprocess.run(["python3", "-c", code, f"{w}/model.json", dev, ROOT], capture_output=True, text=True).stdout.strip()
                    self.assertEqual(got, "--preset=chat")
        with tempfile.TemporaryDirectory() as w:
            json.dump({"presets": {"chat": {}}}, open(f"{w}/model.json", "w"))
            got = subprocess.run(["python3", "-c", code, f"{w}/model.json", dev, ROOT], capture_output=True, text=True).stdout.strip()
            self.assertEqual(got, "")
        with tempfile.TemporaryDirectory() as w:   # Strix Halo (no RDEV) takes the first preset of a multi-preset card
            json.dump({"presets": {"chat": {"programs": "a"}, "chat-gfx1201-32gb": {"programs": "b"}}}, open(f"{w}/model.json", "w"))
            got = subprocess.run(["python3", "-c", code, f"{w}/model.json", "", ROOT], capture_output=True, text=True).stdout.strip()
            self.assertEqual(got, "--preset=chat")

    def test_elastic_variant_is_not_preloaded(self):
        self.assertNotIn("preload", serve_line({"name": "v", "elastic": True}, rdev="radeon-r9700", rsuf="-r9700"))

    def test_elastic_variant_keeps_memory_bytes(self):
        got = serve_line({"name": "v", "elastic": True})
        self.assertIn(" 17000000000 ", got)
        self.assertNotIn("pool_backing", got)

    def test_variant_memory_bytes_keeps_it(self):
        got = serve_line({"name": "v", "memory_bytes": 6000000000})
        self.assertIn(" 6000000000 ", got)
        self.assertNotIn("pool_backing", got)

    def test_variant_serve_args_pool_backing_wins(self):
        got = serve_line({"name": "v", "serve_args": ["--pool_backing=elastic"]}, mem="9000000000")
        self.assertIn(" 9000000000 ", got)
        self.assertTrue(got.endswith("-- --pool_backing=elastic"), got)


class RunnerDevice(unittest.TestCase):
    """runner_device.py: the device of a runner key and its preset suffixes (the current one, then the names of cards published before the naming rule)."""

    def run_key(self, key):
        return subprocess.run(["python3", "-I", os.path.join(ROOT, ".github", "scripts", "runner_device.py"), key], capture_output=True, text=True)

    def test_r9700(self):
        self.assertEqual(self.run_key("r9700").stdout.split(), ["radeon-r9700", "34000000000", "-gfx1201-32gb,-r9700"])

    def test_strix(self):
        self.assertEqual(self.run_key("strix").stdout.split(), ["strix-halo", "0", "-gfx1151"])

    def test_unknown_runner(self):
        self.assertEqual(self.run_key("nope").returncode, 1)


if __name__ == "__main__":
    unittest.main()

