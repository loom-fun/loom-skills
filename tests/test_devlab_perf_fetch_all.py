"""devlab_perf.sh fetch_card with FETCH_ALL_PARAMS=1: the card fetched for one preset also gets the parameter files of every
other program set, on the default device (Strix Halo) and on a device preset's runner (R9700) alike."""
import json, os, shlex, shutil, subprocess, tempfile, unittest
from pathlib import Path

SCRIPT = os.path.join(os.path.dirname(__file__), "..", ".github", "scripts", "devlab_perf.sh")

CARD = {"presets": {"chat": {"variant": "v", "programs": "source"},
                    "chat-r9700": {"variant": "v", "programs": "r9700"},
                    "chat-long": {"variant": "v", "programs": "source"}},
        "variants": {"v": {}}, "programs": {"source": {}, "r9700": {}}}
PARAMS = {"chat": ["model.gguf", "mmproj.gguf"], "chat-long": ["model.gguf", "mmproj.gguf"],
          "chat-r9700": ["model.gguf", "mtp-r9700.gguf"]}


def _fn():
    lines, on = [], False
    for ln in Path(SCRIPT).read_text().splitlines(keepends=True):
        if ln.startswith("fetch_card()"):
            on = True
        if on:
            lines.append(ln)
            if ln.startswith("}"):
                break
    return "".join(lines)


@unittest.skipIf(os.name == "nt", "devlab_perf.sh runs on the Linux DevLab runners only")
class FetchAll(unittest.TestCase):
    def fetch(self, rsuf, all_params, old_marker=None):
        work = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, work, True)
        if old_marker:   # a card directory an earlier job left on the runner (default set only), marked complete by an older script
            old = work / "_card" / "o_card" / "parameter"
            old.mkdir(parents=True)
            (old / "model.gguf").write_text("model.gguf")
            (old.parent / ".fetched").write_text(old_marker.replace("REV", "b" * 40) + "\n")
        (work / "out").mkdir()
        fetcher = work / "root" / ".venv" / "bin" / "loom-fetch"
        fetcher.parent.mkdir(parents=True)
        # Mock only transport: curl serves the card's model.json, loom-fetch writes a preset's parameter files.
        fetcher.write_text("#!/usr/bin/env python3\nimport json, os, sys\n"
                           "a = dict(x.split('=', 1) for x in sys.argv[2:] if '=' in x)\n"
                           f"params = {json.dumps(PARAMS)}\n"
                           "pre = a.get('--preset', 'chat'); out = a['--output']\n"
                           "os.makedirs(out + '/parameter', exist_ok=True)\n"
                           f"card = {json.dumps(CARD)}\n"
                           "card['presets'] = {pre: card['presets'][pre]}; json.dump(card, open(out + '/model.json', 'w'))\n"
                           "[open(out + '/parameter/' + f, 'w').write(f) for f in params[pre]]\n")
        fetcher.chmod(0o755)
        curl = ('curl() { case "$*" in *api/models*) echo "{\\"sha\\": \\"' + "b" * 40 + '\\"}";; '
                f'*model.json*) printf %s {shlex.quote(json.dumps(CARD))} > "${{@: -1}}";; *) : > "${{@: -1}}";; esac; }}')
        script = (f"WORK={work}; out={work}/out; root={work}/root; RSUF={rsuf}; FETCH_ALL_PARAMS={int(all_params)}; FETCH_FREE_GB=0\n"
                  f"step() {{ :; }}\n{curl}\n{_fn()}\nfetch_card o/card && ls \"$CARD_DIR/parameter\"")
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return set(r.stdout.split())

    def test_strix_rebuild_gets_the_r9700_sidecar(self):
        got = self.fetch("", True)
        self.assertTrue({"model.gguf", "mmproj.gguf", "mtp-r9700.gguf"} <= got, got)

    def test_r9700_rebuild_gets_the_default_set_files(self):
        got = self.fetch("-r9700", True)
        self.assertTrue({"model.gguf", "mmproj.gguf", "mtp-r9700.gguf"} <= got, got)

    def test_card_left_by_the_old_default_only_fetch_is_fetched_again(self):
        got = self.fetch("", True, old_marker="REV all")
        self.assertIn("mtp-r9700.gguf", got)

    def test_no_rebuild_fetches_its_own_preset_only(self):
        self.assertNotIn("mtp-r9700.gguf", self.fetch("", False))
        self.assertNotIn("mmproj.gguf", self.fetch("-r9700", False))


if __name__ == "__main__":
    unittest.main()
