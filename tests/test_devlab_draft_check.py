"""The stale-fetch check in devlab_perf.sh and devlab_experiment.sh: model.json's draft_depth must match llm_config.json's
draft depth, except for a preset that routes between drafters (options.drafter), whose draft_depth is the block drafter's
while llm_config.json's draft is the MTP head; there both only have to draft."""
import json, os, shutil, subprocess, sys, tempfile, unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / ".github" / "scripts"


def _check(script):
    """The python heredoc that follows the stale-fetch FAIL message."""
    lines, on = [], False
    for ln in (SCRIPTS / script).read_text().splitlines(keepends=True):
        if on:
            if ln.strip() == "EOF":
                break
            lines.append(ln)
        elif "a stale fetch?" in ln:
            on = True
    return "".join(lines)


class DraftCheck(unittest.TestCase):
    def run_check(self, script, draft_depth, drafter, config_depth):
        card = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, card, True)
        preset = {"execution": {"draft_depth": draft_depth}}
        if drafter is not None:
            preset["options"] = {"drafter": drafter}
        (card / "model.json").write_text(json.dumps({"presets": {"chat": preset}}))
        (card / "llm_config.json").write_text(json.dumps({"draft": {"kind": "mtp", "depth": config_depth}} if config_depth else {}))
        return subprocess.run([sys.executable, "-c", _check(script), str(card)], capture_output=True).returncode

    def test_cases(self):
        for script in ("devlab_perf.sh", "devlab_experiment.sh"):
            with self.subTest(script=script):
                self.assertEqual(self.run_check(script, 3, None, 3), 0)       # same depth
                self.assertEqual(self.run_check(script, 0, None, 0), 0)       # no drafting
                self.assertNotEqual(self.run_check(script, 7, None, 3), 0)    # stale fetch
                self.assertEqual(self.run_check(script, 7, "auto", 3), 0)     # routed: DFlash2 depth 7 + MTP depth 3
                self.assertNotEqual(self.run_check(script, 7, "auto", 0), 0)  # routed, but llm_config.json has no draft


if __name__ == "__main__":
    unittest.main()
