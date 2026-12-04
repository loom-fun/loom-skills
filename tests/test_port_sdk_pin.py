"""port.sh serves a generated package on the SDK it pins (llm_config.json "sdk"): after the build and before the serve stage it
switches to ensure_sdk.sh's root for pkg/llm_config.json and records it in loom_root, so a kit pinned to another SDK than the
runner's install (hrx-loom 0.3.0 next to a 0.2.0 install) is never served by the wrong loom-serve."""
import os
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = os.path.join(ROOT, "skills", "loom-port-llm", "port.sh")


class PortPin(unittest.TestCase):
    def test_package_pin_before_serve(self):
        s = open(PORT, encoding="utf-8").read()
        build, serve = s.index('step "3/6 build"'), s.index('step "4/6 serve"')
        stage = s[build:serve]
        i = stage.index('use_root "$("$S/ensure_sdk.sh" "$root" pkg/llm_config.json)"')
        self.assertGreater(i, stage.index('"$K/build.py" cfg.json pkg'))
        self.assertIn('echo "$root" > loom_root', stage[i:])
        self.assertIn('if [ -z "$catalog$family" ]; then', stage[:i])


if __name__ == "__main__":
    unittest.main()
