"""chat.thinking_off_efforts (build.py patch_thinking_off_efforts): the reasoning_effort values that turn thinking off as
"none" does. The patch anchors on two lines of the starter control.loom; the patched @thinking_value treats each name
as "none" and other packages' control.loom is unchanged."""
import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STARTER = ROOT / "skills/loom-port-llm/starter"
CONTROL = (STARTER / "templates/control.loom").read_text(encoding="utf-8")
BUILD = (STARTER / "build.py").read_text(encoding="utf-8")


def patch():
    """patch_thinking_off_efforts and its helpers, compiled alone."""
    tree = ast.parse(BUILD)
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("sub", "patch_thinking_off_efforts") or
           isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "KWARGS_EFFORT_ANCHOR" for t in n.targets)]
    ns = {"hx": lambda s: s.encode().hex()}
    exec(compile(ast.Module(body=fns, type_ignores=[]), "build.py", "exec"), ns)
    return ns["patch_thinking_off_efforts"]


class ThinkingOffEfforts(unittest.TestCase):
    def test_anchors_are_in_the_template(self):
        self.assertEqual(CONTROL.count('global.rodata.def @effort_none = bytes("6e6f6e65")\n'), 1)
        self.assertEqual(CONTROL.count("      %is_none = func.call @equal(%value, %none) : (buffer, buffer) -> (i1)\n"), 1)

    def test_each_name_is_compared_and_ored(self):
        out = patch()(CONTROL, ["off", "minimal"])
        self.assertIn('global.rodata.def @effort_off_0 = bytes("6f6666")', out)
        self.assertIn('global.rodata.def @effort_off_1 = bytes("6d696e696d616c")', out)
        body = out[out.index("func.def @thinking_value("):]
        body = body[:body.index("\n}\n")]
        for i in range(2):
            self.assertIn(f"%is_off_{i} = func.call @equal(%value, %off_{i})", body)
        self.assertIn("%is_none = scalar.ori %is_none_2, %is_none_2 : i1", body)
        self.assertEqual(body.count("%is_none = "), 1)

    def test_only_the_cfg_field_applies_it(self):
        self.assertIn('if name == "control" and chat.get("thinking_off_efforts"):', BUILD)


if __name__ == "__main__":
    unittest.main()
