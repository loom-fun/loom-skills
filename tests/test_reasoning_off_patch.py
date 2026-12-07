"""build.py's thinking-off text (patch_reasoning_instructions with chat.reasoning_off_text) and the chat_template_kwargs
reasoning_effort selection of patch_thinking_off_efforts, on the starter control.loom: compiled alone from build.py's AST.
Without reasoning_off_text the patched program is byte-identical to the one before the field existed."""
import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STARTER = ROOT / "skills/loom-port-llm/starter"
CONTROL = (STARTER / "templates/control.loom").read_text(encoding="utf-8")
BUILD = (STARTER / "build.py").read_text(encoding="utf-8")
CHAT = {"reasoning_separator": "", "reasoning_effort_default": "high"}
INSTRUCTIONS = {"low": "low.", "high": "high.", "xhigh": "xhigh."}


def patches(chat):
    """patch_reasoning_instructions and patch_thinking_off_efforts with build.py's globals they read."""
    tree = ast.parse(BUILD)
    keep = ("sub", "patch_reasoning_instructions", "patch_thinking_off_efforts")
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in keep or
            isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "KWARGS_EFFORT_ANCHOR" for t in n.targets)]
    ns = {"hx": lambda s: s.encode().hex(), "chat": chat, "instructions": INSTRUCTIONS}
    exec(compile(ast.Module(body=body, type_ignores=[]), "build.py", "exec"), ns)
    return ns


def function(text, name):
    body = text[text.index(f"func.def @{name}("):]
    return body[:body.index("\n}\n")]


class ReasoningOff(unittest.TestCase):
    def test_without_the_field_unchanged(self):
        out = patches(dict(CHAT))["patch_reasoning_instructions"](CONTROL)
        self.assertNotIn("@reasoning_off", out)
        fn = function(out, "reasoning_instructions")
        self.assertIn("  } else {\n    scf.yield %empty : buffer\n  }", fn)
        self.assertIn('global.rodata.def @reasoning_default = bytes("686967682e")\n\nglobal.rodata.def @reasoning_name_0', out)

    def test_thinking_off_prints_the_text(self):
        out = patches({**CHAT, "reasoning_off_text": "off."})["patch_reasoning_instructions"](CONTROL)
        self.assertEqual(out.count('global.rodata.def @reasoning_off = bytes("6f66662e")'), 1)
        fn = function(out, "reasoning_instructions")
        branch = fn[fn.index("  } else {"):]
        self.assertIn("%off = global.load @reasoning_off : buffer\n    scf.yield %off : buffer", branch)

    def test_kwargs_effort_selects_thinking(self):
        out = patches(dict(CHAT))["patch_thinking_off_efforts"](CONTROL, ["off"])
        self.assertIn("%f2e, %b2e, %l2e, %t2e = func.call @json_lookup(%request, %bk, %lk, %effort_key)", out)
        self.assertIn("%value = func.call @thinking_value(%request, %use_kwargs_effort, %b2e, %l2e, %t2e, %true, %think2)", out)
        self.assertIn("%think3 = func.call @thinking_value(%request, %use_effort, %be, %le, %te, %true, %think2e)", out)
        self.assertEqual(out.count("%think3 = "), 1)


if __name__ == "__main__":
    unittest.main()
