"""Tool definitions print the same whatever JSON the client sent (#1795): the chat programs compact them, decode their string
escapes the way json.dumps(ensure_ascii=False) prints them, and re-space them like tojson; chat_probe holds the Python twin of
that pipeline; the agent gate sends every serialization and fails a package that prints the client's JSON as it came."""
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STARTER = ROOT / "skills/loom-port-llm/starter"
CONTROL = STARTER / "templates/control.loom"
FLASH = STARTER / "qwen4exp/template/program/shared/program/text/qwen3_8/chat.loom"
ATEM = STARTER.parent / "reference/glimmer-example/chat/atem.loom"
SCRIPTS = ROOT / "skills/loom-benchmark/scripts"


def chat_probe():
    sys.path.insert(0, str(STARTER))
    try:
        import chat_probe as cp
    except ModuleNotFoundError as e:   # jinja2 is not installed on the plain CI image
        raise unittest.SkipTest(f"chat_probe needs {e.name}")
    return cp


def function(text, name):
    """The source of func.def @NAME (up to the next top-level definition)."""
    start = text.index(f"func.def @{name}(") if f"func.def @{name}(" in text else text.index(f"func.def inline @{name}(")
    end = text.find("\n}\n", start)
    return text[start:end + 3]


class ProgramText(unittest.TestCase):
    def test_every_compacted_argument_text_is_canonicalized(self):
        """History call arguments print like the template's tojson of the parsed object (ensure_ascii off): each program that
        compacts arguments decodes their escapes right after (control.loom pythonic and XML/GLM paths, control_json.loom
        render_tool, Flash-Next text_render_tool_v2)."""
        for path in (CONTROL, STARTER / "templates/control_json.loom", FLASH):
            lines = path.read_text(encoding="utf-8").splitlines()
            for i, line in enumerate(lines):
                if "func.call @compact(%" in line and "func.decl" not in line:
                    name = line.split("=")[0].strip()
                    self.assertTrue(any(f"@tool_canonical({name})" in later for later in lines[i + 1:i + 4]), (path.name, i + 1, line))

    def test_tool_printed_compacts_canonicalizes_then_respaces(self):
        body = function(CONTROL.read_text(), "tool_printed")
        order = [body.index(f"@{name}(") for name in ("compact", "tool_canonical", "json_spaced")]
        self.assertEqual(order, sorted(order))
        self.assertTrue(body.rstrip().endswith("func.return %spaced : buffer\n}"))

    def test_glimmer_prints_tool_schemas_and_container_arguments_the_same_way(self):
        """a_raw: a tool's name, description and parameters; a_value: an object or array argument (its text is compacted by the caller)."""
        text = ATEM.read_text()
        for name, steps in (("a_raw", ("compact", "tool_canonical", "json_spaced")), ("a_value", ("tool_canonical", "json_spaced"))):
            body = function(text, name)
            order = [body.index(f"@{step}(") for step in steps]
            self.assertEqual(order, sorted(order), name)
            self.assertIn("scf.yield %spaced : buffer", body[order[-1]:], name)
        call = text[:text.index("func.call @a_value(%")]
        self.assertIn("%compacted = func.call @compact(", call[call.rindex("func.def "):])

    def test_flash_next_prints_every_tool_the_same_way(self):
        text = FLASH.read_text()
        loop = text[text.index("%raw_value = func.call @chat_range(%tools"):]
        loop = loop[:loop.index("%after_newline")]
        order = [loop.index(f"@{name}(") for name in ("compact", "tool_canonical", "json_spaced")]
        self.assertEqual(order, sorted(order))

    def test_flash_next_carries_the_starter_functions(self):
        control, flash = CONTROL.read_text(), FLASH.read_text()
        for name in ("json_spaced", "has_unicode_escape", "put_escaped", "json_reescaped", "tool_canonical"):
            self.assertEqual(function(control, name), function(flash, name), name)

    def test_variant_patches_anchor_on_the_new_tail(self):
        build = (STARTER / "build.py").read_text()
        tail = "%spaced = func.call @json_spaced(%canonical)"
        self.assertEqual(build.count(tail), 2)   # tools_compact and tools_indent
        self.assertIn(tail, function(CONTROL.read_text(), "tool_printed"))


class Twin(unittest.TestCase):
    def tools(self, cp):
        return cp.TOOLS + cp.TYPED_TOOLS + cp.AWKWARD_TOOLS

    def test_every_client_serialization_prints_like_tojson(self):
        cp = chat_probe()
        for tool in self.tools(cp):
            want = json.dumps(tool, ensure_ascii=False)
            for i, text in enumerate(cp.client_serializations(tool)):
                self.assertEqual(cp.print_tool_text(text, None, None), want, (tool["function"]["name"], i))

    def test_variants(self):
        cp = chat_probe()
        tool = cp.AWKWARD_TOOLS[0]
        for text in cp.client_serializations(tool):
            self.assertEqual(cp.print_tool_text(text, (",", ":"), None), json.dumps(tool, ensure_ascii=False, separators=(",", ":")))
            self.assertEqual(cp.print_tool_text(text, None, 4), json.dumps(tool, ensure_ascii=False, indent=4))

    def test_without_canonical_the_escaped_client_differs(self):
        cp = chat_probe()
        tool = cp.AWKWARD_TOOLS[0]
        ascii_text = json.dumps(tool)
        self.assertNotEqual(cp.json_spaced(cp.compact_text(ascii_text)), json.dumps(tool, ensure_ascii=False))
        self.assertEqual(cp.json_spaced(cp.canonical_text(cp.compact_text(ascii_text))), json.dumps(tool, ensure_ascii=False))


class Gate(unittest.TestCase):
    def test_agent_gate_serialization_check_fails_without_the_respacing(self):
        done = subprocess.run([sys.executable, "-I", str(SCRIPTS / "test_agent_golden.py")], cwd=SCRIPTS, capture_output=True, text=True)
        if "ModuleNotFoundError" in done.stderr:
            self.skipTest(done.stderr.strip().splitlines()[-1])
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertRegex(done.stdout, r"without the respacing -> False")
        self.assertRegex(done.stdout, r"with the respacing -> True")


if __name__ == "__main__":
    unittest.main()
