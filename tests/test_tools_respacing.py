"""Tool definitions print the same whatever whitespace the client sent (#1795): the chat program compacts them and re-spaces
them like tojson; chat_probe's Python twin of that pipeline equals json.dumps."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STARTER = ROOT / "skills/loom-port-llm/starter"
sys.path.insert(0, str(STARTER))
try:
    import chat_probe as cp
except ModuleNotFoundError as e:   # jinja2 is not installed on the plain CI image
    raise unittest.SkipTest(f"chat_probe needs {e.name}")


class ToolRespacing(unittest.TestCase):
    def test_respaced_compact_equals_tojson(self):
        for tool in cp.TOOLS + cp.TYPED_TOOLS + cp.AWKWARD_TOOLS:
            self.assertEqual(cp.json_spaced(json.dumps(tool, ensure_ascii=False, separators=(",", ":"))), json.dumps(tool, ensure_ascii=False))

    def test_print_tool_modes(self):
        tool = cp.AWKWARD_TOOLS[0]
        self.assertEqual(cp.print_tool(tool, None, None), json.dumps(tool, ensure_ascii=False))
        self.assertEqual(cp.print_tool(tool, (",", ":"), None), json.dumps(tool, ensure_ascii=False, separators=(",", ":")))
        self.assertEqual(cp.print_tool(tool, None, 4), json.dumps(tool, ensure_ascii=False, indent=4))

    def test_program_respaces_every_tool(self):
        text = (STARTER / "templates/control.loom").read_text()
        body = text[text.index("func.def @tool_printed"):text.index("func.def @tools_body")]
        self.assertLess(body.index("@compact("), body.index("@json_spaced("))
        self.assertTrue(body.rstrip().endswith("func.return %spaced : buffer\n}"))


if __name__ == "__main__":
    unittest.main()
