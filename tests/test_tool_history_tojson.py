"""A history tool call prints as the GGUF template prints it under llama.cpp b1397: the template's tojson of the parsed arguments
(spaced, UTF-8) whatever JSON text the client sent. qwen_xml / glm print a nested value as tojson (it was compact) and, for a
template that prints scalars with `| string` (Qwen3.5, Qwen3-Coder: call_scalars_python), booleans and null as True/False/None;
hermes re-dumps the parsed arguments (it printed the client's text verbatim)."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STARTER = ROOT / "skills/loom-port-llm/starter"
CONTROL = STARTER / "templates/control.loom"
FLASH = STARTER / "qwen4exp/template/program/shared/program/text/qwen3_8/chat.loom"

# llama-server b1397 --jinja POST /apply-template, the call between its name and </tool_call>, for chat_probe.NESTED_CALL plus
# "flag": true, "none": null, sent as json.dumps (spaced, ASCII-escaped).
LLAMA_B1397 = {
    "Qwen-Qwen4-35B-A3B-loom": 'search>\n<parameter=query>\nZürich, a: b\n</parameter>\n<parameter=filters>\n{"cities": ["東京", "a/b"], "near": {"lat": 1.5}}\n</parameter>\n<parameter=ids>\n[1, 2]\n</parameter>\n<parameter=empty>\n{}\n</parameter>\n<parameter=flag>\ntrue\n</parameter>\n<parameter=none>\nnull\n</parameter>\n</function>\n',
    "unsloth-Qwen3.5-2B-loom": 'search>\n<parameter=query>\nZürich, a: b\n</parameter>\n<parameter=filters>\n{"cities": ["東京", "a/b"], "near": {"lat": 1.5}}\n</parameter>\n<parameter=ids>\n[1, 2]\n</parameter>\n<parameter=empty>\n{}\n</parameter>\n<parameter=flag>\nTrue\n</parameter>\n<parameter=none>\nNone\n</parameter>\n</function>\n',
    "ggml-org-Flint-loom": 'search<arg_key>query</arg_key><arg_value>Zürich, a: b</arg_value><arg_key>filters</arg_key><arg_value>{"cities": ["東京", "a/b"], "near": {"lat": 1.5}}</arg_value><arg_key>ids</arg_key><arg_value>[1, 2]</arg_value><arg_key>empty</arg_key><arg_value>{}</arg_value><arg_key>flag</arg_key><arg_value>true</arg_value><arg_key>none</arg_key><arg_value>null</arg_value>',
    "bartowski-Qwen2.5-7B-Instruct-loom": 'search", "arguments": {"query": "Zürich, a: b", "filters": {"cities": ["東京", "a/b"], "near": {"lat": 1.5}}, "ids": [1, 2], "empty": {}, "flag": true, "none": null}}\n',
}


def chat_probe():
    sys.path.insert(0, str(STARTER))
    sys.path.insert(0, str(ROOT / "fleet"))
    try:
        import chat_probe as cp
        import gguf_stub
    except ModuleNotFoundError as e:   # jinja2 is not installed on the plain CI image
        raise unittest.SkipTest(f"chat_probe needs {e.name}")
    return cp, gguf_stub


def function(text, name):
    start = text.index(f"func.def public @{name}(") if f"func.def public @{name}(" in text else text.index(f"func.def @{name}(")
    return text[start:text.find("\n}\n", start) + 3]


class Twin(unittest.TestCase):
    def test_every_client_serialization_prints_like_llama_cpp(self):
        cp, _ = chat_probe()
        args = dict(cp.NESTED_CALL["arguments"], flag=True, none=None)
        for slug, want in LLAMA_B1397.items():
            chat = json.loads((ROOT / "fleet" / slug / "llm_config.json").read_text())["chat"]
            for i, text in enumerate(cp.client_serializations(args)):
                got = cp.render_call(chat, {"name": "search", "arguments": text})
                self.assertIn(want, got, (slug, i))

    def test_fleet_configs_verify(self):
        """verify() now checks typed and nested arguments for every generic call format, from every client serialization."""
        cp, stub = chat_probe()
        for slug in LLAMA_B1397:
            chat = json.loads((ROOT / "fleet" / slug / "llm_config.json").read_text())["chat"]
            results = cp.verify(stub.chat_template(slug), chat, chat.get("bos", ""))
            names = {r[0].split(" (")[0] for r in results}
            self.assertIn("call arguments from every client serialization", names, slug)
            self.assertIn("typed arguments", names, slug)
            self.assertEqual([r for r in results if r[1] is False], [], slug)

    def test_derive_reads_python_scalars(self):
        cp, stub = chat_probe()
        for slug, python in (("unsloth-Qwen3.5-2B-loom", True), ("Qwen-Qwen4-35B-A3B-loom", None), ("ggml-org-Flint-loom", None)):
            chat, _ = cp.derive(stub.chat_template(slug))
            self.assertEqual(chat.get("call_scalars_python"), python, slug)

    def test_verify_fails_without_python_scalars(self):
        cp, stub = chat_probe()
        slug = "unsloth-Qwen3.5-2B-loom"
        chat = json.loads((ROOT / "fleet" / slug / "llm_config.json").read_text())["chat"]
        chat.pop("call_scalars_python")
        bad = [r[0] for r in cp.verify(stub.chat_template(slug), chat, chat.get("bos", "")) if r[1] is False]
        self.assertTrue(any(name.startswith("typed arguments") for name in bad), bad)


class ProgramText(unittest.TestCase):
    def test_hermes_compacts_canonicalizes_then_respaces(self):
        body = function(CONTROL.read_text(), "render_tool")
        hermes = body[body.index("scf.if %is_hermes"):body.index("scf.if %is_pythonic")]
        order = [hermes.index(f"@{name}(%") for name in ("compact", "tool_canonical", "json_spaced")]
        self.assertEqual(order, sorted(order))
        self.assertIn("@join4(%head, %hermes_arguments, %close", hermes)

    def test_xml_and_glm_space_nested_values_and_print_python_scalars(self):
        body = function(CONTROL.read_text(), "render_tool")
        xml = body[body.index("%compact_raw = "):]
        self.assertIn("%spaced = func.call @json_spaced(%raw)", xml)
        self.assertIn("scalar.constant @@CALL_SCALARS_PYTHON@@ : i1", xml)
        self.assertIn("@py_literal(%raw)", xml)
        self.assertIn('"@@CALL_SCALARS_PYTHON@@": B(chat.get("call_scalars_python"))', (STARTER / "build.py").read_text())

    def test_flash_next_spaces_nested_values(self):
        body = function(FLASH.read_text(), "text_render_tool_v2")
        self.assertIn("%spaced = func.call @json_spaced(%raw_value)", body)
        self.assertIn("%capacity = index.add %with_arguments, %argument_bytes", body)


if __name__ == "__main__":
    unittest.main()
