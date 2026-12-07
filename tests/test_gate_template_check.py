"""The agent and vision gates compare each request's kit rendering with the GGUF's own chat template
(bench_common.template_compare) and fail on a difference: a kit rendering the template differently is otherwise invisible,
because llama.cpp is fed the kit's rendering too."""
import copy
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fleet"))

# agent_golden.py's scripted history: nested, non-ASCII arguments sent ASCII-escaped, two calls in one turn.
SCRIPTED = [{"role": "system", "content": "You are a helpful assistant. Use the tools when they help."},
            {"role": "user", "content": "Weather in Zürich, then (24 - 12) × 3.5?"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_0", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps(
                    {"city": "Zürich", "tags": ["Zürich", {"k": "東京"}]})}},
                {"id": "call_1", "type": "function", "function": {"name": "calculator", "arguments": json.dumps(
                    {"expression": "(24 - 12) × 3.5 — 東京 \U0001f600"})}}]},
            {"role": "tool", "tool_call_id": "call_0", "content": "18 °C"},
            {"role": "tool", "tool_call_id": "call_1", "content": "42.0"}]
# A live tool loop: the server returns compact argument strings and reasoning_content.
LOOP = [{"role": "system", "content": "Use the tools."}, {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": "", "reasoning_content": "Need it.", "tool_calls": [
            {"id": "c0", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Paris","opts":{"ok":true}}'}}]},
        {"role": "tool", "tool_call_id": "c0", "content": '{"temp_c": 18}'}]
SLUGS = ["Qwen-Qwen4-35B-A3B-loom", "unsloth-Qwen3.5-2B-loom", "ggml-org-Flint-loom", "bartowski-Qwen2.5-7B-Instruct-loom"]


def modules():
    sys.path.insert(0, str(ROOT / "skills/loom-benchmark/scripts"))
    try:
        import bench_common
        import gguf_stub
    except ModuleNotFoundError as e:   # jinja2 / tokenizers are not installed on the plain CI image
        raise unittest.SkipTest(f"bench_common needs {e.name}")
    return bench_common, gguf_stub


class TemplateCheck(unittest.TestCase):
    def setUp(self):
        self.B, stub = modules()
        cp = self.B.chat_probe
        self.cp = cp
        self.pkgs = {}
        for slug in SLUGS:
            chat = json.loads((ROOT / "fleet" / slug / "llm_config.json").read_text())["chat"]
            self.pkgs[slug] = chat, cp.Template(stub.chat_template(slug), chat.get("bos", ""), "")

    def test_fleet_kits_render_like_the_template(self):
        for slug, (chat, T) in self.pkgs.items():
            for name, msgs in (("scripted", SCRIPTED), ("loop", LOOP)):
                for thinking in (None, True, False):
                    with self.subTest(slug=slug, conversation=name, thinking=thinking):
                        self.assertEqual(self.B.template_compare(T, chat, msgs, self.cp.TOOLS, thinking)[0], True)

    def test_a_kit_that_renders_differently_fails(self):
        """A kit printing nested arguments compact, or Qwen4's thinking-off line without "off.", fails."""
        chat, T = self.pkgs["Qwen-Qwen4-35B-A3B-loom"]
        old = {k: v for k, v in chat.items() if k != "reasoning_off_text"}
        self.assertIs(self.B.template_compare(T, old, LOOP, self.cp.TOOLS, False)[0], False)
        real = self.cp.render_call
        try:
            self.cp.render_call = lambda c, call: real(c, {**call, "arguments": json.loads(call["arguments"]) if isinstance(
                call["arguments"], str) else call["arguments"]}).replace(", ", ",").replace(": ", ":")
            ok, detail = self.B.template_compare(T, chat, SCRIPTED, self.cp.TOOLS, None)
        finally:
            self.cp.render_call = real
        self.assertIs(ok, False, detail)

    def test_refusal_is_none_and_kit_crash_raises(self):
        chat, T = self.pkgs["Qwen-Qwen4-35B-A3B-loom"]
        bad = copy.deepcopy(LOOP)
        bad[2]["tool_calls"][0]["function"]["arguments"] = "{not json"
        self.assertIsNone(self.B.template_compare(T, chat, bad, self.cp.TOOLS, None)[0])
        real = self.cp.simulate
        try:
            self.cp.simulate = lambda *a, **k: 1 / 0
            with self.assertRaises(ZeroDivisionError):
                self.B.template_compare(T, chat, LOOP, self.cp.TOOLS, None)
        finally:
            self.cp.simulate = real

    def test_package_template_is_none_without_gguf(self):
        P = self.B.Package.__new__(self.B.Package)
        P.cfg, P.chat = {"gguf": "/nonexistent.gguf", "eos_id": 0}, {}
        self.assertIsNone(P.template())
        self.assertEqual(P.template_check(LOOP)[0], None)

    def test_date_line_only_for_a_kit_that_declares_it(self):
        chat, T = self.pkgs["Qwen-Qwen4-35B-A3B-loom"]

        class Dated:
            def render(self, *a, **k):
                text = T.render(*a, **k)
                return text.replace("<|im_start|>user", "Current date: 2026-01-01\n<|im_start|>user", 1)
        self.assertIs(self.B.template_compare(Dated(), chat, LOOP, self.cp.TOOLS, None)[0], False)
        self.cp.TEMPLATE_DATELESS = True
        try:
            self.assertIs(self.B.template_compare(Dated(), chat, LOOP, self.cp.TOOLS, None)[0], True)
        finally:
            del self.cp.TEMPLATE_DATELESS


if __name__ == "__main__":
    unittest.main()
