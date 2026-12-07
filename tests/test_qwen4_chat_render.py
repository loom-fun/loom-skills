"""The four Qwen4-35B-A3B packages (Q4_K_M, UD-Q4, UD-Q6, UD-Q8) render every reasoning mode exactly as their GGUF's own chat
template: chat_probe.simulate (the model of the generated control.loom) on each fleet llm_config.json chat block against the
jinja template from the package's GGUF dump, for reasoning_effort low / high / xhigh / off and enable_thinking on / off, on
plain chat, multi-turn, tool-calling and image conversations.

Thinking off is chat.reasoning_off_text ("off." after the lead "Reasoning effort is set to "): reasoning_instructions has no
"off" entry, and build.py prints that text with thinking off.

Image parts are modeled as gen_chat_vision.py renders them: img_begin + the image's tokens + img_end, text parts joined with a
newline between two text parts and none next to an image (llama.cpp server). The template prints <|image_pad|> for the image;
the kit side uses the same placeholder in its place."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fleet"))
sys.path.insert(0, str(ROOT / "skills/loom-port-llm/starter"))
import json  # noqa: E402

import gguf_stub  # noqa: E402

SLUGS = ["Qwen-Qwen4-35B-A3B-loom", "Qwen4-35B-A3B-UD-Q4_K_XL-loom", "Qwen4-35B-A3B-UD-Q6_K_XL-loom", "Qwen4-35B-A3B-UD-Q8_K_XL-loom"]
MODES = [{"reasoning_effort": e} for e in ("low", "high", "xhigh", "off")] + [{"enable_thinking": True}, {"enable_thinking": False}, {}]
PAD = "<|image_pad|>"
IMAGE_TURNS = [
    ("image then text", [{"type": "image"}, {"type": "text", "text": "Describe it."}]),
    ("text, image, text", [{"type": "text", "text": "Before"}, {"type": "image_url", "image_url": {"url": "x"}}, {"type": "text", "text": "after."}]),
]


def kit_content(parts, vision):
    """The message text control.loom renders for an image part list (gen_chat_vision.py @vision_content)."""
    out, prev_text = "", False
    for p in parts:
        if p["type"] == "text":
            out += ("\n" if prev_text else "") + p["text"]
            prev_text = True
        else:
            out += vision["img_begin"] + PAD + vision["img_end"]
            prev_text = False
    return out


def label(kw):
    return ", ".join(f"{k}={v}" for k, v in kw.items()) or "default"


class Qwen4ChatRender(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import chat_probe
        except ModuleNotFoundError as e:
            raise unittest.SkipTest(f"chat_probe needs {e.name}")
        cls.cp = chat_probe
        cls.pkgs = {}
        for slug in SLUGS:
            cfg = json.loads((ROOT / "fleet" / slug / "llm_config.json").read_text())
            cls.pkgs[slug] = (cfg, chat_probe.Template(gguf_stub.chat_template(slug), cfg["chat"].get("bos", ""), ""))

    def check(self, slug, name, msgs, tools, kit_msgs=None):
        cfg, T = self.pkgs[slug]
        for kw in MODES:
            with self.subTest(slug=slug, case=name, mode=label(kw)):
                ref = T.render(msgs, tools=tools, gen=True, **kw)
                got = self.cp.simulate(cfg["chat"], kit_msgs or msgs, tools, gen=True, **kw)
                self.assertEqual(got, ref)

    def test_thinking_off_says_off(self):
        for slug in SLUGS:
            cfg, T = self.pkgs[slug]
            msgs = [{"role": "user", "content": "Hi"}]
            for kw in ({"enable_thinking": False}, {"reasoning_effort": "off"}):
                with self.subTest(slug=slug, mode=label(kw)):
                    got = self.cp.simulate(cfg["chat"], msgs, gen=True, **kw)
                    self.assertIn("Reasoning effort is set to off.<|im_end|>", got)
                    self.assertTrue(got.endswith("<think></think>"), got[-40:])

    def test_conversations(self):
        for slug in SLUGS:
            for name, msgs, tools in self.cp.CONVERSATIONS:
                self.check(slug, name, msgs, tools)

    def test_images(self):
        for slug in SLUGS:
            vision = self.pkgs[slug][0]["vision"]
            for name, parts in IMAGE_TURNS:
                for tools in (None, self.cp.TOOLS):
                    msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": parts}]
                    kit = [msgs[0], {"role": "user", "content": kit_content(parts, vision)}]
                    self.check(slug, name + (" + tools" if tools else ""), msgs, tools, kit)

    def test_verify_clean(self):
        """chat_probe.verify (the port-time check) finds no difference; a None is an effort the package accepts and the
        template refuses (UD: "minimal" as thinking off)."""
        for slug in SLUGS:
            cfg, _ = self.pkgs[slug]
            bad = [(n, d) for n, ok, d in self.cp.verify(gguf_stub.chat_template(slug), cfg["chat"], cfg["chat"].get("bos", ""), "")
                   if ok is False]
            self.assertEqual(bad, [], slug)


if __name__ == "__main__":
    unittest.main()
