"""A template whose system block is always printed as "Reasoning effort is set to <effort>." with "off" one more effort
(Qwen4-35B-A3B): chat_probe derives system_lead "Reasoning effort is set to " + per-effort sentences, thinking always."""
import sys
import unittest
from pathlib import Path

STARTER = Path(__file__).resolve().parents[1] / "skills/loom-port-llm/starter"

TEMPLATE = (
    "{%- set rt = reasoning_effort | default(none) -%}"
    "{%- if enable_thinking is defined and enable_thinking is not none and not enable_thinking -%}{%- set effort = 'off' -%}"
    "{%- else -%}{%- set effort = rt if rt is not none else 'high' -%}{%- endif -%}"
    "{%- if effort not in ('xhigh', 'high', 'low', 'off') -%}{{- raise_exception('bad effort') -}}{%- endif -%}"
    "{{- '<|im_start|>system\\nReasoning effort is set to ' + effort + '.<|im_end|>\\n' -}}"
    "{%- for m in messages -%}"
    "{%- if m.role == 'assistant' -%}{{- '<|im_start|>assistant\\n<think>' + (m.reasoning_content or '') + '</think>' + m.content + '<|im_end|>\\n' -}}"
    "{%- else -%}{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' -}}{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n<think>' -}}{%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}{%- endif -%}"
)


class EffortOff(unittest.TestCase):
    def test_derives(self):
        sys.path.insert(0, str(STARTER))
        try:
            import chat_probe as cp
        except ModuleNotFoundError as e:
            raise unittest.SkipTest(f"chat_probe needs {e.name}")
        chat, _ = cp.derive(TEMPLATE)
        self.assertEqual(chat["system_lead"], "Reasoning effort is set to ")
        self.assertEqual(chat["reasoning_instructions"], {"low": "low.", "high": "high.", "xhigh": "xhigh."})
        self.assertEqual(chat["reasoning_effort_default"], "high")
        self.assertEqual(chat["thinking"], "always")
        self.assertEqual(chat["generation_prompt"], "<|im_start|>assistant\n<think>")
        bad = [(n, d) for n, ok, d in cp.verify(TEMPLATE, chat) if ok is False]
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
