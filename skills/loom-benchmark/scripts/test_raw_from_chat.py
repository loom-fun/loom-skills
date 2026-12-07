"""Unit tests of raw_from_chat's channel reconstruction (bench_common.Package): python test_raw_from_chat.py

The harmony case is engine#3876: gpt-oss-20b's prompt ends "<|start|>assistant", so the reply writes its own
"<|channel|>analysis<|message|>" ... "<|end|><|start|>assistant<|channel|>final<|message|>" headers and the analysis
comes back as reasoning_content. Rebuilding only the content dropped that channel, so all 24 compare rows were
"unpublished" (reply cut inside the analysis) or "not in golden top-5" (golden starts with the analysis header).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_common as P  # noqa: E402

R, A = "The user asks. So answer.", "Paris"
HARMONY_PROMPT = '<|start|>user<|message|>hi<|end|><|start|>assistant'
HARMONY = {   # fleet/unsloth-gpt-oss-20b-loom/llm_config.json "chat", the fields this rebuild reads
    "thinking": "always", "thinking_default": True, "starts_in_reasoning": False,
    "think_open": "<|channel|>analysis<|message|>", "think_end": "<|end|>", "think_close": "<|end|>",
    "assistant_prefix": "<|start|>assistant<|channel|>final<|message|>", "content_call_separator": "",
}
GEMMA = {   # fleet/unsloth-gemma-4-12B-it-loom: the prompt already opens (and closes) the thought channel
    "thinking": "toggle", "thinking_default": False, "starts_in_reasoning": False,
    "think_open": "<|channel>thought\n", "think_end": "<channel|>", "think_close": "\n<channel|>",
    "assistant_prefix": "<|turn>model\n", "content_call_separator": "",
}
QWEN = {   # fleet/unsloth-Qwen3-4B-Instruct-2507-loom: the prompt opens the answer turn
    "thinking": "never", "thinking_default": False, "starts_in_reasoning": False,
    "think_open": "<think>\n", "think_end": "</think>", "think_close": "\n</think>\n\n",
    "assistant_prefix": "<|im_start|>assistant\n", "content_call_separator": "\n",
}


def raw(chat, message, finished, thinking=None, prompt=None):
    """raw_from_chat over a chat block alone (Package's constructor needs a tokenizer)."""
    pkg = object.__new__(P.Package)
    pkg.chat = chat
    return P.Package.raw_from_chat(pkg, message, finished, thinking, prompt)


REPLY = {"role": "assistant", "content": A, "reasoning_content": R}
CASES = [   # (name, chat, message, finished, thinking, prompt, expected)
    ("harmony: both channels rebuilt", HARMONY, REPLY, True, None, HARMONY_PROMPT,
     "<|channel|>analysis<|message|>" + R + "<|end|><|start|>assistant<|channel|>final<|message|>" + A),
    ("harmony: cut inside the analysis, no answer yet", HARMONY, {"content": "", "reasoning_content": R}, False, None,
     HARMONY_PROMPT, "<|channel|>analysis<|message|>" + R),
    ("harmony: no reasoning_content (answered in the final channel)", HARMONY, {"content": A}, True, None,
     HARMONY_PROMPT, A),
    ("harmony: thinking off", HARMONY, REPLY, True, False, HARMONY_PROMPT, A),
    ("gemma 4: the prompt already opened the thought channel", GEMMA, REPLY, True, True,
     "<|turn>model\n<|channel>thought\n", A),
    ("qwen: the prompt already opened the answer turn", QWEN, REPLY, True, True,
     "<|im_start|>assistant\n", A),
    ("no prompt given: nothing is invented", HARMONY, REPLY, True, None, None, A),
]

bad = 0
for name, chat, msg, fin, think, prompt, want in CASES:
    got = raw(chat, msg, fin, think, prompt)
    if got == want:
        print(f"ok   {name}")
    else:
        bad += 1
        print(f"FAIL {name}\n     want {want!r}\n     got  {got!r}")
print(f"test_raw_from_chat: {'ok' if not bad else f'{bad} case(s) FAILED'}")
sys.exit(1 if bad else 0)
