"""Gate renderer for Qwen3.8 & Qwen4 XML chat formats (llm_config.json chat.call_format "qwen_xml").

Supports both:
  1. Qwen3.8 Flash-Next (chat.loom @text_chat_*_v2): leading merged system block,
     <think>\\n...\\n</think>\\n\\n, grouped <|im_start|>user\\n<tool_response>...
  2. Qwen4-35B-A3B (upstream chat_template.jinja, ggml-org/llama.cpp#33626):
     - Always opens with standalone <|im_start|>system\\nReasoning effort is set to {effort}.[\\n\\n# Tools...]<|im_end|>\\n
       (effort in {low, high, xhigh, off}, default high; off emits 'Reasoning effort is set to off.').
     - Separate <|im_start|>system\\n...<|im_end|>\\n turns for user-supplied system/developer messages.
     - Compact thinking tags: <think>...</think> (no extra newlines); generation prompt:
       <|im_start|>assistant\\n<think> (on) or <|im_start|>assistant\\n<think></think> (off).
     - Dedicated per-message tool turns: <|im_start|>tool\\nCONTENT\\n<|im_end|>\\n.
     - Text-only consecutive tool-result runs reordered by matching tool_call_id against the
       preceding assistant message's tool_calls[].id when every explicit tool_call_id resolves.
     - Concatenated <tool_call> blocks (no extra separator between content and calls or between calls).
"""

import json

MEDIA = "<__media__>"   # llama-server's media marker as llamacpp_server.sh pins it (vision_golden.py MARKER)

SYSTEM_PREFIX = "<|im_start|>system\n"
USER_PREFIX = "<|im_start|>user\n"
ASSISTANT_PREFIX = "<|im_start|>assistant\n"
ASSISTANT_THINK_PREFIX = "<|im_start|>assistant\n<think>\n"
THINK_OPEN = "<think>\n"
THINK_CLOSE = "\n</think>\n\n"
THINK_END = "</think>"
GENERATION_PLAIN = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
TURN_END = "<|im_end|>\n"
TOOL_TURN_PREFIX = "<|im_start|>user"
TOOL_ITEM_PREFIX = "\n<tool_response>\n"
TOOL_ITEM_SUFFIX = "\n</tool_response>"
SEPARATOR = "\n\n"

DEFAULT_REASONING_XHIGH = (
    "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, "
    "consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer."
)
DEFAULT_REASONING_LOW = (
    "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion "
    "without unnecessary elaboration."
)
DEFAULT_TOOLS_PREFIX = "# Tools\n\nYou have access to the following functions:\n\n<tools>"
DEFAULT_TOOLS_SUFFIX = (
    "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
    "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested "
    "within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language BEFORE the function call, "
    "but NOT after\n"
    "- If there is no function call available, answer the question like normal with your current knowledge and "
    "do not tell the user about function calls\n</IMPORTANT>"
)

QWEN4_TOOLS_PREFIX = (
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
)
QWEN4_TOOLS_SUFFIX = (
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
    "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n"
    "</parameter>\n</function>\n</tool_call>"
)

EFFORT_ALIASES = {
    "none": "none",
    "off": "off",
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "xhigh",
    "xhigh": "xhigh",
    "max": "xhigh",
}

ASCII_SPACE = " \t\n\v\f\r"


def _is_qwen4_chat(chat):
    """Detect Qwen4 chat schema from llm_config.json chat block."""
    if not isinstance(chat, dict):
        return False
    if chat.get("tool_turn_prefix", "").startswith("<|im_start|>tool"):
        return True
    ri = chat.get("reasoning_instructions")
    if isinstance(ri, dict) and "off" in ri:
        return True
    return False


def _ascii_trim(text):
    """Matches chat.loom @text_is_space: trims only ASCII whitespace (0x20 and 0x09..0x0D)."""
    return text.strip(ASCII_SPACE)


def _content_text(content):
    """Flatten string or OpenAI content-part list to text, preserving llama.cpp's media marker for images."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces = []
        for part in content:
            if isinstance(part, str):
                pieces.append(part)
            elif isinstance(part, dict) and part.get("type") in ("image_url", "image", "video_url", "video", "audio_url", "audio"):
                pieces.append(MEDIA)
            elif isinstance(part, dict):
                pieces.append(part.get("text", "") or "")
            else:
                pieces.append(str(part))
        return "".join(pieces)
    return json.dumps(content, ensure_ascii=False, separators=(",", ":"))


def _is_real_user_query(message):
    """Matches chat_history.loom @qwen38_chat_is_query: excludes <tool_response>...</tool_response> user wrappers."""
    if message.get("role") != "user":
        return False
    trimmed = _ascii_trim(_content_text(message.get("content")))
    return not (trimmed.startswith("<tool_response>") and trimmed.endswith("</tool_response>"))


def _param_value(value, qwen4=False):
    if isinstance(value, str):
        return value
    if qwen4:
        return json.dumps(value, ensure_ascii=False)
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def render_call(chat, call):
    """One tool call in Qwen3.8 / Qwen4 XML format."""
    q4 = _is_qwen4_chat(chat)
    function = call.get("function", call) if isinstance(call.get("function"), dict) else call
    name = function.get("name", "")
    arguments = function.get("arguments")
    if arguments is None:
        arguments = {}
    elif isinstance(arguments, str):
        arguments = json.loads(arguments) if arguments.strip() else {}
    params = "".join(f"<parameter={k}>\n{_param_value(v, qwen4=q4)}\n</parameter>\n" for k, v in arguments.items())
    return f"<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>"


def render_calls(chat, tool_calls):
    """All tool calls of an assistant turn joined by call_separator."""
    if not tool_calls:
        return ""
    default_sep = "" if _is_qwen4_chat(chat) else "\n"
    sep = chat.get("call_separator", default_sep)
    return sep.join(render_call(chat, call) for call in tool_calls)


def _tool_declaration(chat, tools):
    if _is_qwen4_chat(chat):
        lines = []
        for tool in tools:
            if tool.get("type") == "function" and "function" in tool:
                obj = tool
            elif "function" in tool:
                obj = {"type": "function", "function": tool["function"]}
            else:
                obj = {"type": "function", "function": tool}
            # Jinja2 |tojson uses standard json.dumps spacing (", ", ": ")
            lines.append(json.dumps(obj, ensure_ascii=False) + "\n")
        return QWEN4_TOOLS_PREFIX + "".join(lines) + QWEN4_TOOLS_SUFFIX
    seps = (",", ":") if chat.get("tools_compact") else None
    fn_only = bool(chat.get("tools_function_only", False))
    line_prefix = chat.get("tool_line_prefix", "\n")
    tool_sep = chat.get("tool_separator", "")
    items = []
    for tool in tools:
        obj = tool["function"] if fn_only and "function" in tool else tool
        items.append(line_prefix + json.dumps(obj, ensure_ascii=False, separators=seps, indent=chat.get("tools_indent")))
    prefix = chat.get("tools_prefix", DEFAULT_TOOLS_PREFIX)
    suffix = chat.get("tools_suffix", DEFAULT_TOOLS_SUFFIX)
    return prefix + tool_sep.join(items) + suffix


def _reorder_qwen4_tool_results(messages):
    """Matches Qwen4 chat_template.jinja: sort text-only tool-result runs by explicit tool_call_id."""
    out = []
    call_ids = []
    pending = []
    unresolved = False

    def flush():
        nonlocal pending, unresolved
        if not unresolved:
            pending.sort(key=lambda item: item[0])
        for _, m in pending:
            out.append(m)
        pending = []
        unresolved = False

    for msg in messages:
        if msg.get("role") != "tool":
            flush()
            if msg.get("role") == "assistant":
                call_ids = []
                for call in msg.get("tool_calls") or []:
                    if isinstance(call, dict) and call.get("id") is not None:
                        call_ids.append(str(call["id"]))
            out.append(msg)
        else:
            content = msg.get("content")
            if isinstance(content, list):
                for part in content:
                    if not isinstance(part, str) and (not isinstance(part, dict) or part.get("type") != "text"):
                        unresolved = True
            elif content is not None and not isinstance(content, str):
                unresolved = True
            cid = msg.get("tool_call_id")
            pos = None
            if cid is not None:
                scid = str(cid)
                for idx, call_id in enumerate(call_ids):
                    if call_id == scid:
                        pos = idx
                        break
            if pos is None:
                unresolved = True
            pending.append((pos if pos is not None else len(pending), msg))
    flush()
    return out


def _reasoning_instruction(chat, thinking, reasoning_effort):
    if _is_qwen4_chat(chat):
        table = chat.get("reasoning_instructions") or {
            "low": "Reasoning effort is set to low.",
            "high": "Reasoning effort is set to high.",
            "xhigh": "Reasoning effort is set to xhigh.",
            "off": "Reasoning effort is set to off.",
        }
        if not thinking:
            return table.get("off", "Reasoning effort is set to off.")
        effort = reasoning_effort if reasoning_effort is not None else chat.get("reasoning_effort_default", "high")
        if effort in table:
            return table[effort]
        return f"Reasoning effort is set to {effort}."
    if not thinking:
        return ""
    table = chat.get("reasoning_instructions") or {
        "low": DEFAULT_REASONING_LOW,
        "medium": "",
        "high": DEFAULT_REASONING_XHIGH,
        "xhigh": DEFAULT_REASONING_XHIGH,
    }
    if reasoning_effort is None:
        effort = chat.get("reasoning_effort_default", "xhigh")
    else:
        effort = EFFORT_ALIASES.get(reasoning_effort, reasoning_effort)
    if effort in table:
        return table[effort]
    return table.get(EFFORT_ALIASES.get(effort, ""), "")


def _simulate_qwen4(chat, messages, tools=None, gen=False, enable_thinking=None, reasoning_effort=None, preserve_thinking=None):
    """Exact Python model of Qwen4-35B-A3B upstream chat_template.jinja."""
    if enable_thinking is None:
        effort = reasoning_effort if reasoning_effort is not None else chat.get("reasoning_effort_default", "high")
    elif enable_thinking:
        if reasoning_effort == "off":
            raise ValueError("Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.")
        effort = reasoning_effort if reasoning_effort is not None else chat.get("reasoning_effort_default", "high")
    else:
        if reasoning_effort is not None and reasoning_effort != "off":
            raise ValueError(f"Conflicting thinking settings: enable_thinking=false with reasoning_effort={reasoning_effort}.")
        effort = "off"
    on = effort != "off"

    preserve = True if preserve_thinking is None else bool(preserve_thinking)
    bos = chat.get("bos", "")
    out = bos + "<|im_start|>system\n" + f"Reasoning effort is set to {effort}."
    if tools:
        out += "\n\n" + _tool_declaration(chat, tools)
    out += "<|im_end|>\n"

    ordered = _reorder_qwen4_tool_results(messages)
    last_user = -1
    if not preserve:
        for i, m in enumerate(ordered):
            if m.get("role") == "user":
                last_user = i

    for i, message in enumerate(ordered):
        role = "system" if message.get("role") == "developer" else message.get("role")
        if role in ("system", "user"):
            out += f"<|im_start|>{role}\n{_content_text(message.get('content'))}<|im_end|>\n"
        elif role == "assistant":
            if not preserve and i < last_user:
                reasoning = ""
            elif "reasoning_content" in message:
                reasoning = _content_text(message["reasoning_content"]).strip()
            elif "reasoning" in message:
                reasoning = _content_text(message["reasoning"]).strip()
            else:
                reasoning = ""
            content = _content_text(message.get("content")).strip()
            out += "<|im_start|>assistant\n<think>"
            if effort == "off" and not reasoning:
                out += "</think>" + content
            else:
                out += reasoning + "</think>" + content
            if message.get("tool_calls"):
                out += render_calls(chat, message["tool_calls"])
            out += "<|im_end|>\n"
        elif role == "tool":
            out += f"<|im_start|>tool\n{_content_text(message.get('content'))}\n<|im_end|>\n"
        else:
            raise ValueError(f"unsupported Qwen4 chat role: {role!r}")

    if gen:
        out += "<|im_start|>assistant\n<think>"
        if not on:
            out += "</think>"
    return out


def simulate(chat, messages, tools=None, gen=False, enable_thinking=None, reasoning_effort=None, preserve_thinking=None):
    """Exact Python model of Qwen3.8 / Qwen4 chat rendering."""
    if _is_qwen4_chat(chat):
        return _simulate_qwen4(chat, messages, tools=tools, gen=gen,
                               enable_thinking=enable_thinking,
                               reasoning_effort=reasoning_effort,
                               preserve_thinking=preserve_thinking)

    trim = _ascii_trim if chat.get("trim_content", True) else (lambda s: s)
    bos = chat.get("bos", "")
    sys_prefix = chat.get("system_prefix", SYSTEM_PREFIX)
    user_prefix = chat.get("user_prefix", USER_PREFIX)
    asst_prefix = chat.get("assistant_prefix", ASSISTANT_PREFIX)
    suffix = chat.get("suffix", TURN_END)
    sep = chat.get("tools_system_separator", SEPARATOR)
    think_open = chat.get("think_open", THINK_OPEN)
    think_close = chat.get("think_close", THINK_CLOSE)
    content_call_sep = chat.get("content_call_separator", SEPARATOR)
    tool_turn_prefix = chat.get("tool_turn_prefix", TOOL_TURN_PREFIX)
    tool_item_prefix = chat.get("tool_item_prefix", TOOL_ITEM_PREFIX)
    tool_item_suffix = chat.get("tool_item_suffix", TOOL_ITEM_SUFFIX)
    tool_turn_suffix = chat.get("tool_turn_suffix", suffix)

    toggle = chat.get("thinking", "toggle") == "toggle"
    if reasoning_effort is not None and toggle:
        canonical_effort = EFFORT_ALIASES.get(reasoning_effort, reasoning_effort)
        on = canonical_effort not in ("none", "off")
    elif enable_thinking is not None and toggle:
        on = bool(enable_thinking)
    else:
        on = bool(chat.get("thinking_default", True))

    instr = _reasoning_instruction(chat, on, reasoning_effort)
    tools_block = _tool_declaration(chat, tools) if tools else ""

    first_is_system = bool(messages) and messages[0].get("role") in ("system", "developer")
    first_sys_text = trim(_content_text(messages[0].get("content"))) if first_is_system else ""

    lead_pieces = [p for p in (instr, tools_block, first_sys_text) if p]
    out = bos
    if lead_pieces:
        out += sys_prefix + sep.join(lead_pieces) + suffix

    if preserve_thinking is None:
        keep_all = chat.get("history_think_scope", "all") == "all"
    else:
        keep_all = bool(preserve_thinking)
    cutoff = 0
    if not keep_all:
        last_query = max((i for i, m in enumerate(messages) if _is_real_user_query(m)), default=-1)
        cutoff = last_query + 1

    prior = None
    for i, message in enumerate(messages):
        role = message["role"]
        if i == 0 and first_is_system:
            prior = "system"
            continue
        if prior == "tool" and role != "tool":
            out += tool_turn_suffix
        text = trim(_content_text(message.get("content")))
        if role in ("system", "developer"):
            if text:
                out += sys_prefix + text + suffix
            prior = "system"
        elif role == "user":
            out += user_prefix + text + suffix
            prior = "user"
        elif role == "tool":
            out += ("" if prior == "tool" else tool_turn_prefix) + tool_item_prefix + text + tool_item_suffix
            prior = "tool"
        elif role == "assistant":
            keep = keep_all or i >= cutoff
            if keep:
                thought = trim(message.get("reasoning_content") or "")
                think_block = think_open + thought + think_close
            else:
                think_block = ""
            calls = render_calls(chat, message.get("tool_calls") or [])
            between = content_call_sep if (text and calls) else ""
            out += asst_prefix + think_block + text + between + calls + suffix
            prior = "assistant"
        else:
            raise ValueError(f"unsupported Qwen3.8 chat role: {role!r}")

    if prior == "tool":
        out += tool_turn_suffix
    if gen:
        out += chat.get("generation_prompt", ASSISTANT_THINK_PREFIX) if on else chat.get("generation_prompt_plain", GENERATION_PLAIN)
    return out


def raw_from_chat(chat, message, finished, thinking=None, prompt=None):
    """Rebuild generated raw token text from parsed channels."""
    q4 = _is_qwen4_chat(chat)
    on = chat.get("thinking_default", chat.get("starts_in_reasoning", True)) if thinking is None else bool(thinking)
    reasoning = message.get("reasoning_content") or ""
    content = message.get("content") or ""
    calls = render_calls(chat, message.get("tool_calls") or [])
    default_sep = "" if q4 else SEPARATOR
    between = chat.get("content_call_separator", default_sep) if (content and calls) else ""
    answer = content + between + calls
    if not (chat.get("starts_in_reasoning", True) and on):
        return answer
    end = chat.get("think_end", THINK_END)
    close = chat.get("think_close", "</think>" if q4 else THINK_CLOSE)
    after = close.split(end, 1)[1] if end in close else default_sep
    text = reasoning
    if answer or finished:
        text += end + after + answer
    return text


def raw_alternatives(chat, message, finished, thinking=None, prompt=None):
    """Canonical raw text plus whitespace variants after </think>."""
    raw = raw_from_chat(chat, message, finished, thinking, prompt)
    on = chat.get("thinking_default", chat.get("starts_in_reasoning", True)) if thinking is None else bool(thinking)
    if not (chat.get("starts_in_reasoning", True) and on):
        return [raw]
    reasoning = message.get("reasoning_content") or ""
    content = message.get("content") or ""
    calls = render_calls(chat, message.get("tool_calls") or [])
    default_sep = "" if _is_qwen4_chat(chat) else SEPARATOR
    between = chat.get("content_call_separator", default_sep) if (content and calls) else ""
    answer = content + between + calls
    if not (answer or finished):
        return [raw]
    end = chat.get("think_end", THINK_END)
    alts = [raw]
    for after in ("", "\n", "\n\n"):
        cand = reasoning + end + after + answer
        if cand not in alts:
            alts.append(cand)
    return alts
