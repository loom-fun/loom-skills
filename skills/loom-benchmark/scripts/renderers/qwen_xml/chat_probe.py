"""Gate renderer for the Qwen3.8 XML chat format (llm_config.json chat.call_format "qwen_xml").

The starter's chat_probe.py models the chat programs the starter generates; a carried package (fleet/carried.json)
whose chat program lives in program/shared/program/text/qwen3_8/chat.loom gets its renderer here, picked by
_lib.sh / devlab_perf.sh from chat.call_format ("qwen_xml"). Pattern modelled on renderers/inkling2/chat_probe.py
(loom-skills #1566).

Format (program/shared/program/text/qwen3_8/chat.loom, chat_history.loom, chat_media.loom):
- Roles: system/developer -> <|im_start|>system\n...<|im_end|>\n; user -> <|im_start|>user\n...<|im_end|>\n;
  assistant -> <|im_start|>assistant\n...<|im_end|>\n.
- Thinking & reasoning_effort (@text_chat_begin_v2, @chat_effort):
  - enable_thinking / reasoning_effort select thinking on vs off ("none" turns thinking off).
  - Effort aliases: minimal -> low, high/max -> xhigh; medium emits no reasoning instruction; default with thinking
    on is xhigh (from chat.reasoning_effort_default).
  - When thinking is on with a non-empty reasoning instruction, it opens the single leading system block; if tools
    and/or a first system/developer message are present, they follow in order: [reasoning_instruction, tools_block,
    system_message], joined by "\n\n" (@text_tool_separator) and closed once by <|im_end|>\n.
- Native tools (@text_chat_begin_v2):
  - # Tools\n\nYou have access to the following functions:\n\n<tools>\n<tool_json>...\n</tools>\n\nIf you choose...
- XML tool calls (@text_render_tool_v2):
  - <tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>
  - String parameter values are unescaped raw UTF-8; non-string values are compact JSON (separators=(",", ":")).
  - Multiple calls in one assistant turn are joined by "\n"; non-empty trimmed content before calls is separated
    by "\n\n".
- Consecutive tool responses (@text_chat_message_v2):
  - Grouped into a single <|im_start|>user ... <|im_end|>\n turn, each item wrapped in
    \n<tool_response>\nCONTENT\n</tool_response>.
- Assistant history thinking (@text_chat_message_v2 + @qwen38_chat_history_cutoff):
  - Kept on all assistant turns by default (preserve_thinking omitted/true, history_think_scope="all"); when
    preserve_thinking=False or history_think_scope!="all", kept only for turns after the last real user query
    (user messages whose trimmed text is wrapped in <tool_response>...</tool_response> do not start a new cycle).
- Image parts (@qwen38_chat_media_content, vision_golden.py):
  - String content containing llama.cpp's media marker (<__media__>) keeps it verbatim (mtmd expands it to
    <|vision_start|><|image_pad|>...<|vision_end|>); structured content part lists map image_url/image parts to
    <__media__> and concatenate text parts in order before ASCII trimming.
- Generation prompt (@text_chat_end_v2):
  - Thinking on: <|im_start|>assistant\n<think>\n
  - Thinking off: <|im_start|>assistant\n<think>\n\n</think>\n\n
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

EFFORT_ALIASES = {
    "none": "none",
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "xhigh",
    "xhigh": "xhigh",
    "max": "xhigh",
}

ASCII_SPACE = " \t\n\v\f\r"


def _ascii_trim(text):
    """Matches chat.loom @text_is_space: trims only ASCII whitespace (0x20 and 0x09..0x0D)."""
    return text.strip(ASCII_SPACE)


def _content_text(content):
    """Flatten string or OpenAI content-part list to text, preserving llama.cpp's media marker for images."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    pieces = []
    for part in content:
        if isinstance(part, str):
            pieces.append(part)
        elif part.get("type") in ("image_url", "image"):
            pieces.append(MEDIA)
        else:
            pieces.append(part.get("text", ""))
    return "".join(pieces)


def _is_real_user_query(message):
    """Matches chat_history.loom @qwen38_chat_is_query: excludes <tool_response>...</tool_response> user wrappers."""
    if message.get("role") != "user":
        return False
    trimmed = _ascii_trim(_content_text(message.get("content")))
    return not (trimmed.startswith("<tool_response>") and trimmed.endswith("</tool_response>"))


def _param_value(value):
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def render_call(chat, call):
    """One tool call in Qwen3.8 XML format (chat.loom @text_render_tool_v2)."""
    function = call.get("function", call)
    name = function["name"]
    arguments = function.get("arguments")
    if arguments is None:
        arguments = {}
    elif isinstance(arguments, str):
        arguments = json.loads(arguments)
    params = "".join(f"<parameter={k}>\n{_param_value(v)}\n</parameter>\n" for k, v in arguments.items())
    return f"<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>"


def render_calls(chat, tool_calls):
    """All tool calls of an assistant turn joined by call_separator (default '\\n')."""
    if not tool_calls:
        return ""
    sep = chat.get("call_separator", "\n")
    return sep.join(render_call(chat, call) for call in tool_calls)


def _tool_declaration(chat, tools):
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


def _reasoning_instruction(chat, thinking, reasoning_effort):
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
    # Canonical fallback for aliased efforts (minimal -> low, high/max -> xhigh).
    return table.get(EFFORT_ALIASES.get(effort, ""), "")


def simulate(chat, messages, tools=None, gen=False, enable_thinking=None, reasoning_effort=None, preserve_thinking=None):
    """Exact Python model of program/shared/program/text/qwen3_8/chat.loom rendering."""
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

    # Resolve thinking & reasoning effort (chat.loom:1265-1280).
    toggle = chat.get("thinking", "toggle") == "toggle"
    if reasoning_effort is not None and toggle:
        canonical_effort = EFFORT_ALIASES.get(reasoning_effort, reasoning_effort)
        on = canonical_effort != "none"
    elif enable_thinking is not None and toggle:
        on = bool(enable_thinking)
    else:
        on = bool(chat.get("thinking_default", True))

    instr = _reasoning_instruction(chat, on, reasoning_effort)
    tools_block = _tool_declaration(chat, tools) if tools else ""

    # Leading system envelope: [reasoning_instruction, tools_block, first system/developer message].
    first_is_system = bool(messages) and messages[0].get("role") in ("system", "developer")
    first_sys_text = trim(_content_text(messages[0].get("content"))) if first_is_system else ""

    lead_pieces = [p for p in (instr, tools_block, first_sys_text) if p]
    out = bos
    if lead_pieces:
        out += sys_prefix + sep.join(lead_pieces) + suffix

    # Assistant history thinking retention (chat_history.loom: cutoff = 1 + last real user ordinal).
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
    """Rebuild generated raw token text from parsed channels (chat.loom @text_output_next_v2)."""
    on = chat.get("thinking_default", chat.get("starts_in_reasoning", True)) if thinking is None else bool(thinking)
    reasoning = message.get("reasoning_content") or ""
    content = message.get("content") or ""
    calls = render_calls(chat, message.get("tool_calls") or [])
    between = chat.get("content_call_separator", SEPARATOR) if (content and calls) else ""
    answer = content + between + calls
    if not (chat.get("starts_in_reasoning", True) and on):
        return answer
    end = chat.get("think_end", THINK_END)
    close = chat.get("think_close", THINK_CLOSE)
    after = close.split(end, 1)[1] if end in close else SEPARATOR
    text = reasoning
    if answer or finished:
        text += end + after + answer
    return text


def raw_alternatives(chat, message, finished, thinking=None, prompt=None):
    """Canonical raw text plus single-newline </think> variant (state 2 in chat.loom trims ASCII whitespace)."""
    raw = raw_from_chat(chat, message, finished, thinking, prompt)
    on = chat.get("thinking_default", chat.get("starts_in_reasoning", True)) if thinking is None else bool(thinking)
    if not (chat.get("starts_in_reasoning", True) and on):
        return [raw]
    reasoning = message.get("reasoning_content") or ""
    content = message.get("content") or ""
    calls = render_calls(chat, message.get("tool_calls") or [])
    between = chat.get("content_call_separator", SEPARATOR) if (content and calls) else ""
    answer = content + between + calls
    if not (answer or finished):
        return [raw]
    end = chat.get("think_end", THINK_END)
    alts = [raw]
    for after in ("\n", ""):
        cand = reasoning + end + after + answer
        if cand not in alts:
            alts.append(cand)
    return alts
