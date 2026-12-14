#!/usr/bin/env python3
"""Inkling-2-Mini control program (chat/inkling2.loom, appended to control.loom): print tool definitions and history call
arguments as the GGUF template's tojson prints them, whatever JSON serialization the client sent.

usage: ink_tool_canon.py IN_control.loom OUT_control.loom

The inkling2 chat format copies JSON strings raw (@ink_quote_raw, @json_range), so a client that escapes non-ASCII as \\uXXXX
(Python requests json=, httpx < 0.28, .NET) or sends call arguments serialized with json.dumps' default ensure_ascii gets a
different prompt from one that sends UTF-8 (agent gate: serialization_ok). This adds the starter's canonicalizer
(templates/control.loom @has_unicode_escape, @put_escaped, @json_reescaped, @tool_canonical, renamed @ink_*) and applies it to
the tool declaration block's JSON and to @ink_args_sorted's result: every string decoded and printed again as
json.dumps(ensure_ascii=False) prints it, only when the text holds a \\u or \\/ escape. Idempotent: a patched file is refused.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STARTER = os.path.join(HERE, "templates", "control.loom")
NAMES = ("has_unicode_escape", "put_escaped", "json_reescaped", "tool_canonical")


def starter_functions():
    """The four starter functions (with their leading comments), renamed @ink_<name>."""
    text = open(STARTER, encoding="utf-8").read()
    out = []
    for name in NAMES:
        m = re.search(r"((?://[^\n]*\n)*)func\.def @%s\(.*?\n}\n" % name, text, re.S)
        if not m:
            sys.exit(f"{STARTER}: no @{name}")
        out.append(m.group(0))
    body = "\n".join(out)
    for name in NAMES:
        body = re.sub(r"@%s\b" % name, "@ink_" + name, body)
    return body


def patch(src):
    if "@ink_tool_canonical" in src:
        sys.exit("already patched (@ink_tool_canonical present)")
    anchor = "// Tool-call arguments object: top-level keys sorted"
    if src.count(anchor) != 1:
        sys.exit("no single @ink_args_sorted comment to insert before")
    src = src.replace(anchor, starter_functions() + "\n" + anchor, 1)
    # @ink_args_sorted: canonical result
    begin = src.index("func.def @ink_args_sorted(")
    end = src.index("\n}\n", begin)
    fn = src[begin:end]
    old = "  func.return %result : buffer"
    if fn.count(old) != 1:
        sys.exit("@ink_args_sorted: no single return")
    fn = fn.replace(old, "  %canonical = func.call @ink_tool_canonical(%result) : (buffer) -> (buffer)\n"
                         "  func.return %canonical : buffer")
    src = src[:begin] + fn + src[end:]
    # @ink_tools_block: canonical declaration JSON
    old = "    %block = func.call @join4(%declare_open, %body, %rbracket, %end_msg) : (buffer, buffer, buffer, buffer) -> (buffer)"
    if src.count(old) != 1:
        sys.exit("@ink_tools_block: no single block join")
    new = ("    %canonical_body = func.call @ink_tool_canonical(%body) : (buffer) -> (buffer)\n"
           "    %block = func.call @join4(%declare_open, %canonical_body, %rbracket, %end_msg) : (buffer, buffer, buffer, buffer) -> (buffer)")
    return src.replace(old, new, 1)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src = open(sys.argv[1], encoding="utf-8").read()
    open(sys.argv[2], "w", encoding="utf-8", newline="\n").write(patch(src))


if __name__ == "__main__":
    main()
