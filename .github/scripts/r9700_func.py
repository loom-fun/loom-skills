"""Functional checks of one served card (devlab_perf.sh step func:V): the Loom features a card claims, on the runner.

usage: python r9700_func.py URL MODEL OUT.json [--info info.json] [--vision] [--tools]
       python r9700_func.py URL MODEL OUT.json --max-tokens N [--default-max-tokens D] [--only max_output_tokens,default_output_tokens]
                                                                                             (devlab_perf.sh step longout:V)

chat (always), tool calling (when the card's info.json claims it, or --tools), image input (the package ships a vision
tower, or --vision), max output tokens (--max-tokens N: one greedy request, thinking on, for a long report the model writes well past
N, with max_tokens N, must be accepted and stop only at the cap (finish_reason length); the check of a changed max_tokens setting),
the default output length (--default-max-tokens D, the served preset's max_tokens: the same request with NO max_tokens must either run
to D tokens and stop there, or end naturally after --past tokens (default 4096, the old default); a stop at or before --past, or a cap
other than D, fails). Same checks as the Windows red-team
harness (wincheck.py, branch wincheck/r9700). --only NAME,...: just those checks. Exit 0 when every check that applies passed;
OUT.json = {"checks": {name: {"ok", "detail"}}, "verdict": "pass" | "fail: ..."}.
"""
import argparse
import base64
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib

ap = argparse.ArgumentParser()
ap.add_argument("url")
ap.add_argument("model")
ap.add_argument("out")
ap.add_argument("--info")
ap.add_argument("--vision", action="store_true")
ap.add_argument("--tools", action="store_true")
ap.add_argument("--max-tokens", type=int, help="check that a request of this many output tokens is served to the end (max_output_tokens)")
ap.add_argument("--default-max-tokens", type=int, help="check that a request without max_tokens runs to this default (default_output_tokens)")
ap.add_argument("--past", type=int, default=4096, help="default_output_tokens: a natural end must come after this many tokens (the old default the check shows is gone)")
ap.add_argument("--only", help="comma-separated checks to run (default: every check that applies)")
a = ap.parse_args()
ONLY = set(a.only.split(",")) if a.only else None

features = {}
if a.info:
    try:
        feats = (json.load(open(a.info)).get("card") or {}).get("features") or {}
        features = {k: v.get("status") for k, v in feats.items()}
    except (OSError, ValueError):
        pass
LOAD_WAIT = float(os.environ.get("R9700_FUNC_LOAD_WAIT", 300))   # seconds a not-yet-loaded model may answer 503 "unavailable"
RETRY_S = float(os.environ.get("R9700_FUNC_RETRY_S", 5))
NOTHINK = {"chat_template_kwargs": {"enable_thinking": False}}
R = {"model": a.model, "claimed": features, "checks": {}}


def chat(messages, max_tokens=256, **extra):   # max_tokens None: the request sets none (the served preset's default applies)
    body = {"model": a.model, "messages": messages, "temperature": 0, **extra}
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    req = urllib.request.Request(a.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    # a server that has just started answers 503 "model is unavailable" until the model (and the image component, read lazily from a cold
    # disk on a fresh runner) is loaded: that is readiness, not a failure. Wait for it (at most LOAD_WAIT s); any other error, or a model
    # that never becomes available, fails the check with the server's own message.
    deadline = time.time() + LOAD_WAIT
    while True:
        try:
            # a non-streamed answer arrives whole: the read waits for the entire generation, so the timeout scales with its length
            # (at least 900 s; 60 ms per token, a decode rate of ~17 tok/s, for the long-output checks)
            with urllib.request.urlopen(req, timeout=max(900, 3 * (max_tokens or a.default_max_tokens or 0) / 50)) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code != 503 or time.time() > deadline or b"unavailable" not in (body_ := e.read()):
                e.msg = f"{e.msg}: {body_[:300].decode('utf-8', 'replace')}"
                raise
            time.sleep(RETRY_S)


def check(name, fn):
    if ONLY is not None and name not in ONLY:
        return
    try:
        ok, detail = fn()
    except Exception as e:
        ok, detail = False, f"{type(e).__name__}: {e}"
    R["checks"][name] = {"ok": ok, "detail": detail}
    print(f"check {name}: {'OK' if ok else 'FAIL'} {str(detail)[:300]}", flush=True)


def c_chat():
    t = time.time()
    msg = chat([{"role": "user", "content": "What is the capital of France? Answer in one word."}], 512, **NOTHINK)["choices"][0]["message"]
    text = (msg.get("content") or "") + " " + (msg.get("reasoning_content") or "")
    return "paris" in text.lower(), {"content": (msg.get("content") or "")[:200], "s": round(time.time() - t, 1)}


TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]


def c_tools():
    msg = chat([{"role": "user", "content": "What is the weather in Paris right now? Use the tool."}], 1024,
               tools=TOOLS, **NOTHINK)["choices"][0]["message"]
    tc = msg.get("tool_calls") or []
    ok = bool(tc) and tc[0]["function"]["name"] == "get_weather" and \
        "paris" in json.loads(tc[0]["function"]["arguments"] or "{}").get("city", "").lower()
    return ok, {"tool_calls": tc, "content": (msg.get("content") or "")[:200]}


def png(w, h, rgb):
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def c_image():
    url = "data:image/png;base64," + base64.b64encode(png(224, 224, (220, 20, 20))).decode()
    msg = chat([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                             {"type": "text", "text": "What color is this image? Answer in one word."}]}],
               512, **NOTHINK)["choices"][0]["message"]
    text = ((msg.get("content") or "") + " " + (msg.get("reasoning_content") or "")).lower()
    return "red" in text, {"content": (msg.get("content") or "")[:200]}


# A task the model accepts and that runs far past any cap these checks use, with thinking on (the reasoning counts as output): a model asked
# to count to a large number declines in a few hundred tokens, so a counting prompt measures the refusal, not the cap. Greedy, it wrote
# 35,886 tokens on Strix Halo before ending.
LONG_TASK = [{"role": "user", "content": "Write a detailed 10,000-word technical report on the design of a city-scale water distribution "
              "network: hydraulics, pump scheduling, leak detection, sensor networks, control software, maintenance planning and budgets. "
              "Use many numbered sections and subsections and be exhaustive."}]
THINK = {"chat_template_kwargs": {"enable_thinking": True}}


def c_long_output():
    """A request of N output tokens that the model would carry on past: accepted, and stopped by the cap alone (finish length at N)."""
    t = time.time()
    r = chat(LONG_TASK, a.max_tokens, **THINK)
    got, why = (r.get("usage") or {}).get("completion_tokens"), r["choices"][0].get("finish_reason")
    return why == "length" and (got or 0) >= a.max_tokens - 1, {"max_tokens": a.max_tokens, "completion_tokens": got, "finish_reason": why,
                                                     "s": round(time.time() - t, 1)}


def c_default_output():
    """The same request with no max_tokens: it runs to the served default D and stops there, or the model ends it naturally after --past
    tokens (an answer that long proves the old default is gone). A stop at or before --past fails, and so does a cap other than D."""
    t = time.time()
    r = chat(LONG_TASK, None, **THINK)
    got, why = (r.get("usage") or {}).get("completion_tokens") or 0, r["choices"][0].get("finish_reason")
    d = a.default_max_tokens
    ok = (why == "length" and d - 1 <= got <= d) or (why == "stop" and a.past < got < d)
    return ok, {"default_max_tokens": d, "past": a.past, "completion_tokens": got, "finish_reason": why, "s": round(time.time() - t, 1)}


check("chat", c_chat)
if features.get("tool_calling") == "yes" or a.tools:
    check("tool_calling", c_tools)
if features.get("image_input") == "yes" or a.vision:
    check("image_input", c_image)
if a.max_tokens:
    check("max_output_tokens", c_long_output)
if a.default_max_tokens:
    check("default_output_tokens", c_default_output)
bad = [k for k, v in R["checks"].items() if not v["ok"]]
R["verdict"] = "fail: " + ", ".join(bad) if bad else "pass"
json.dump(R, open(a.out, "w"), indent=1)
print(R["verdict"])
sys.exit(1 if bad else 0)
