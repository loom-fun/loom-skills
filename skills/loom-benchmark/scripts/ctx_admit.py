"""Native-context admission probe (a check, not a gate): does loom-serve ADMIT a request of ~the package's full context?

One streaming chat request whose prompt is ~context_capacity tokens (real text, minus the answer budget). Admitted = the
server accepts it and starts (status 200, or an active request on /v1/status); refused = an HTTP 4xx/503 (a KV pool or
memory budget below the context). The request is then cancelled (the connection is closed, max_tokens is 1) and the
script waits for the server to go idle again: no long prefill, no generation. Seconds, not the many minutes a full-context
prefill takes. A card must not claim a context its server refuses.

usage: ctx_admit.py PKG LOOM_URL [--out FILE] [--wait 120] [--tokens N] [--complete [SECONDS]]
(--tokens: a prompt of N tokens instead of the native context; --complete: do not cancel, wait for the one-token answer of the full prefill
(default 1800 s) and print "COMPLETED ..." or the failure: a full-context request that really finishes, not only one that starts)
--features (with --complete): the full-context request uses every feature the card advertises: the template's default thinking, a
tool definition, and (a package with image input) the vision gate's "shapes" image and question after the text; it must finish
with an answer about the image (vision_golden.about_shapes), then the image question alone on the same server must too.
Every request is greedy (temperature 0): a package's sampling defaults do not apply.
Prints "ADMITTED n tokens (...)" or "REFUSED n tokens: HTTP ...". Exit status 1 on a refusal or no answer.
"""
import argparse
import json
import os
import sys
import threading
import time

import requests

from bench_common import Package, doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pkg")
    ap.add_argument("url")
    ap.add_argument("--out", default=None)
    ap.add_argument("--preset", default=os.environ.get("LOOM_PRESET") or None, help="the preset the server serves (default: LOOM_PRESET, else the first)")
    ap.add_argument("--tokens", type=int, default=None, help="prompt tokens (default: the native context minus the answer)")
    ap.add_argument("--over-capacity", action="store_true", help="check rejection above capacity and a healthy follow-up")
    ap.add_argument("--wait", type=float, default=120, help="seconds to wait for an admission or a refusal")
    ap.add_argument("--complete", type=float, nargs="?", const=1800, default=None, help="wait this long (default 1800 s) for the request to finish instead of cancelling it")
    ap.add_argument("--features", action="store_true", help="with --complete: thinking, a tool definition and the image (package with image input); the answer must be about the image")
    a = ap.parse_args()
    P = Package(a.pkg)
    card = json.load(open(os.path.join(a.pkg, "model.json")))
    presets = card["presets"]   # the served preset (--preset, else LOOM_PRESET as _lib.sh exports it), else the first
    context = (presets.get(a.preset) or next(iter(presets.values())))["execution"]["context_capacity"]
    thinking = False if P.chat.get("thinking") == "toggle" else None
    extra = {"chat_template_kwargs": {"enable_thinking": False}} if thinking is False else {}
    extra["temperature"] = 0   # greedy whatever the package's sampling defaults
    if a.features and a.complete is None:
        ap.error("--features needs --complete")
    if a.features:
        sys.exit(features(a, P, card, context))
    overhead = len(P.ids(P.render_messages([{"role": "user", "content": "x"}], None, thinking)))
    n = context + 1000 if a.over_capacity else a.tokens or context - 1 - overhead - 64
    ids = P.ids(doc(32000))
    while len(ids) < n:
        ids = ids + ids
    prompt = P.tok.decode(ids[:n])
    if a.over_capacity:
        if len(P.ids(prompt)) <= context:
            raise ValueError("over-capacity probe did not exceed the served context")
        def completion(content):
            return requests.post(a.url + "/v1/chat/completions", timeout=600, json={
                "model": P.model_id, "messages": [{"role": "user", "content": content}], "max_tokens": 16, **extra})
        refused = completion(prompt)
        healthy = completion("Say OK.").status_code == 200
        result = {"pass": refused.status_code == 400 and healthy, "status": refused.status_code,
                  "healthy": healthy, "context": context}
        print(json.dumps(result))
        if a.out:
            with open(a.out, "w") as output:
                json.dump(result, output)
        sys.exit(0 if result["pass"] else 1)
    got = {}

    def post():
        try:
            r = requests.post(a.url + "/v1/chat/completions", stream=True, timeout=(30, a.wait + 600 + (a.complete or 0)), json={   # --complete: no byte arrives before the prefill ends
                "model": P.model_id, "messages": [{"role": "user", "content": prompt}], "max_tokens": 1,
                "stream": True, **extra})
            got["resp"] = r
            got["status"] = r.status_code
            if r.status_code != 200:
                got["body"] = r.text[:200]
            elif a.complete is not None:
                got["text"] = "".join(x.decode("utf-8", "replace") for x in r.iter_lines() if x)
                got["finished"] = time.time()
        except Exception as e:  # the connection closed below
            got.setdefault("error", str(e)[:200])

    def active():
        return requests.get(a.url + "/v1/status", timeout=10).json()["data"][0]["loom"]["status"]["active_requests"]

    threading.Thread(target=post, daemon=True).start()
    t0 = time.time()
    running = False
    while time.time() - t0 < a.wait and "status" not in got and "error" not in got:
        time.sleep(0.5)
        running = active() > 0
        if running:
            break
    admitted = got.get("status") == 200 or (running and "status" not in got)
    if admitted and a.complete is not None:   # the full-context request must finish: a non-empty answer within the wait
        while "finished" not in got and "error" not in got and time.time() - t0 < a.complete:
            time.sleep(2)
        ok = "finished" in got and '"finish_reason"' in got.get("text", "") and "error" not in got
        msg = (f"COMPLETED {n} tokens of a {context}-token context in {got['finished'] - t0:.0f}s" if ok else
               f"NOT COMPLETED {n} tokens of a {context}-token context after {time.time() - t0:.0f}s: {got.get('error') or got.get('text', '')[:200] or 'no answer'}")
        print(msg, flush=True)
        if a.out:
            json.dump({"admitted": True, "completed": ok, "tokens": n, "context": context, "detail": msg}, open(a.out, "w"), indent=1)
        sys.exit(0 if ok else 1)
    # Cancel: closing the connection makes the server drop the request; then it must go idle again (no long prefill).
    idle = True
    if "resp" in got:
        got["resp"].close()
    if admitted:
        t1 = time.time()
        while active() and time.time() - t1 < 60:
            time.sleep(1)
        idle = not active()
    if admitted and not idle:
        msg = f"ADMITTED {n} tokens of a {context}-token context, but the server did not cancel the request within 60s (WARN: later steps may stall)"
    elif admitted:
        msg = f"ADMITTED {n} tokens of a {context}-token context ({time.time() - t0:.1f}s, then cancelled)"
    elif "status" in got or "error" in got:
        msg = f"REFUSED {n} tokens of a {context}-token context: HTTP {got.get('status')} {got.get('body') or got.get('error')}"
    else:
        msg = f"NO ANSWER for {n} tokens of a {context}-token context within {a.wait:.0f}s"
    print(msg, flush=True)
    if a.out:
        json.dump({"admitted": admitted, "tokens": n, "context": context, "detail": msg}, open(a.out, "w"), indent=1)
    sys.exit(0 if admitted else 1)


TOOL = {"type": "function", "function": {"name": "get_weather", "description": "Current weather of a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}


def features(a, P, card, context):
    """--complete --features: one request of ~the served context with thinking (the template default), a tool definition and, when the
    package takes images, the "shapes" image and question after the text. Exit status 0 when it finishes with an answer about the image
    (a text-only package: any non-empty answer) and the image question alone then passes on the same server."""
    image = bool((card.get("services") or {}) and any("image" in (s.get("components") or {}) for s in card["services"].values()))
    if image:
        import vision_golden as vg
        im = vg.builtin_images()["shapes"]
        im = im[0] if isinstance(im, tuple) else im
        image_part = {"type": "image_url", "image_url": {"url": vg.data_url(im)}}
        question, judge = vg.SHAPES_QUESTION, vg.about_shapes
    else:
        image_part, question, judge = None, "Answer in one sentence: what is the text above about?", lambda r: bool((r or "").strip())
    max_tokens = 1024
    reserve = 4096 + max_tokens   # the image's tokens, the tool definition and the template
    n = a.tokens or context - reserve
    ids = P.ids(doc(32000))
    while len(ids) < n:
        ids = ids + ids
    filler = P.tok.decode(ids[:n])

    def ask(parts, label):
        t0 = time.time()
        body = {"model": P.model_id, "messages": [{"role": "user", "content": parts}], "max_tokens": max_tokens, "temperature": 0,
                "tools": [TOOL]}
        try:
            r = requests.post(a.url + "/v1/chat/completions", timeout=(30, a.wait + a.complete + 600), json=body)
            j = r.json()
        except Exception as e:
            return False, f"{label}: no answer ({str(e)[:200]})"
        if r.status_code != 200:
            return False, f"{label}: HTTP {r.status_code} {str(j)[:200]}"
        m = j["choices"][0]["message"]
        reply = (m.get("reasoning_content") or "") + "\n" + (m.get("content") or "")
        ok = judge(m.get("content") or "") or judge(reply)
        usage = j.get("usage") or {}
        return ok, (f"{label}: {'PASS' if ok else 'FAIL'} in {time.time() - t0:.0f}s, prompt {usage.get('prompt_tokens')} tokens, "
                    f"finish {j['choices'][0].get('finish_reason')}, answer {(m.get('content') or '').strip()[:160]!r}")

    text = filler + "\n\n" + question
    parts = [{"type": "text", "text": filler + "\n\n"}, image_part, {"type": "text", "text": question}] if image else text
    ok1, m1 = ask(parts, f"full context ({context}) with thinking, a tool definition{' and the image' if image else ''}")
    print(m1, flush=True)
    ok2, m2 = ask([image_part, {"type": "text", "text": question}] if image else question, "the question alone afterwards")
    print(m2, flush=True)
    ok = ok1 and ok2
    msg = f"FEATURES {'COMPLETED' if ok else 'FAILED'} ~{n} text tokens of a {context}-token context (image {'yes' if image else 'no'})"
    print(msg, flush=True)
    if a.out:
        json.dump({"completed": ok, "tokens": n, "context": context, "image": image, "detail": [m1, m2, msg]}, open(a.out, "w"), indent=1)
    return 0 if ok else 1


if __name__ == "__main__":
    main()
