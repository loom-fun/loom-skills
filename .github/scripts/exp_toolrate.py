#!/usr/bin/env python3
"""Experiment: the functional check's tool request (r9700_func.py c_tools) N times against one server.

usage: exp_toolrate.py URL MODEL OUT.json [--n N] [--sampling t1_p0.95_k20] [--logprobs]
Greedy (default) or seeded sampled; records each reply's raw content/tool_calls or the server's error, and the
pass count (a get_weather call with a city argument). --logprobs asks for top-5 logprobs (llama.cpp) on the greedy request.
"""
import argparse
import json
import urllib.error
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("url")
ap.add_argument("model")
ap.add_argument("out")
ap.add_argument("--n", type=int, default=1)
ap.add_argument("--sampling", default="")
ap.add_argument("--logprobs", action="store_true")
ap.add_argument("--pads", type=int, default=0, help="greedy sweep: pad the user turn with 0..PADS-1 extra words (one request each)")
a = ap.parse_args()

TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                                          "required": ["city"]}}}]


def samp(name):
    out = {}
    for part in name.split("_"):
        k, v = part[0], part[1:]
        out[{"t": "temperature", "p": "top_p", "k": "top_k", "m": "min_p"}[k]] = int(v) if k == "k" else float(v)
    return out


res = []
for i in range(a.pads or a.n):
    body = {"model": a.model, "max_tokens": 1024, "tools": TOOLS, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": "What is the weather in Paris right now? Use the tool." + " please" * (i if a.pads else 0)}]}
    if a.sampling and not a.pads:
        body.update(samp(a.sampling), seed=1000 + i)
    else:
        body["temperature"] = 0
    if a.logprobs:
        body.update(logprobs=True, top_logprobs=5)
    req = urllib.request.Request(a.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            j = json.loads(r.read())
        ch = j["choices"][0]
        m = ch["message"]
        tc = m.get("tool_calls") or []
        ok = any(c["function"]["name"] == "get_weather" and "city" in json.loads(c["function"]["arguments"] or "{}") for c in tc)
        rec = {"i": i, "ok": ok, "content": m.get("content"), "tool_calls": tc, "finish": ch.get("finish_reason"), "prompt_tokens": (j.get("usage") or {}).get("prompt_tokens")}
        if a.logprobs:
            rec["logprobs"] = (ch.get("logprobs") or {}).get("content", [])[:12]
    except urllib.error.HTTPError as e:
        rec = {"i": i, "ok": False, "error": f"HTTP {e.code}: {e.read().decode(errors='replace')[:400]}"}
    except Exception as e:  # noqa: BLE001
        rec = {"i": i, "ok": False, "error": f"{type(e).__name__}: {e}"}
    res.append(rec)
npass = sum(r["ok"] for r in res)
json.dump({"sampling": a.sampling or "greedy", "pads": a.pads, "pass": npass, "n": a.pads or a.n, "results": res}, open(a.out, "w"), indent=1)
n = a.pads or a.n
print(f"TOOLRATE {'pads' if a.pads else a.sampling or 'greedy'} {npass}/{n}" + (" fail at pads " + str([r["i"] for r in res if not r["ok"]]) if a.pads else ""))
