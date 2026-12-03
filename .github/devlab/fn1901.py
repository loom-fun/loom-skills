#!/usr/bin/env python3
"""Issue #1901 probe: Flash-Next agent-gate task 2 step 0 (577 prompt tokens), generated token 14 (' them' vs ' both').

usage: fn1901.py check PKG                      rendered ids == the recorded llama.cpp prompt (577) and its first 14 tokens
       fn1901.py loom PKG URL OUT.json          Loom greedy replies: cold, repeated (full reuse), after the task-1 history (partial reuse)
       fn1901.py llama PKG URL OUT.json LABEL   llama.cpp top-10 after prompt+14 (one batch), its greedy decode path, and token-by-token
"""
import json, os, sys, time, urllib.request
sys.path.insert(0, os.environ.get("BENCH", os.path.join(os.path.dirname(__file__), "../../skills/loom-benchmark/scripts")))
from bench_common import Package, llama_greedy, top_logprobs  # noqa: E402

TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city (e.g. Zürich, 東京) — in °C.",
     "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "calculator", "description": "Evaluate an arithmetic expression, e.g. (24 - 12) × 3.5 — use * for ×.",
     "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}},
]
SYS = {"role": "system", "content": "You are a helpful assistant. Use the tools when they help."}
U1 = {"role": "user", "content": "What's the weather in Paris right now? Use the tool."}
A1 = {"role": "assistant", "content": "", "reasoning_content": "The user wants the current weather in Paris. I have a get_weather tool. I'll call it with city \"Paris\".",
      "tool_calls": [{"id": "call_0_0", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]}
T1 = {"role": "tool", "tool_call_id": "call_0_0", "content": "{\"temp_c\": 18, \"sky\": \"sunny\"}"}
A2 = {"role": "assistant", "content": "It's currently **18°C and sunny** in Paris. \U0001f324️", "reasoning_content": "The tool returned 18°C, sunny. Just report it."}
U2 = {"role": "user", "content": "Now check Tokyo and London too, then tell me which of the three cities is warmest."}
TASK2 = [SYS, U1, A1, T1, A2, U2]
ON = {"chat_template_kwargs": {"enable_thinking": True}}   # the agent gate runs --thinking on
STEP1 = [SYS, U1, A1, T1]          # task 1 step 1 (the 512-token prompt): a partial-reuse history like the gate's
GEN14 = [40, 1144, 25358, 321, 6924, 8831, 13, 4081, 513, 9209, 6526, 11, 748, 1236]   # llama.cpp's greedy ids before the divergence
BOTH, THEM = " both", " them"


def post(url, body, path="/v1/chat/completions"):
    req = urllib.request.Request(url + path, json.dumps(body).encode(), {"content-type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=1800).read())


def ids_of(P):
    ids = P.ids(P.render_messages(TASK2, TOOLS, None))
    return ids


def check(P):
    ids = ids_of(P)
    print("prompt tokens", len(ids), "| gen14", repr(P.tok.decode(GEN14)))
    print("both/them ids", P.ids(BOTH), P.ids(THEM))
    return ids


def loom(P, url, out):
    model = json.loads(urllib.request.urlopen(url + "/v1/models").read())["data"][0]["id"]
    res = {"model": model, "input_tokens": post(url, dict(model=model, messages=TASK2, tools=TOOLS, **ON), "/v1/chat/completions/input_tokens"), "runs": []}
    def ask(label, msgs, n=1024):
        t = time.time(); r = post(url, dict(model=model, messages=msgs, tools=TOOLS, max_tokens=n, temperature=0, **ON))
        m = r["choices"][0]["message"]; txt = (m.get("reasoning_content") or "") + "|" + (m.get("content") or "")
        row = {"label": label, "text": txt, "usage": r["usage"], "s": round(time.time() - t, 2), "calls": m.get("tool_calls"),
               "pick": "both" if "make both" in txt else "them" if "make them" in txt else "other"}
        print(json.dumps(row), flush=True); res["runs"].append(row)
    ask("cold", TASK2)              # a fresh server: the whole prompt prefilled (or as the server's caches allow)
    ask("repeat", TASK2)            # the same prompt again: retained-row reuse
    ask("step1-history", STEP1, 64)  # the gate's previous turn ...
    ask("after-step1", TASK2)       # ... then task 2 extending it (partial reuse)
    json.dump(res, open(out, "w"), indent=1)


def sample(P, url, out, temperature=0.5, n=96):
    """Loom's own preference at token 14 without logprobs: seeded samples at temperature T with top_k 2; among the replies
    whose first 14 tokens are llama.cpp's, P(both) = 1 / (1 + exp((l_them - l_both) / T))."""
    from concurrent.futures import ThreadPoolExecutor
    import math
    model = json.loads(urllib.request.urlopen(url + "/v1/models").read())["data"][0]["id"]
    prefix = P.tok.decode(GEN14)
    def one(seed):
        r = post(url, dict(model=model, messages=TASK2, tools=TOOLS, max_tokens=20, temperature=temperature, top_k=2, top_p=1.0, seed=seed, **ON))
        m = r["choices"][0]["message"]
        return (m.get("reasoning_content") or "") + (m.get("content") or "")
    with ThreadPoolExecutor(4) as ex:
        texts = list(ex.map(one, range(1, n + 1)))
    cnt = {"both": 0, "them": 0, "other": 0, "prefix_miss": 0}
    for t in texts:
        if not t.startswith(prefix):
            cnt["prefix_miss"] += 1
        elif t[len(prefix):].startswith(BOTH):
            cnt["both"] += 1
        elif t[len(prefix):].startswith(THEM):
            cnt["them"] += 1
        else:
            cnt["other"] += 1
    b, th = cnt["both"], cnt["them"]
    est = temperature * math.log((b + 0.5) / (th + 0.5))   # l_both - l_them, add-half smoothing
    res = {"temperature": temperature, "n": n, "counts": cnt, "gap_both_minus_them": round(est, 3), "texts": texts[:12]}
    print(json.dumps({k: v for k, v in res.items() if k != "texts"}), flush=True)
    json.dump(res, open(out, "w"), indent=1)


def llama(P, url, out, label):
    ids = ids_of(P); both, them = P.ids(BOTH)[0], P.ids(THEM)[0]
    res = {"label": label, "prompt_tokens": len(ids)}
    def gap(top):
        return {"both": top.get(both), "them": top.get(them), "gap": (top[both] - top[them]) if both in top and them in top else None,
                "top": [[P.tok.id_to_token(k), round(v, 3)] for k, v in sorted(top.items(), key=lambda x: -x[1])[:6]]}
    # (a) one batch: prompt + the 14 tokens prefilled together, next-token top-10
    _, _, cp = llama_greedy(url, ids + GEN14, 1, P, salt=label + "a", n_probs=10)
    res["one_batch"] = gap(top_logprobs(cp, 0)) if cp else None
    # (b) decode path: greedy from the prompt, top-10 at generated token 14
    _, gen, cp = llama_greedy(url, ids, 20, P, salt=label + "b", n_probs=10)
    res["decode_gen"] = P.tok.decode(gen[:20]); res["decode_same14"] = gen[:14] == GEN14
    res["decode"] = gap(top_logprobs(cp, 14)) if len(cp) > 14 else None
    print(json.dumps(res), flush=True)
    json.dump(res, open(out, "w"), indent=1)




def gufo(P, url, out):
    """Gufo serving its own copy of the GGUF: the same messages, greedy, with top-10 log-probs where it gives them."""
    model = json.loads(urllib.request.urlopen(url + "/v1/models").read())["data"][0]["id"]
    res = {"model": model, "runs": []}
    for label, extra in (("plain", {}), ("logprobs", {"logprobs": True, "top_logprobs": 10})):
        try:
            r = post(url, dict(model=model, messages=TASK2, tools=TOOLS, max_tokens=40, temperature=0, **ON, **extra))
        except Exception as e:   # noqa: BLE001
            res["runs"].append({"label": label, "error": str(e)[:300]}); continue
        m = r["choices"][0]["message"]; txt = (m.get("reasoning_content") or "") + "|" + (m.get("content") or "")
        row = {"label": label, "text": txt, "usage": r.get("usage"), "pick": "both" if "make both" in txt else "them" if "make them" in txt else "other"}
        lp = ((r["choices"][0].get("logprobs") or {}).get("content") or [])
        for i, c in enumerate(lp):
            if c.get("token") in (BOTH, THEM) or any(t.get("token") in (BOTH, THEM) for t in c.get("top_logprobs", [])):
                row["at"] = {"i": i, "token": c.get("token"), "top": [[t.get("token"), t.get("logprob")] for t in c.get("top_logprobs", [])]}
                break
        print(json.dumps(row), flush=True); res["runs"].append(row)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    cmd, pkg = sys.argv[1], sys.argv[2]
    P = Package(pkg)
    if cmd == "check":
        check(P)
    elif cmd == "loom":
        loom(P, sys.argv[3], sys.argv[4])
    elif cmd == "llama":
        llama(P, sys.argv[3], sys.argv[4], sys.argv[5])
    elif cmd == "sample":
        sample(P, sys.argv[3], sys.argv[4], float(sys.argv[5]) if len(sys.argv) > 5 else 0.5)
    elif cmd == "gufo":
        gufo(P, sys.argv[3], sys.argv[4])
