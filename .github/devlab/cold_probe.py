"""Diagnostic probe (experiment only): repeat_penalty on a fresh server, first request (no prefix reuse) vs repeats.

usage: cold_probe.py SCRIPTS_DIR PKG LOOM_URL LLAMA_URL OUT_DIR   (run on a freshly started loom-serve)
For each word, the prompt "Write the word W twenty times, ..." at repeat_penalty 1.5: Loom's first request, the same
request again (prefix reuse), and llama.cpp's greedy completion with its pre-sampler top-20 log-probs.
"""
import json
import os
import sys

sys.path.insert(0, sys.argv[1])
import requests  # noqa: E402

from bench_common import Package, llama_greedy  # noqa: E402

pkg_dir, url, llama, out = sys.argv[2:6]
os.environ.setdefault("LLAMA_CACHE", os.path.join(out, "llama_cache"))
P = Package(pkg_dir)
thinking = False if P.chat.get("thinking") == "toggle" else None
extra = {"chat_template_kwargs": {"enable_thinking": False}} if thinking is False else {}
nm = lambda ids: [P.tok.id_to_token(t) for t in ids]


def loom(msgs, **kw):
    r = requests.post(url + "/v1/chat/completions", timeout=600,
                      json={"model": P.model_id, "messages": msgs, "max_tokens": 24, "temperature": 0, **extra, **kw}).json()
    ch = r["choices"][0]
    text = P.raw_from_chat(ch["message"], ch["finish_reason"] == "stop", thinking)
    return P.ids(text) if text else []


res = {}
for w in ("apple", "banana", "cherry", "lemon", "grape"):
    msgs = [{"role": "user", "content": f"Write the word {w} twenty times, separated by spaces, and nothing else."}]
    rids = P.ids(P.render_messages(msgs, None, thinking))
    e = {"rids": rids}
    e["loom_first"] = loom(msgs, repeat_penalty=1.5)
    e["loom_again"] = loom(msgs, repeat_penalty=1.5)
    e["loom_plain"] = loom(msgs)
    e["loom_third"] = loom(msgs, repeat_penalty=1.5)
    lr, gen, cp = llama_greedy(llama, rids, 24, P, n_probs=20, repeat_penalty=1.5)
    e["llama"] = gen
    e["llama_top"] = [[(t["id"], t["logprob"]) for t in x["top_logprobs"]] for x in cp]
    res[w] = e
    print(f"== {w}: prompt {len(rids)} tokens")
    for k in ("loom_first", "loom_again", "loom_third", "loom_plain", "llama"):
        print(f"  {k:10s} {nm(e[k][:8])}")
json.dump(res, open(os.path.join(out, "cold_probe.json"), "w"), indent=1)
