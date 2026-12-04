"""Diagnostic probe (experiment only): Loom's sampled distributions vs llama.cpp's probabilities, and a CPU llama.cpp view.

usage: dist_probe.py SCRIPTS_DIR PKG LOOM_URL LLAMA_URL OUT_DIR
  A. Loom greedy at repeat_penalty 1.7 .. 10 on REPEAT_PROMPT (the second token);
  B. Loom draws (max_tokens 2, distinct seeds): the second token given the first 'apple' at temperature 1 with
     repeat_penalty 1.5, and at temperature 2.5 without; the fruit prompt's first token at temperature 1 (600 draws);
  C. llama.cpp (GPU server at LLAMA_URL): post-sampler probabilities of the same (penalties+temperature chains);
  D. the same from a CPU llama-server (--device none) started here on port 8133.
"""
import collections
import json
import os
import subprocess
import sys

sys.path.insert(0, sys.argv[1])
import requests  # noqa: E402

from bench_common import Package, llama_completion  # noqa: E402

S, pkg_dir, url, llama, out = sys.argv[1:6]
os.environ.setdefault("LLAMA_CACHE", os.path.join(out, "llama_cache"))
P = Package(pkg_dir)
thinking = False if P.chat.get("thinking") == "toggle" else None
extra = {"chat_template_kwargs": {"enable_thinking": False}} if thinking is False else {}
nm = P.tok.id_to_token
REPEAT = [{"role": "user", "content": "Write the word apple twenty times, separated by spaces, and nothing else."}]
FRUIT = [{"role": "user", "content": "Pick a random fruit: apple, banana, cherry or grape. Answer with just the fruit name in lowercase."}]
rids = P.ids(P.render_messages(REPEAT, None, thinking))
fids = P.ids(P.render_messages(FRUIT, None, thinking))
APPLE = 21680


def loom(msgs, max_tokens, **kw):
    r = requests.post(url + "/v1/chat/completions", timeout=600,
                      json={"model": P.model_id, "messages": msgs, "max_tokens": max_tokens, **extra, **kw}).json()
    ch = r["choices"][0]
    text = P.raw_from_chat(ch["message"], ch["finish_reason"] == "stop", thinking)
    return P.ids(text) if text else []


res = {"A": {}, "B": {}, "C": {}, "D": {}}
for r in (1.7, 1.8, 1.9, 2.0, 2.2, 2.5, 3.0, 4.0, 6.0, 10.0):
    res["A"][str(r)] = loom(REPEAT, 4, temperature=0, repeat_penalty=r)
    print("A", r, [nm(t) for t in res["A"][str(r)]], flush=True)


def draws(msgs, n, pos, cond, **kw):
    c = collections.Counter()
    for s in range(n):
        ids = loom(msgs, pos + 1, top_k=0, top_p=1.0, min_p=0.0, seed=5000 + s, **kw)
        if len(ids) > pos and (cond is None or ids[:pos] == cond):
            c[ids[pos]] += 1
    return c


for name, msgs, n, pos, cond, kw in (
        ("pos1_rp1.5_t1", REPEAT, 400, 1, [APPLE], dict(temperature=1.0, repeat_penalty=1.5)),
        ("pos1_t2.5", REPEAT, 400, 1, [APPLE], dict(temperature=2.5)),
        ("fruit_t1", FRUIT, 600, 0, None, dict(temperature=1.0)),
        ("fruit_t2", FRUIT, 400, 0, None, dict(temperature=2.0))):
    c = draws(msgs, n, pos, cond, **kw)
    tot = sum(c.values())
    res["B"][name] = {"n": tot, "counts": {str(k): v for k, v in c.items()}}
    print("B", name, tot, [(nm(t), round(v / tot, 4)) for t, v in c.most_common(6)], flush=True)


def post(lurl, prompt, salt, samplers, temp, rp):
    body = dict(temperature=temp, cache_prompt=False, prompt=prompt, n_predict=1, n_probs=20, return_tokens=True,
                post_sampling_probs=True, samplers=samplers, top_k=0, top_p=1.0, min_p=0.0, repeat_penalty=rp,
                presence_penalty=0.0, frequency_penalty=0.0, seed=1)
    rr = llama_completion(lurl, body, P, salt)
    cp = rr.get("completion_probabilities") or []
    return [(t["id"], t["prob"]) for t in cp[0]["top_probs"]] if cp else {"error": str(rr)[:300]}


def pre(lurl, prompt, salt):
    body = dict(temperature=0, cache_prompt=False, prompt=prompt, n_predict=1, n_probs=20, return_tokens=True,
                repeat_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0)
    rr = llama_completion(lurl, body, P, salt)
    cp = rr.get("completion_probabilities") or []
    return [(t["id"], t["logprob"]) for t in cp[0]["top_logprobs"]] if cp else {"error": str(rr)[:300]}


def views(lurl, salt):
    v = {}
    v["pos1_pre"] = pre(lurl, rids + [APPLE], salt)
    v["pos1_rp1.5_t1"] = post(lurl, rids + [APPLE], salt, ["penalties", "temperature"], 1.0, 1.5)
    v["pos1_t2.5"] = post(lurl, rids + [APPLE], salt, ["temperature"], 2.5, 1.0)
    v["fruit_pre"] = pre(lurl, fids, salt)
    v["fruit_t2"] = post(lurl, fids, salt, ["temperature"], 2.0, 1.0)
    for k, x in v.items():
        print(salt or "gpu", k, [(nm(t), round(p, 4)) for t, p in sorted(x, key=lambda y: -y[1])[:6]] if isinstance(x, list) else x,
              flush=True)
    return v


res["C"] = views(llama, "")
# D: CPU llama-server (no GPU device), same build
gguf = json.load(open(os.path.join(pkg_dir, "llm_config.json")))["gguf"]
env = dict(os.environ, LLAMACPP_EXTRA_ARGS="--device none -ngl 0 --no-op-offload", LLAMACPP_STATE=out)
sh = os.path.join(S, "llamacpp_server.sh")
print(subprocess.run(["bash", sh, gguf, "8133", "1", "4096"], env=env, capture_output=True, text=True).stdout[-400:], flush=True)
try:
    res["D"] = views("http://127.0.0.1:8133", "cpu")
finally:
    subprocess.run(["bash", sh, "--stop", "8133"], env=env)
json.dump(res, open(os.path.join(out, "dist_probe.json"), "w"), indent=1)
