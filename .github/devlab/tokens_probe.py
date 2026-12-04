"""Diagnostic probe (experiment only): Loom's exact greedy tokens (one text increment per max_tokens step) around the
repeat_penalty divergence, and llama.cpp's penalized post-sampler probabilities at that position on GPU (one batch,
micro-batches of 8) and CPU.

usage: tokens_probe.py SCRIPTS_DIR PKG LOOM_URL LLAMA_URL OUT_DIR
"""
import json
import os
import subprocess
import sys

sys.path.insert(0, sys.argv[1])
import requests  # noqa: E402

from bench_common import Package, llama_completion, llama_greedy  # noqa: E402

S, pkg_dir, url, llama, out = sys.argv[1:6]
os.environ.setdefault("LLAMA_CACHE", os.path.join(out, "llama_cache"))
P = Package(pkg_dir)
thinking = False if P.chat.get("thinking") == "toggle" else None
extra = {"chat_template_kwargs": {"enable_thinking": False}} if thinking is False else {}
nm = P.tok.id_to_token
REPEAT = [{"role": "user", "content": "Write the word apple twenty times, separated by spaces, and nothing else."}]
rids = P.ids(P.render_messages(REPEAT, None, thinking))


def loom_text(max_tokens, **kw):
    r = requests.post(url + "/v1/chat/completions", timeout=600,
                      json={"model": P.model_id, "messages": REPEAT, "max_tokens": max_tokens, "temperature": 0, **extra, **kw}).json()
    ch = r["choices"][0]
    return P.raw_from_chat(ch["message"], ch["finish_reason"] == "stop", thinking), r.get("usage", {})


res = {"loom": {}, "llama": {}, "views": {}}
for rp in (1.45, 1.46, 1.48, 1.49, 1.5, 1.51, 1.52):
    pieces, prev = [], ""
    for k in range(1, 9):
        text, usage = loom_text(k, repeat_penalty=rp)
        pieces.append(text[len(prev):] if text.startswith(prev) else f"<{text!r}>")
        prev = text
    _, gen, _ = llama_greedy(llama, rids, 8, P, n_probs=0, repeat_penalty=rp)
    lp = [P.tok.decode([t], skip_special_tokens=False) for t in gen]
    res["loom"][str(rp)], res["llama"][str(rp)] = pieces, lp
    print(f"r={rp}: loom  {pieces}\n        llama {lp}", flush=True)


def post(lurl, prompt, salt, mb=None):
    body = dict(temperature=1.0, cache_prompt=False, prompt=prompt, n_predict=1, n_probs=20, return_tokens=True,
                post_sampling_probs=True, samplers=["penalties", "temperature"], top_k=0, top_p=1.0, min_p=0.0,
                repeat_penalty=1.5, presence_penalty=0.0, frequency_penalty=0.0, seed=1)
    if mb:
        body.update(_micro_batch=mb, id_slot=0)
    rr = llama_completion(lurl, body, P, salt)
    cp = rr.get("completion_probabilities") or []
    return [(t["id"], t["prob"]) for t in cp[0]["top_probs"]] if cp else {"error": str(rr)[:300]}


_, ref, _ = llama_greedy(llama, rids, 8, P, n_probs=0, repeat_penalty=1.5)
prefix = rids + ref[:3]
print("prefix tail", [nm(t) for t in ref[:3]])
res["views"]["gpu_batch"] = post(llama, prefix, "")
res["views"]["gpu_micro8"] = post(llama, prefix, "", 8)
res["views"]["gpu_micro4"] = post(llama, prefix, "", 4)
gguf = json.load(open(os.path.join(pkg_dir, "llm_config.json")))["gguf"]
env = dict(os.environ, LLAMACPP_EXTRA_ARGS="--device none -ngl 0 --no-op-offload", LLAMACPP_STATE=out)
sh = os.path.join(S, "llamacpp_server.sh")
print(subprocess.run(["bash", sh, gguf, "8133", "1", "4096"], env=env, capture_output=True, text=True).stdout[-300:], flush=True)
try:
    res["views"]["cpu_batch"] = post("http://127.0.0.1:8133", prefix, "cpu")
    res["views"]["cpu_micro8"] = post("http://127.0.0.1:8133", prefix, "cpu", 8)
finally:
    subprocess.run(["bash", sh, "--stop", "8133"], env=env)
for k, v in res["views"].items():
    print(k, [(nm(t), round(p, 5)) for t, p in sorted(v, key=lambda y: -y[1])[:5]] if isinstance(v, list) else v, flush=True)
json.dump(res, open(os.path.join(out, "tokens_probe.json"), "w"), indent=1)
