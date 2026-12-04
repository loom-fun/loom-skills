"""Diagnostic probe for sampling_check's repeat_penalty reference check (experiment only).

usage: repeat_probe.py SCRIPTS_DIR PKG LOOM_URL LLAMA_URL OUT_DIR
Writes OUT_DIR/repeat_probe.json: for the gate's REPEAT_PROMPT,
  - Loom's greedy completion (token ids) at repeat_penalty in a scan of values (and unpenalized), 3x at 1.5;
  - llama.cpp's greedy completion at the same values with its top-20 (pre-sampler) log-probs per position;
  - llama.cpp's post-sampler probabilities (samplers penalties + temperature 1) at each prefix of its 1.5 completion,
    in one batch and through micro-batches of 8.
"""
import json
import os
import sys
import time

sys.path.insert(0, sys.argv[1])
import requests  # noqa: E402

from bench_common import Package, llama_completion, llama_greedy  # noqa: E402

pkg_dir, url, llama, out = sys.argv[2:6]
os.makedirs(out, exist_ok=True)
os.environ.setdefault("LLAMA_CACHE", os.path.join(out, "llama_cache"))
P = Package(pkg_dir)
thinking = False if P.chat.get("thinking") == "toggle" else None
extra = {"chat_template_kwargs": {"enable_thinking": False}} if thinking is False else {}
REPEAT_PROMPT = "Write the word apple twenty times, separated by spaces, and nothing else."
rmsgs = [{"role": "user", "content": REPEAT_PROMPT}]
rids = P.ids(P.render_messages(rmsgs, None, thinking))
n = 64 - len(rids)
scan = [round(1.0 + 0.01 * k, 2) for k in range(30, 71)]   # 1.30 .. 1.70


def loom(**kw):
    r = requests.post(url + "/v1/chat/completions", timeout=600,
                      json={"model": P.model_id, "messages": rmsgs, "max_tokens": 48, "temperature": 0, **extra, **kw}).json()
    ch = r["choices"][0]
    text = P.raw_from_chat(ch["message"], ch["finish_reason"] == "stop", thinking)
    return {"text": text, "ids": P.ids(text) if text else []}


res = {"rids": rids, "n": n, "scan": scan, "loom": {}, "llama": {}, "post": {}}
t0 = time.time()
res["loom"]["plain"] = loom()
for r in scan:
    res["loom"][str(r)] = loom(repeat_penalty=r)
res["loom"]["1.5_repeats"] = [loom(repeat_penalty=1.5)["ids"] for _ in range(3)]
print(f"loom done {time.time() - t0:.0f}s", flush=True)

pr, pgen, pcp = llama_greedy(llama, rids, n, P, n_probs=20)
res["llama"]["plain"] = {"ids": pgen, "top": [[(t["id"], t["logprob"]) for t in x["top_logprobs"]] for x in pcp]}
for r in scan:
    lr, gen, cp = llama_greedy(llama, rids, n, P, n_probs=20, repeat_penalty=r)
    res["llama"][str(r)] = {"ids": gen, "top": [[(t["id"], t["logprob"]) for t in x["top_logprobs"]] for x in cp],
                            "error": lr.get("error")}
print(f"llama scan done {time.time() - t0:.0f}s", flush=True)

ref = res["llama"]["1.5"]["ids"]
for i in range(min(len(ref), 8)):
    views = {}
    for name, xb in (("batch", {}), ("micro8", {"_micro_batch": 8, "id_slot": 0})):
        body = dict(temperature=1.0, cache_prompt=False, prompt=list(rids) + list(ref[:i]), n_predict=1, n_probs=20,
                    return_tokens=True, post_sampling_probs=True, samplers=["penalties", "temperature"], top_k=0, top_p=1.0,
                    min_p=0.0, repeat_penalty=1.5, presence_penalty=0.0, frequency_penalty=0.0, seed=1, **xb)
        try:
            rr = llama_completion(llama, body, P)
            cp = rr.get("completion_probabilities") or []
            views[name] = [(t["id"], t["prob"]) for t in cp[0]["top_probs"]] if cp else rr
        except Exception as e:   # noqa: BLE001
            views[name] = {"exception": repr(e)}
        # the same prefix, no penalties: pre-sampler log-probs in this view
        body2 = dict(temperature=0, cache_prompt=False, prompt=list(rids) + list(ref[:i]), n_predict=1, n_probs=20,
                     return_tokens=True, repeat_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0, **xb)
        try:
            rr = llama_completion(llama, body2, P)
            cp = rr.get("completion_probabilities") or []
            views[name + "_raw"] = [(t["id"], t["logprob"]) for t in cp[0]["top_logprobs"]] if cp else rr
        except Exception as e:   # noqa: BLE001
            views[name + "_raw"] = {"exception": repr(e)}
    res["post"][str(i)] = views
print(f"post done {time.time() - t0:.0f}s", flush=True)
json.dump(res, open(os.path.join(out, "repeat_probe.json"), "w"), indent=1)

# summary
names = lambda ids: [P.tok.id_to_token(t) for t in ids]
print("rids", len(rids), "n", n)
print("llama 1.5:", names(ref[:8]))
print("loom  1.5:", names(res["loom"]["1.5"]["ids"][:8]))
for r in scan:
    lg, lm = res["llama"][str(r)]["ids"], res["loom"][str(r)]["ids"]
    at = next((i for i in range(min(len(lg), len(lm))) if lg[i] != lm[i]), min(len(lg), len(lm)))
    print(f"r={r}: llama {names(lg[:6])} loom {names(lm[:6])} first diff {at}")
for i, v in res["post"].items():
    print("post", i, {k: (names([t for t, _ in x[:4]]), [round(p, 4) for _, p in x[:4]]) if isinstance(x, list) else x
                      for k, x in v.items()})
