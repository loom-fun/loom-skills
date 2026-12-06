"""Replay of a user's three-turn chat (discussion 9: "Hey", "make an svg of a cat", "yes do all that"): raw turns as JSON lines.

usage: cat.py URL MODEL OUT   (devlab_experiment.sh step script:.github/devlab/hf9/cat.py; devlab_gufo_spec.sh with MODEL auto)
No system prompt. Each later turn carries the earlier replies' content (as a chat client resends them).
  defaults: no sampling fields, no max_tokens (what Lemonade sends), CAT_DEFAULTS times (greedy on Loom: 2, a determinism check)
  sampled:  the model authors' thinking settings (temperature 1.0, top_p 0.95, top_k 20), seeds 1..CAT_SAMPLED
  greedy:   temperature 0, CAT_GREEDY times (Gufo: its defaults are sampled)
Defaults / greedy run one at a time first (one user's stream), then the sampled ones CAT_CONC in flight (default 4).
"""
import concurrent.futures as cf
import json
import os
import sys
import time
import urllib.request

url, model, out = sys.argv[1:4]
TURNS = ["Hey", "make an svg of a cat", "yes do all that"]
THINK = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
if model == "auto":
    model = json.load(urllib.request.urlopen(url + "/v1/models", timeout=60))["data"][0]["id"]


def post(body):
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    try:
        r = json.load(urllib.request.urlopen(req, timeout=7200))
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)[:300], "secs": round(time.time() - t, 1)}
    c = r["choices"][0]
    return {"content": c["message"].get("content") or "", "reasoning": c["message"].get("reasoning_content"),
            "finish": c.get("finish_reason"), "usage": r.get("usage"), "secs": round(time.time() - t, 1)}


def conversation(kind, i, samp):
    msgs, turns = [], []
    for u in TURNS:
        msgs.append({"role": "user", "content": u})
        r = post({"model": model, "messages": msgs, **samp})
        turns.append({"user": u, **r})
        if "error" in r:
            break
        msgs.append({"role": "assistant", "content": r["content"]})
    return {"kind": kind, "i": i, "sampling": samp, "model": model, "turns": turns}


first = [("defaults", i, {}) for i in range(int(os.environ.get("CAT_DEFAULTS", "2")))]
first += [("greedy", i, {"temperature": 0}) for i in range(int(os.environ.get("CAT_GREEDY", "0")))]
rest = [("sampled", i, {**THINK, "seed": i + 1}) for i in range(int(os.environ.get("CAT_SAMPLED", "16")))]
with open(os.path.join(out, "cat.jsonl"), "w") as f:
    # defaults / greedy one at a time (a single user's stream: no batching), then the sampled ones CAT_CONC in flight
    for jobs, conc in ((first, 1), (rest, int(os.environ.get("CAT_CONC", "4")))):
        with cf.ThreadPoolExecutor(conc) as ex:
            for fu in cf.as_completed([ex.submit(conversation, *j) for j in jobs]):
                r = fu.result()
                f.write(json.dumps(r) + "\n"); f.flush()
                print(r["kind"], r["i"], [(t.get("finish"), len(t.get("content") or ""), t.get("secs")) for t in r["turns"]], flush=True)
print("done", len(first) + len(rest), flush=True)
