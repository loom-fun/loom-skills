"""Quality probe for a user report (sampled vs greedy, drafting on vs off): raw completions as JSON lines.

usage: probe.py URL MODEL OUT   (HF9_MODE = quality | spec; devlab_experiment.sh step script:.github/devlab/hf9/probe.py)
quality: greedy at server defaults (what a client that sends no sampling fields gets) over 24 prompt variants, then the
         model authors' thinking-mode sampling (temperature 1.0, top_p 0.95, top_k 20) x 30 seeds on two prompts; 4 in flight.
spec:    short seeded requests (with and without penalties / min_p) one at a time: compared across draft depths offline.
"""
import concurrent.futures as cf
import json
import os
import sys
import time
import urllib.request

url, model, out = sys.argv[1:4]
mode = os.environ.get("HF9_MODE", "quality")
SUBJ = ["cat", "dog", "horse", "owl", "fox", "rabbit", "bicycle", "house with a garden", "sailboat", "robot", "tree", "car"]
TRIPLES = [("Foundation", "Train to Busan", "The 100"), ("The Expanse", "Dark", "Alien"), ("Breaking Bad", "Narcos", "Ozark"),
           ("Inception", "Interstellar", "The Prestige"), ("Stranger Things", "Super 8", "The Goonies"), ("Chernobyl", "Band of Brothers", "The Pacific"),
           ("Arrival", "Contact", "Annihilation"), ("Severance", "Black Mirror", "Westworld"), ("Parasite", "Oldboy", "Memories of Murder"),
           ("The Wire", "True Detective", "Mindhunter"), ("Battlestar Galactica", "Firefly", "Babylon 5"), ("The Witcher", "Game of Thrones", "The Last Kingdom")]
SVG = "Create an SVG image of a {}. Reply with the SVG code."
REC = "Recommend movies and series similar to {}, {} and {}."
REC_SAMP = THINK = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}


def post(body):
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    try:
        r = json.load(urllib.request.urlopen(req, timeout=3600))
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)[:300], "secs": time.time() - t}
    c = r["choices"][0]
    return {"content": c["message"].get("content"), "reasoning": c["message"].get("reasoning_content"),
            "finish": c.get("finish_reason"), "usage": r.get("usage"), "secs": round(time.time() - t, 1)}


def run(jobs, name, conc):
    with open(os.path.join(out, name), "w") as f, cf.ThreadPoolExecutor(conc) as ex:
        futs = {ex.submit(post, {"model": model, "messages": [{"role": "user", "content": p}], **s}): (k, p, s) for k, p, s in jobs}
        for fu in cf.as_completed(futs):
            k, p, s = futs[fu]
            f.write(json.dumps({"kind": k, "prompt": p, "sampling": s, **fu.result()}) + "\n"); f.flush()
    print(name, len(jobs), "done", flush=True)


if mode == "quality":
    cap = {"max_tokens": 8192}
    g = [("svg", SVG.format(x), dict(cap)) for x in SUBJ] + [("rec", REC.format(*t), dict(cap)) for t in TRIPLES]
    run(g, "greedy.jsonl", 4)
    s = [(k, p, {**THINK, "seed": 100 + i, **cap}) for i in range(30) for k, p in (("svg", SVG.format("cat")), ("rec", REC.format(*TRIPLES[0])))]
    run(s, "sampled.jsonl", 4)
elif mode == "defaults":   # no sampling fields, no seed: the package's own defaults, 30 times
    run([("svg", SVG.format("cat"), {"max_tokens": 8192}) for _ in range(30)], "defaults.jsonl", 4)
else:
    ps = ["Write a short poem about the sea.", SVG.format("cat"), REC.format(*TRIPLES[0]), "Explain how a hash map works."]
    cfgs = [{"temperature": 0}, THINK, {**THINK, "presence_penalty": 1.5}, {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "repeat_penalty": 1.1, "min_p": 0.05}]
    jobs = [("spec", p, {**c, **({"seed": 7 + i} if c.get("temperature") else {}), "max_tokens": 160, "chat_template_kwargs": {"enable_thinking": False}})
            for p in ps for c in cfgs for i in range(3 if c.get("temperature") else 1)]
    run(jobs, "spec.jsonl", 1)
