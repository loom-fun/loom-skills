"""deep_copy.py URL OUT PASS: prompts that drive adaptive drafting deep (DFlash 15 drafts, 16-token spans): documents of about 0.6K to 16K tokens the model
copies, the adaptive-depth lane's two copied documents and its code edit; 400-token greedy replies, one stream. OUT.jsonl: spec_check.py's record format
(first pass only); OUT.PASS.tps.jsonl: per prompt the decode speed of a streamed repeat, whether its text is the same, and the first reply's span lengths."""
import json, os, subprocess, sys, time, urllib.request as u
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../skills/loom-benchmark/scripts"))
from bench_common import doc
from prompt_set import decode_2k_prompt
from spec_check import invalid_text, post
URL, OUT, PASS = sys.argv[1:4]
while not (d := json.load(u.urlopen(URL + "/v1/models"))["data"]): time.sleep(1)
mid = d[0]["id"]
EDIT = "Repeat this function with the variable n renamed to count, nothing else changed:\n\ndef primes(n):\n    sieve = [True] * (n + 1)\n    sieve[0:2] = [False, False]\n    for i in range(2, int(n ** 0.5) + 1):\n        if sieve[i]:\n            for j in range(i * i, n + 1, i):\n                sieve[j] = False\n    return [i for i, p in enumerate(sieve) if p]\n"
def text(k, z):   # k 0: the start of the documentation; 1: another part of it, from a top-level heading on
    t = doc(32000); n = int(len(doc(8000)) * z / 8000)
    s = 0 if k == 0 else t.index("\n# Functions and structured control flow\n") + 1
    return t[s:s + n]
P = [("copy1", decode_2k_prompt(2, "seed p4", doc)), ("copy2", decode_2k_prompt(3, "seed p4", doc)), ("edit", EDIT)]
P += [(f"rep{k}_{z}", f"[seed p4 rep{k}] Repeat this documentation word for word from its first line, nothing changed and nothing added:\n\n" + text(k, z)) for z in (600, 1000, 4000, 8000, 16000) for k in (0, 1)]
def body(p): return {"model": mid, "messages": [{"role": "user", "content": p}], "max_tokens": 400, "temperature": 0}
def words(m): return (m.get("reasoning_content") or "") + "|||" + (m.get("content") or "")
def spans(path):   # tokens each verification step committed, of the last request in the log
    s = {}
    for l in open(path, errors="replace"):
        if '"event":"span"' not in l: continue
        try: r = json.loads(l[6:])
        except ValueError: continue
        if r["kind"] != "prefill" and r["verification_epochs"] == 1: s.setdefault(r["request"], {})[r["sequence"]] = r["output_tokens"]
    return list(s[max(s)].values()) if s else []
def stream(p):
    b = dict(body(p), stream=True, stream_options={"include_usage": True}); m = {"reasoning_content": "", "content": ""}; t0 = t1 = None; n = 0
    for l in u.urlopen(u.Request(URL + "/v1/chat/completions", json.dumps(b).encode(), {"content-type": "application/json"}), timeout=600):
        if not l.startswith(b"data: {"): continue
        e = json.loads(l[6:]); n = (e.get("usage") or {}).get("completion_tokens", n)
        for c in e.get("choices", []):
            for k in m:
                if c["delta"].get(k): m[k] += c["delta"][k]; t1 = time.time(); t0 = t0 or t1
    return m, (n - 1) / (t1 - t0) if t1 and t1 > t0 else 0
if __name__ == "__main__":
    post(URL, dict(body("Say hi."), max_tokens=8)); R = []
    with open(f"{OUT}.{PASS}.tps.jsonl", "w") as tf:
        for i, (n, p) in enumerate(P):
            log = f"{OUT}.{PASS}.{n}.logz"; f = open(log, "w"); c = subprocess.Popen(["curl", "-sN", "-H", "X-Loom-Model: " + mid, URL + "/logz/stream"], stdout=f); time.sleep(.5)
            r = post(URL, body(p)); time.sleep(.7); c.kill(); m = r["choices"][0]["message"]
            o = {"i": i, "long": True, "name": n, "request": body(p), "message": m, "finish": r["choices"][0]["finish_reason"], "n": r["usage"]["completion_tokens"],
                 "content": m.get("content"), "reasoning": m.get("reasoning_content"), "calls": []}
            R.append(o); s = spans(log); m2, tps = stream(p) if PASS != "target" else (m, 0)
            q = {"name": n, "prompt": r["usage"]["prompt_tokens"], "n": o["n"], "steps": len(s), "tok_step": round(sum(s) / max(1, len(s)), 2), "steps_over_8": sum(x > 8 for x in s),
                 "steps_16": sum(x == 16 for x in s), "tps": round(tps, 1), "same_again": words(m) == words(m2), "invalid": invalid_text(o)}
            tf.write(json.dumps(q) + "\n"); print(json.dumps(q), flush=True)
    if not os.path.exists(OUT + ".jsonl"): open(OUT + ".jsonl", "w").write("".join(json.dumps(r) + "\n" for r in R))
