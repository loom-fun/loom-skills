"""long_spec.py URL OUT STREAMS: six long prompts per document size (LONG_SIZES, default 16K and 32K; 400-token greedy replies) in spec_check.py's record format, STREAMS at a time;
spec_check.py compare then judges a drafting server's file against the undrafted one's."""
import json, os, sys, time, urllib.request as u
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../skills/loom-benchmark/scripts"))
from bench_common import doc
from spec_check import invalid_text, post
URL, OUT, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
while not (d := json.load(u.urlopen(URL + "/v1/models"))["data"]): time.sleep(1)
T9 = "Read this documentation, then "
A = [("essay", "Write a long, detailed essay discussing this documentation."), ("story", "write a short story in which its main character has to use this system for the first time."),
     ("review", "list its ten weakest points and how you would rewrite each one."), ("code", "write a Python script that automates the most common task it describes, with comments."),
     ("faq", "write a FAQ of eight questions a new user would ask, with answers."), ("french", "resume the main ideas in French for a manager.")]
def text(z):   # there is no 4K document: the first half of the 8K one
    return doc(z) if z != 4000 else doc(8000)[:len(doc(8000)) // 2]
P = [(f"{k}{z // 1000}k", f"[seed p4 {k}] " + (q if k == "essay" else T9 + q) + "\n\n" + text(z)) for z in map(int, os.environ.get("LONG_SIZES", "16000,32000").split(",")) for k, q in A]
def one(x):
    i, (n, p) = x
    b = {"model": d[0]["id"], "messages": [{"role": "user", "content": p}], "max_tokens": 400, "temperature": 0}
    for t in range(5):
        try: r = post(URL, b); break
        except Exception as e:
            if t == 4: raise
            print("retry", n, e, flush=True); time.sleep(5)
    c = r["choices"][0]; m = c["message"]
    o = {"i": i, "long": True, "name": n, "request": b, "message": m, "finish": c["finish_reason"], "n": r["usage"]["completion_tokens"], "content": m.get("content"),
         "reasoning": m.get("reasoning_content"), "calls": []}
    print(n, r["usage"]["prompt_tokens"], o["n"], "clean" if invalid_text(o) is None else f"INVALID at {invalid_text(o)}", flush=True)
    return o
t = time.time()
with ThreadPoolExecutor(N) as ex: R = list(ex.map(one, enumerate(P)))
open(OUT, "w").write("".join(json.dumps(r) + "\n" for r in R)); print(f"{N} streams: {time.time() - t:.1f} s, {sum(r['n'] for r in R)} tokens")
