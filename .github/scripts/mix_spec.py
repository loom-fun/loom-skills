"""mix_spec.py URL OUT ROUNDS REF REFOUT: ROUNDS times the six 32K prompts of long_spec.py (400-token greedy replies), two at a time, while a third stream sends short
prompts of 1 to 24 output tokens one after another: long spans next to a stream that ends or generates its last single token, at changing epoch rows.
Replies go to OUT in spec_check.py's record format, the matching undrafted records of REF (long_ref.jsonl) to REFOUT."""
import json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
URL, OUT, ROUNDS, REF, REFOUT = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
from bench_common import doc  # noqa: E402
from spec_check import invalid_text, post
ref = [r for r in map(json.loads, open(REF)) if r["name"].endswith("32k")]
model = json.load(__import__("urllib.request", fromlist=["x"]).urlopen(URL + "/v1/models"))["data"][0]["id"]
stop, short, bad = threading.Event(), [0], []
def third():
    i = 0
    while not stop.is_set():
        n = 1 + i * 7 % 24; i += 1
        r = post(URL, {"model": model, "messages": [{"role": "user", "content": f"[{i}] Summarize this in one paragraph.\n\n" + doc(2000)[:2400]}], "max_tokens": n, "temperature": 0})
        short[0] += 1
        if r["usage"]["completion_tokens"] != n and r["choices"][0]["finish_reason"] == "length": bad.append(i)
def one(x):
    b = {**x["request"], "model": model}; r = post(URL, b); c = r["choices"][0]; m = c["message"]
    o = {"i": x["i"], "long": True, "name": x["name"], "request": b, "message": m, "finish": c["finish_reason"], "n": r["usage"]["completion_tokens"],
         "content": m.get("content"), "reasoning": m.get("reasoning_content"), "calls": []}
    print(x["name"], o["n"], "clean" if invalid_text(o) is None else f"INVALID at {invalid_text(o)}", flush=True); return o
t = time.time(); T = threading.Thread(target=third); T.start()
try:
    with ThreadPoolExecutor(2) as ex: R = list(ex.map(one, ref * ROUNDS))
finally: stop.set(); T.join()
assert short[0], "the short stream never ran"
open(OUT, "w").write("".join(json.dumps(r) + "\n" for r in R)); open(REFOUT, "w").write("".join(json.dumps(r) + "\n" for r in ref * ROUNDS))
print(f"{len(R)} long replies next to {short[0]} short ones ({len(bad)} with a wrong token count) in {time.time() - t:.0f} s")
