"""conc.py URL K...: K plain requests at once for every K (no cancels), then 20 rounds of 'cancel one, start three beside a running essay';
prints GPU memory after each step and every failure."""
import sys, json, threading, time, urllib.request, http.client, glob, random
u, ks = sys.argv[1], [int(x) for x in sys.argv[2:]]; host = u.split("//")[1]; M = json.load(urllib.request.urlopen(u + "/v1/models"))["data"][0]["id"]
rd = lambda k: max([int(open(p).read()) for p in glob.glob(f"/sys/class/drm/card*/device/mem_info_{k}_used")] or [0]); G = lambda: rd("vram") + rd("gtt")
bad = []; peak = [0]; run = [True]
def samp():
    while run[0]: peak[0] = max(peak[0], G()); time.sleep(0.01)
threading.Thread(target=samp, daemon=True).start()
def chat(t, n, cut=0):
    c = http.client.HTTPConnection(host, timeout=300); k = 0
    try:
        c.request("POST", "/v1/chat/completions", json.dumps({"model": M, "messages": [{"role": "user", "content": t}], "max_tokens": n, "temperature": 0, "stream": True}), {"Content-Type": "application/json"}); r = c.getresponse()
        if r.status != 200: bad.append((r.status, r.read()[:140].decode())); return
        for l in r:
            k += l.startswith(b"data: {")
            if cut and k >= cut: return
        if k < 2: bad.append(("short", k))
    except Exception as e: bad.append(repr(e)[:140])
    finally: c.close()
def go(jobs):
    T = [threading.Thread(target=chat, args=j) for j in jobs]; [t.start() for t in T]; return T
def show(w): print(f"{w}: GPU {G()/1e9:.2f} GB, peak {peak[0]/1e9:.2f}, failures {len(bad)} {bad[-1:] if bad else ''}", flush=True)
chat("Say hello.", 20); show("one request")
for k in ks:
    [t.join() for t in go([(f"Write a paragraph about the number {i + 10 * k}.", 80) for i in range(k)])]; show(f"{k} at once")
W = "river stone engine market signal garden winter copper letter bridge theory motor".split(); r = random.Random(3)
for i in range(20):
    d = " ".join(r.choice(W) for _ in range(700)); T = go([(f"Write a long essay on the number {i}.", 150)]); chat("Discuss this text.\n\n" + d, 300, 3)
    T += go([("Discuss this text.\n\n" + d, 40), (f"List {i + 3} rivers.", 40), ("Go on from there: " + d[:900], 40)]); [t.join() for t in T]
show("20 cancel rounds"); run[0] = False
print(f"FINAL peak {peak[0]/1e9:.2f} GB, failures {len(bad)}")
