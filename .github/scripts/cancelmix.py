"""cancelmix.py URL N: the adversary's cancel scenario, N rounds; prints every growth of the committed workspace and every failure."""
import sys, json, threading, time, urllib.request, http.client, random
u, N = sys.argv[1], int(sys.argv[2]); M = "meta-models/Muse-Glimmer-1.5-30B"; host = u.split("//")[1]; stop = False; t0 = time.time(); ev = ["start"]
def ws():
    s = json.load(urllib.request.urlopen(u + "/v1/status", timeout=5)); out = []
    def w(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "workspace" and isinstance(v, dict) and "committed_bytes" in v: out.append((v["committed_bytes"], v.get("slab_count")))
                w(v)
        elif isinstance(o, list): [w(v) for v in o]
    w(s); return out
import glob
G=lambda: sum(max([int(open(p).read()) for p in glob.glob('/sys/class/drm/card*/device/mem_info_%s_used'%k)] or [0]) for k in ('gtt','vram'))
def samp():
    last = 0; gl = 0
    while not stop:
        try: c = ws()
        except Exception as e: c = [(-1, str(e)[:60])]
        g = G()
        if g > gl + 5e7: print(round(time.time() - t0, 1), f'   GPU {g/1e9:.2f} GB (+{(g-gl)/1e9:.2f}) {ev[-1]}', flush=True); gl = g
        m = max(x[0] for x in c) if c else 0
        if m > last or m < 0: print(round(time.time() - t0, 1), f"workspace {m/1e9:.3f} GB (+{(m-last)/1e9:.3f}) {c[0][1]} slabs; {ev[-1]}", flush=True); last = m
        if m < 0: time.sleep(5)
        time.sleep(0.03)
def chat(msgs, n, cut=None):
    b = {"model": M, "messages": msgs, "max_tokens": n, "temperature": 0, "stream": True}; c = http.client.HTTPConnection(host, timeout=300)
    try:
        c.request("POST", "/v1/chat/completions", json.dumps(b), {"Content-Type": "application/json"}); r = c.getresponse()
        if r.status != 200: print(round(time.time() - t0, 1), "HTTP", r.status, r.read()[:200], flush=True); return ""
        got = ""
        for l in r:
            l = l.decode().strip()
            if not l.startswith("data: {"): continue
            j = json.loads(l[6:]); d = (j.get("choices") or [{}])[0].get("delta") or {}; got += (d.get("reasoning_content") or "") + (d.get("content") or "")
            if cut and len(got) >= cut: break
        return got
    except Exception as e: print(round(time.time() - t0, 1), "ERR", repr(e)[:160], flush=True); return ""
    finally: c.close()
W = "river stone engine market signal garden winter copper letter bridge theory motor canvas planet harbor silver".split()
def doc(k, n): r = random.Random(k); return " ".join(r.choice(W) for _ in range(n))
th = threading.Thread(target=samp, daemon=True); th.start(); U = lambda t: {"role": "user", "content": t}
for k in range(N):
    cut = (3, 25, 80, 160, 333, 3)[k % 6]; d = doc(k, (700, 1500, 3000, 700, 850, 6000)[k % 6]); ev.append(f"round {k} cut {cut}")
    q = U("Write a long, detailed discussion of this text.\n\n" + d); T = []
    def go(*a): t = threading.Thread(target=chat, args=a); t.start(); T.append(t)
    go([U(f"Write a long essay on the number {k + 3} in mathematics.")], 200)
    if k % 2: time.sleep(random.random() * 0.4)
    chat([q], 400, cut); go([q, {"role": "assistant", "content": "It is a list."}, U("Go on from there.")], 60); go([U(f"List {k + 5} facts about rivers, with numbers.")], 60); go([q], 60); [t.join() for t in T]
stop = True; print("done", ws())
