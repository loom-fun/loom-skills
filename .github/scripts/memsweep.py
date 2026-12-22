"""memsweep.py URL OUT [zero:N] [sweep]: workspace / VRAM growth. zero: N times cancel the only drafting stream while a ~850-token prompt is
prefilled (epochs with prefill and no speculative span). sweep: 1-4 prompts of 10..2000 tokens together, small first, alone and beside a
drafting essay, so that every packing shape 4 rows can reach occurs. Prints each growth and the final free VRAM."""
import sys, json, threading, time, urllib.request, http.client, random, glob
u, out, *what = sys.argv[1:]; host = u.split("//")[1]; M = json.load(urllib.request.urlopen(u + "/v1/models"))["data"][0]["id"]
stop = False; t0 = time.time(); ev = ["start"]; grow = []; errs = []
def rd(k): return sum(int(open(p).read()) for p in glob.glob(f"/sys/class/drm/card*/device/mem_info_{k}"))
def used(): return max([int(open(p).read()) for p in glob.glob("/sys/class/drm/card*/device/mem_info_vram_used")] or [0]) + (0 if big else max([int(open(p).read()) for p in glob.glob("/sys/class/drm/card*/device/mem_info_gtt_used")] or [0]))
tot = max([int(open(p).read()) for p in glob.glob("/sys/class/drm/card*/device/mem_info_vram_total")] or [0]); big = tot > 8e9
def ws():
    o, best = json.load(urllib.request.urlopen(u + "/v1/status", timeout=5)), (0, 0)
    st = [o]
    while st:
        x = st.pop()
        if isinstance(x, dict):
            w = x.get("workspace")
            if isinstance(w, dict) and "committed_bytes" in w: best = max(best, (w["committed_bytes"], w.get("slab_count", 0)))
            st += x.values()
        elif isinstance(x, list): st += x
    return best
def samp():
    lw = lg = 0
    while not stop:
        try: w = ws()
        except Exception as e: w = (lw, 0)
        g = used()
        if w[0] > lw or g > lg + 3e7:
            l = f"{time.time()-t0:7.1f} workspace {w[0]/1e9:.3f} GB (+{(w[0]-lw)/1e6:.0f} MB, {w[1]} slabs) GPU {g/1e9:.2f} (+{(g-lg)/1e9:.2f}) free {(tot-g)/1e9 if big else 0:.2f} | {ev[-1]}"; grow.append(l); print(l, flush=True); lw = max(lw, w[0]); lg = max(lg, g)
        time.sleep(0.02)
def chat(txt, n, cut=None, after=None):
    c = http.client.HTTPConnection(host, timeout=300); k = 0; t = time.time()
    try:
        c.request("POST", "/v1/chat/completions", json.dumps({"model": M, "messages": [{"role": "user", "content": txt}], "max_tokens": n, "temperature": 0, "stream": True}), {"Content-Type": "application/json"}); r = c.getresponse()
        if r.status != 200: errs.append((ev[-1], r.status, r.read()[:160].decode())); print("ERR", errs[-1], flush=True); return
        for l in r:
            if l.startswith(b"data: {"): k += 1
            if after and k == after[0]: after[1].set()
            if cut and k >= cut[0]:
                time.sleep(cut[1]); return
    except Exception as e: errs.append((ev[-1], repr(e)[:160])); print("ERR", errs[-1], flush=True)
    finally: c.close()
W = "river stone engine market signal garden winter copper letter bridge theory motor canvas planet harbor silver".split()
def doc(n): return " ".join(random.choice(W) for _ in range(n))
random.seed(7); th = threading.Thread(target=samp, daemon=True); th.start()
for w in what:
    if w.startswith("zero"):
        for i in range(int(w.split(":")[1])):
            ev.append(f"zero {i}"); go = threading.Event(); d = (0, .002, .005, .01, .02, .04, .08, .15)[i % 8]
            a = threading.Thread(target=chat, args=(f"Write a long essay on the number {i}.", 300, ((1, 2, 3, 5, 9)[i % 5], d), ((1, 1, 2, 3, 6)[i % 5], go))); a.start(); go.wait(30)
            b = threading.Thread(target=chat, args=("Discuss this.\n\n" + doc((700, 850, 760, 1500)[i % 4]), 24)); b.start(); a.join(); b.join()
        print("zero done; errors", len(errs), flush=True)
    if w == "sweep":
        for beside in (0, 1):
            for n in (5, 20, 45, 100, 220, 480, 900, 1800, 4000):
                for k in (1, 2, 3, 4):
                    ev.append(f"sweep {n} words x {k}{' beside an essay' if beside else ''}"); T = []
                    if beside: T.append(threading.Thread(target=chat, args=(f"Write an essay about {doc(3)}.", 90)))
                    T += [threading.Thread(target=chat, args=("Discuss: " + doc(max(1, n + j * n // 7)), 20)) for j in range(k - (1 if beside and k == 4 else 0))]
                    for t in T: t.start(); time.sleep(0.03 if beside else 0)
                    for t in T: t.join()
stop = True; time.sleep(0.1); g = used(); w = ws()
json.dump({"growth": grow, "errors": errs, "gpu": g, "total": tot, "workspace": w}, open(out, "w"), indent=1)
print(f"FINAL workspace {w[0]/1e9:.2f} GB in {w[1]} slabs, GPU {g/1e9:.2f} of {tot/1e9:.2f}, errors {len(errs)}")
