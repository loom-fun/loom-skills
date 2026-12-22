"""memmix.py URL OUT: status + GPU memory sampler while 2-4 streams start and stop together (essays, ~850-token prompts, one 6K prompt)."""
import sys, json, threading, time, urllib.request, glob, random, hashlib
u, out = sys.argv[1:3]; M = "meta-models/Muse-Glimmer-1.5-30B"; stop = False; peak = {}; lines = []
gtt = [p for p in glob.glob("/sys/class/drm/card*/device/mem_info_gtt_used")]; vr = glob.glob("/sys/class/drm/card*/device/mem_info_vram_used")
def rd(ps): return max(int(open(p).read()) for p in ps) if ps else 0
def samp():
    last = None
    while not stop:
        try: s = json.load(urllib.request.urlopen(u + "/v1/status", timeout=5))
        except Exception as e: s = {"err": str(e)[:80]}
        t = json.dumps(s); ws = []
        def walk(o, p=""):
            if isinstance(o, dict):
                for k, v in o.items():
                    if k == "workspace" and isinstance(v, dict): ws.append({a: b for a, b in v.items() if isinstance(b, (int, float))})
                    walk(v, p + "/" + k)
            elif isinstance(o, list):
                for v in o: walk(v, p)
        walk(s); g = rd(gtt) + rd(vr); peak["gpu"] = max(peak.get("gpu", 0), g)
        cur = json.dumps(ws)
        if cur != last: lines.append((round(time.time() - t0, 1), round(g / 1e9, 2), ws)); last = cur
        time.sleep(0.2)
def chat(msg, n):
    b = {"model": M, "messages": [{"role": "user", "content": msg}], "max_tokens": n, "temperature": 0}
    try:
        r = json.load(urllib.request.urlopen(urllib.request.Request(u + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=600))
        m = r["choices"][0]["message"]; return (m.get("reasoning_content") or "") + "|" + (m.get("content") or "")
    except Exception as e: return "ERROR " + str(e)[:200] + (e.read().decode()[:200] if hasattr(e, "read") else "")
words = "river stone engine market signal garden winter copper letter bridge theory motor canvas planet harbor silver".split()
def doc(k, n): r = random.Random(k); return " ".join(r.choice(words) for _ in range(n))
t0 = time.time(); th = threading.Thread(target=samp); th.start(); res = {}
def run(name, jobs):
    ts = [threading.Thread(target=lambda j=j: res.__setitem__(name + j[0], chat(j[1], j[2]))) for j in jobs]
    [t.start() for t in ts]; [t.join() for t in ts]
time.sleep(1); lines.append(("idle", round((rd(gtt) + rd(vr)) / 1e9, 2)))
run("one", [("a", "Write an essay about the sea.", 60)])
run("two", [("a", "Write a long essay on the history of clocks.", 300), ("b", "Summarize this.\n\n" + doc(1, 700), 80)])
run("four", [("a", "Write a long essay on bridges.", 250), ("b", "Summarize this.\n\n" + doc(2, 700), 120), ("c", "Summarize this.\n\n" + doc(3, 5000), 60), ("d", "List 8 facts about rivers.", 150)])
run("three", [("a", "Write a story about a lighthouse.", 200), ("b", "Summarize this.\n\n" + doc(4, 700), 100), ("c", "Explain how a hash map works.", 150)])
stop = True; th.join()
st = json.load(urllib.request.urlopen(u + "/v1/status")); json.dump(st, open(out + ".status.json", "w"), indent=1)
json.dump(res, open(out + ".text.json", "w"), indent=1)
print("peak GPU GB", round(peak["gpu"] / 1e9, 2), "errors", [k for k, v in res.items() if v.startswith("ERROR")], "texts", hashlib.md5(json.dumps(res, sort_keys=True).encode()).hexdigest()[:8])
for l in lines[:14] + lines[-3:]: print(" ", l)
