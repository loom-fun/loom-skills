"""accq.py URL OUT N...: 24 varied greedy prompts (240 tokens each) through a pool of N streams, for every N: draft acceptance, tokens per second over the
whole set, and the texts (OUT), to compare two builds."""
import concurrent.futures as cf, json, sys, time, urllib.request
sys.path.insert(0, "skills/loom-benchmark/scripts")
from bench_common import acceptance_between, server_draft_counters
u, out, *ns = sys.argv[1:]; M = json.load(urllib.request.urlopen(u + "/v1/models"))["data"][0]["id"]
P = ["Write an essay about the history of clocks.", "Explain how a hash map works, with a small example in C.", "Write a Python class for a bank account with tests.", "Summarize the causes of the First World War.",
     "Give a recipe for vegetable soup, step by step.", "Write a short story about a lighthouse keeper.", "Prove that the square root of 2 is irrational.", "List 20 European capitals with one fact each.",
     "Translate into French and German: The meeting moved to Thursday because the room was taken.", "Write a SQL schema for a library and three example queries.", "Explain photosynthesis to a ten-year-old.", "Write a polite email asking for a deadline extension.",
     "Compare TCP and UDP in a table.", "Write a poem in four stanzas about autumn rain.", "What are the trade-offs of nuclear power?", "Write a bash script that backs up a folder and keeps the last 7 copies.",
     "Describe how a jet engine works.", "Explain the rules of chess briefly.", "Write JSON for a menu with 6 dishes, prices and allergens.", "Schreibe einen kurzen Text ueber die Geschichte Berlins.",
     "Escribe un resumen de Don Quijote.", "Solve step by step: a train leaves at 9:40 at 80 km/h, another at 10:10 at 110 km/h. When does the second catch up?", "Write a product review of a pair of headphones.", "Explain what a monad is, with Haskell code."]
def one(p):
    r = json.load(urllib.request.urlopen(urllib.request.Request(u + "/v1/chat/completions", json.dumps({"model": M, "messages": [{"role": "user", "content": p}], "max_tokens": 240, "temperature": 0}).encode(), {"Content-Type": "application/json"}), timeout=600))
    m = r["choices"][0]["message"]; return (m.get("reasoning_content") or "") + "|" + (m.get("content") or ""), r["usage"]["completion_tokens"]
one(P[0]); res = {}; line = []
for n in map(int, ns):
    a = server_draft_counters(u); t = time.time()
    with cf.ThreadPoolExecutor(n) as ex: r = list(ex.map(one, P))
    w = time.time() - t; b = server_draft_counters(u); k = sum(x[1] for x in r); acc = acceptance_between(a, b); res[n] = {"texts": [x[0] for x in r], "acc": acc, "tps": k / w}
    print(f"{n} streams: {k} tokens, {k / w:.1f} tok/s, acceptance {acc}, proposed {b.get('draft_proposed_tokens', 0) - a.get('draft_proposed_tokens', 0):.0f}", flush=True); line.append(f"{n}: {k / w:.1f} tok/s acc {acc}")
json.dump(res, open(out, "w")); print("ACCQ " + "; ".join(line))
