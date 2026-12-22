"""Speculative-decoding equivalence gate: a drafting package must produce exactly the target's own output.

Drafting only changes how many tokens one target pass verifies; every committed token is the target's own
choice (greedy, or the same counter-based draw at the same position with a fixed seed). So the gate compares the
package as built (drafting on) with the same package and the same compiled program with drafting off (a copy of
model.json whose execution has draft_depth 0) on identical requests; a package with image input (/v1/models lists
"image") adds image questions (greedy and seeded sampling), since M-RoPE positions flow through verify and drafting.

usage:
  spec_check.py card PKG                 -> writes PKG/model_target.json (draft_depth 0, one epoch per turn)
  spec_check.py record URL MODEL OUT [--lean | --long]
                                         -> completions of the fixed request set (greedy + seeded sampling) as JSON lines;
                                            --lean (gates.sh LEVEL=dev): 5 requests (6 with images) of at most 128 tokens (greedy, seeded,
                                            tool call, thinking, one image when the package takes images);
                                            --long (gates.sh LEVEL=full, or SPEC_LONG=1 at another level): + long_set, seven 400-token replies to 16K and
                                            32K documents (a request past the served context is recorded as refused and counted in the verdict line);
                                            SPEC_PENALTIES=1 adds 12 penalized requests (penalized_set)
                                            SPEC_DIST=1 (draft.accept.standard): + dist_set, SPEC_DIST_N seeds per prompt (default 200)
  spec_check.py compare TARGET.jsonl DRAFT.jsonl [--metrics URL | --metrics-file FILE] [--pkg PKG --llama URL]
                                         -> exit 1 unless every completion is identical or (with --llama) every
                                            greedy divergence is a near-tie; prints acceptance if --metrics
gates.sh / port.sh run: record on the drafting server, stop it, serve model_target.json, record, compare.
Distribution mode (SPEC_DIST=1, packages with draft.accept.standard): a sampled request's drafted output is the target's
distribution but not its token sequence, so sampled requests are not compared token by token; instead dist_set's short
sampled completions (many seeds per prompt) of the two servers must not differ in distribution: a two-sample chi-square test
on the completions' first 1, 2, 3, 4 and 6 words per prompt, failing below a family-wise 1 % (Bonferroni). Greedy requests
stay token-identical.
A difference is either a bug (verification, acceptance or state replay) or a near-tie flipped by rounding: wide
verification (more than 4 tokens per epoch) takes the f16 WMMA GEMM where 1-token decode takes the f32 matvec,
the same mixed-epoch effect consistency.py documents. With --pkg/--llama a greedy divergence passes when llama.cpp
puts both tokens in its top-10 within the near-tie rule (bench_common.near_tie); a sampled divergence passes when
the same prompt's greedy pair is identical or a near-tie. Everything must still be deterministic.
A reply of the drafting server with an invalid character (U+FFFD, a token that is no text) that the target's reply does not have fails, near-tie or not;
so does one in both replies of a long_set request. The last character of a reply cut at max_tokens may be half of a multi-token character.
"""
import json
import os
import sys
import urllib.error
import urllib.request

PROMPTS = [
    "What is the capital of France? Answer in one sentence.",
    "Write a Python function that returns the n-th Fibonacci number, with a docstring.",
    "List the first ten prime numbers separated by commas.",
    "Explain how a hash map works, in about 150 words.",
    "Count from 1 to 60, separated by spaces.",
]
DOC = ("Speculative decoding drafts several tokens cheaply and lets the large model verify them in one pass. "
       "Each verified token is exactly what the large model would have produced on its own. ") * 40
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city.",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]


def post(url, body):
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=3600))


def image_requests(model):
    """Packages with image input: drafting must not change image answers either (M-RoPE positions in verify/draft)."""
    from vision_golden import builtin_images, data_url
    ims = builtin_images()
    out = []
    for name, samp in (("shapes", {"temperature": 0}), ("wide", {"temperature": 0}),
                       ("shapes", {"temperature": 0.7, "top_p": 0.9, "top_k": 20, "seed": 7})):
        im, q = ims[name]
        out.append({"model": model, "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url(im)}},
                                                                             {"type": "text", "text": q + " Answer in detail."}]}],
                    "max_tokens": 200, "chat_template_kwargs": {"enable_thinking": False}, **samp})
    return out


def has_images(url):
    try:
        d = json.load(urllib.request.urlopen(url + "/v1/models", timeout=30))
        return any("image" in (m.get("input_modalities") or []) for m in d.get("data", []))
    except Exception:  # noqa: BLE001
        return False


def requests_set(model, images=False):
    out = []
    for i, p in enumerate(PROMPTS):
        for samp in ({"temperature": 0}, {"temperature": 0.7, "top_p": 0.9, "top_k": 20, "seed": 1000 + i}):
            out.append({"model": model, "messages": [{"role": "user", "content": p}], "max_tokens": 256,
                        "chat_template_kwargs": {"enable_thinking": False}, **samp})
    out.append({"model": model, "messages": [{"role": "user", "content": DOC + "\n\nSummarize the text above in three sentences."}],
                "max_tokens": 200, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
    out.append({"model": model, "messages": [{"role": "user", "content": "What's the weather in Paris and in Rome?"}], "tools": TOOLS,
                "max_tokens": 200, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
    out.append({"model": model, "messages": [{"role": "user", "content": "Think step by step: what is 17 * 23?"}],
                "max_tokens": 300, "temperature": 0})
    return out + (image_requests(model) if images else [])


def lean_set(model, images=False):
    """A few requests that still cross every drafting path: greedy, seeded sampling, a tool call, a thinking turn
    and (with image input) one image; 128 tokens each (several verify epochs at depth 3)."""
    full = requests_set(model, images)
    k = 3 * images   # the image requests come last
    pick = [full[0], full[2], full[3], full[-2 - k], full[-1 - k]] + full[-3:-2] * images
    return [dict(b, max_tokens=min(b["max_tokens"], 128)) for b in pick]


LONG_ASKS = [(16000, "essay", "Write a long, detailed essay discussing this documentation."),
             (16000, "code", "Read this documentation, then write a Python script that automates the most common task it describes, with comments."),
             (16000, "faq", "Read this documentation, then write a FAQ of eight questions a new user would ask, with answers."),
             (16000, "story", "Read this documentation, then write a short story in which its main character has to use this system for the first time."),
             (32000, "essay", "Write a long, detailed essay discussing this documentation."),
             (32000, "code", "Read this documentation, then write a Python script that automates the most common task it describes, with comments."),
             (32000, "review", "Read this documentation, then list its ten weakest points and how you would rewrite each one.")]


def long_set(model):
    """LEVEL=full: long replies after 16K and 32K documents. The attention kernels of a long context split the keys into chunks, so a drafted span meets
    their edges only every 128 to 512 positions: 400 tokens cross several, and the short requests above cross none past 8K."""
    from bench_common import doc
    return [{"model": model, "messages": [{"role": "user", "content": f"[{tag}] {ask}\n\n{doc(n)}"}], "max_tokens": 400, "temperature": 0} for n, tag, ask in LONG_ASKS]


def invalid_text(r):
    """An invalid character in a record's text (docstring above): its position, or None. A reply cut at its token limit without any text or tool
    call is invalid at 0: its tokens went to a header or a call that the reply parser withholds."""
    if r.get("finish") == "length" and (r.get("n") or 0) >= 16 and not (r.get("reasoning") or r.get("content") or r.get("calls")):
        return 0
    for part in (r.get("reasoning") or "", r.get("content") or ""):
        k = part.find("\ufffd")
        if k >= 0 and not (r.get("finish") == "length" and k == len(part) - 1):
            return k
    return None


def penalized_set(model):
    """SPEC_PENALTIES=1: seeded and greedy requests with presence / frequency / repeat penalties and min_p, the paths a drafter that
    applies the request's penalties to its proposals (choice draft.propose.penalize) changes; off by default (older packages
    reject the fields)."""
    if os.environ.get("SPEC_PENALTIES") != "1":
        return []
    sets = ({"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5},
            {"temperature": 0, "presence_penalty": 1.5},
            {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "repeat_penalty": 1.1, "frequency_penalty": 0.5, "min_p": 0.05})
    return [{"model": model, "messages": [{"role": "user", "content": p}], "max_tokens": 160,
             "chat_template_kwargs": {"enable_thinking": False}, **s, **({"seed": 2000 + 7 * i + j} if s["temperature"] else {})}
            for i, p in enumerate(PROMPTS[:4]) for j, s in enumerate(sets)]


DIST_PROMPTS = ["Write one sentence about a city you like.", "Name an animal and say one thing about it.",
                "Start a short story with a single sentence."]


def dist_set(model):
    """SPEC_DIST=1: short sampled completions (16 tokens, thinking off, the authors' settings) of three open prompts, SPEC_DIST_N seeds each."""
    if os.environ.get("SPEC_DIST") != "1":
        return []
    n = int(os.environ.get("SPEC_DIST_N", "200"))
    base = int.from_bytes(os.urandom(4), "little") % (1 << 30)   # fresh seeds per server: the two samples must be independent
    return [{"model": model, "messages": [{"role": "user", "content": p}], "max_tokens": 16, "temperature": 1.0, "top_p": 0.95, "top_k": 20,
             "seed": base + s, "chat_template_kwargs": {"enable_thinking": False}} for p in DIST_PROMPTS for s in range(n)]


def record(url, model, path, lean=False, long=False):
    with open(path, "w") as f:
        reqs = [(b, False) for b in (lean_set if lean else requests_set)(model, has_images(url)) + penalized_set(model)]
        for i, (body, is_long) in enumerate(reqs + [(b, True) for b in (long_set(model) if long else [])]):
            try:
                r = post(url, body)
            except urllib.error.HTTPError as e:
                if not is_long or e.code != 400:
                    raise
                f.write(json.dumps({"i": i, "long": True, "refused": e.read().decode(errors="replace")[:300]}) + "\n")   # past the served context
                continue
            c = r["choices"][0]
            m = c["message"]
            f.write(json.dumps({"i": i, **({"long": True} if is_long else {}), "request": body, "message": m, "finish": c["finish_reason"], "n": r["usage"]["completion_tokens"],
                                "content": m.get("content"), "reasoning": m.get("reasoning_content"),
                                "calls": [(t["function"]["name"], t["function"]["arguments"]) for t in m.get("tool_calls") or []]}) + "\n")
            f.flush()
        for body in dist_set(model):
            r = post(url, body)
            f.write(json.dumps({"dist": True, "prompt": body["messages"][0]["content"], "seed": body["seed"],
                                "content": r["choices"][0]["message"].get("content") or ""}) + "\n")
        f.flush()


def chi2_sf(x, df):
    """P(chi-square with df degrees of freedom >= x): the regularized upper incomplete gamma Q(df / 2, x / 2)."""
    import math
    a, z = df / 2.0, x / 2.0
    if z <= 0:
        return 1.0
    if z < a + 1:   # series for P, then 1 - P
        term = total = 1.0 / a
        n = a
        for _ in range(1000):
            n += 1
            term *= z / n
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        return max(0.0, 1.0 - total * math.exp(-z + a * math.log(z) - math.lgamma(a)))
    b, c, d = z + 1 - a, 1e300, 1.0 / (z + 1 - a)   # continued fraction for Q
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = b + an / c
        c = c if abs(c) > 1e-300 else 1e-300
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-15:
            break
    return math.exp(-z + a * math.log(z) - math.lgamma(a)) * h


def two_sample_chi2(xs, ys):
    """(statistic, df, p) of a two-sample chi-square test of categorical samples; categories with an expected count below 5 pooled."""
    from collections import Counter
    cx, cy = Counter(xs), Counter(ys)
    nx, ny = len(xs), len(ys)
    cats, other = [], [0, 0]
    for k in set(cx) | set(cy):
        tot = cx[k] + cy[k]
        if min(tot * nx, tot * ny) / (nx + ny) < 5:
            other[0] += cx[k]; other[1] += cy[k]
        else:
            cats.append((cx[k], cy[k]))
    if sum(other):
        cats.append(tuple(other))
    if len(cats) < 2:
        return 0.0, 0, 1.0
    stat = 0.0
    for a, b in cats:
        t = a + b
        ea, eb = t * nx / (nx + ny), t * ny / (nx + ny)
        stat += (a - ea) ** 2 / ea + (b - eb) ** 2 / eb
    df = len(cats) - 1
    return stat, df, chi2_sf(stat, df)


def dist_compare(a, b, alpha=0.01):
    """Distribution mode: no prefix-length / prompt shows a difference at the family-wise level alpha. Returns failures."""
    tests = []
    for prompt in DIST_PROMPTS:
        xa = [r["content"].split() for r in a if r.get("prompt") == prompt]
        xb = [r["content"].split() for r in b if r.get("prompt") == prompt]
        if not xa or not xb:
            continue
        for nw in (1, 2, 3, 4, 6):
            stat, df, p = two_sample_chi2([" ".join(w[:nw]) for w in xa], [" ".join(w[:nw]) for w in xb])
            tests.append((prompt, nw, stat, df, p, len(xa), len(xb)))
    bad = 0
    for prompt, nw, stat, df, p, na, nb in tests:
        flag = p < alpha / max(1, len(tests))
        bad += flag
        print(f"DIST {'FAIL' if flag else 'ok  '} {prompt[:40]!r} first {nw} words: chi2 {stat:.1f} df {df} p {p:.3g} (n {na} / {nb})")
    return bad, len(tests)


def card(pkg):
    m = json.load(open(f"{pkg}/model.json"))
    for p in m["presets"].values():
        ex = p.get("execution", {})
        ex["draft_depth"] = 0
        ex.pop("continuation_epochs", None)
    json.dump(m, open(f"{pkg}/model_target.json", "w"), indent=1)
    print(f"{pkg}/model_target.json")


def near_tie_divergence(x, y, pkg, llama):
    """(ok, message) for a greedy divergence: llama.cpp's log-probs at the first differing token."""
    from bench_common import Package, llama_greedy, near_tie_at
    P = Package(pkg)
    req = x["request"]
    think = (req.get("chat_template_kwargs") or {}).get("enable_thinking")
    prompt = P.render_messages(req["messages"], req.get("tools"), enable_thinking=think)
    t1 = P.ids(P.raw_from_chat(x["message"], x["finish"] == "stop", think, prompt))
    t2 = P.ids(P.raw_from_chat(y["message"], y["finish"] == "stop", think, prompt))
    k = next((j for j, (u, v) in enumerate(zip(t1, t2)) if u != v), min(len(t1), len(t2)))
    if k >= min(len(t1), len(t2)):
        return False, f"one completion is a prefix of the other at token {k} (not a near-tie)"
    g = llama_greedy(llama, P.ids(prompt) + t1[:k], 1, P, n_probs=10)[0]
    if not g.get("completion_probabilities"):   # no log-probs, no verdict: a failure, not a crash
        return False, (f"llama.cpp gave no log-probs at token {k}: {P.tok.decode(t1[max(0, k - 8):k])!r} then {P.tok.decode(t1[k:k + 1])!r} vs "
                       f"{P.tok.decode(t2[k:k + 1])!r}; its reply: {json.dumps({f: v for f, v in g.items() if f != 'generation_settings' and f != 'prompt'})[:600]}")
    top = {t["id"]: t["logprob"] for t in g["completion_probabilities"][0]["top_logprobs"]}
    ok = near_tie_at(llama, P.ids(prompt) + t1[:k], top, t1[k], t2[k], P)
    gap = abs(top[t1[k]] - top[t2[k]]) if t1[k] in top and t2[k] in top else None
    return ok, f"first divergence at token {k}: {P.tok.decode(t1[k:k + 1])!r} vs {P.tok.decode(t2[k:k + 1])!r}, llama.cpp gap {gap}"


def compare(a_path, b_path, metrics=None, pkg=None, llama=None):
    a = [json.loads(l) for l in open(a_path)]
    b = [json.loads(l) for l in open(b_path)]
    da, db = [r for r in a if r.get("dist")], [r for r in b if r.get("dist")]
    dist = bool(da or db)
    a, b = [r for r in a if not r.get("dist")], [r for r in b if not r.get("dist")]
    bad = ties = 0
    dist_skipped = 0
    greedy_ok = {}
    refused = 0
    for x, y in zip(a, b):
        if "refused" in x or "refused" in y:
            if "refused" in x and "refused" in y:
                refused += 1
            else:
                bad += 1
                print(f"DIFF request {x['i']}: refused by one server only: target {x.get('refused')!r} | draft {y.get('refused')!r}")
            continue
        kx, ky = invalid_text(x), invalid_text(y)
        if ky is not None and (kx is None or x.get("long")):
            t = (y.get("reasoning") or "") + (y.get("content") or "")
            what = f"has a token that is no text at char {ky}: {t[max(0, ky - 40):ky + 20]!r}" if t else f"is empty ({y['n']} tokens, no text, no tool call)"
            print(f"INVALID request {y['i']}: the drafted reply {what} (target: {'also' if kx is not None else 'clean'})")
            bad += 1
            continue
        same = all(x[k] == y[k] for k in ("content", "reasoning", "calls", "n"))
        req = x.get("request") or {}
        key = json.dumps(req.get("messages"))
        greedy = not req.get("temperature")
        image = any(isinstance(m.get("content"), list) for m in req.get("messages") or [])   # judged exact (no llama.cpp near-tie)
        if same:
            greedy_ok.setdefault(key, True)
            continue
        if dist and not greedy:   # distribution mode: a sampled request is judged by dist_compare, not token by token
            dist_skipped += 1
            continue
        s1, s2 = (x["reasoning"] or "") + (x["content"] or ""), (y["reasoning"] or "") + (y["content"] or "")
        k = next((j for j, (c1, c2) in enumerate(zip(s1, s2)) if c1 != c2), min(len(s1), len(s2)))
        print(f"DIFF request {x['i']} at char {k}: target {s1[max(0, k - 40):k + 40]!r} | draft {s2[max(0, k - 40):k + 40]!r}")
        ok = False
        if pkg and llama and greedy and "message" in x and not image:
            ok, why = near_tie_divergence(x, y, pkg, llama)
            print(f"   {'near-tie' if ok else 'NOT a near-tie'}: {why}")
            greedy_ok[key] = ok
        elif pkg and llama and not greedy and not image:
            ok = greedy_ok.get(key, False)
            print(f"   sampled: {'accepted (its greedy pair is identical or a near-tie)' if ok else 'not accepted'}")
        ties += ok
        bad += not ok
    if len(a) != len(b):
        bad += 1
        print(f"DIFF: {len(a)} vs {len(b)} records")
    acc = ""
    if metrics:
        from bench_common import draft_counters
        text = (urllib.request.urlopen(metrics + "/metrics", timeout=30).read().decode() if metrics.startswith("http")
                else open(metrics).read())
        vals = draft_counters(text)
        if vals.get("draft_proposed_tokens"):
            acc = f", acceptance {vals['draft_accepted_inputs'] / vals['draft_proposed_tokens']:.0%} of {int(vals['draft_proposed_tokens'])} proposals"
    dmsg = ""
    nlong = sum(1 for r in a if r.get("long"))
    if nlong:
        dmsg = f"; {nlong - refused} long-context replies" + (f", {refused} refused (past the served context)" if refused else "")
        if refused == nlong:
            print("long_set: every request is past the served context; nothing long was checked")
    if dist:
        dbad, dn = dist_compare(da, db)
        bad += dbad
        dmsg += f"; distribution mode: {dist_skipped} sampled requests not compared token by token, {dn - dbad}/{dn} distribution tests pass ({len(da)} / {len(db)} samples)"
    print(f"SPEC_CHECK {'PASS' if not bad else 'FAIL'}: {len(a) - bad - ties - dist_skipped - refused}/{len(a) - refused} completions identical, {ties} near-tie{acc}{dmsg}")
    return 0 if not bad else 1


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "card":
        card(sys.argv[2])
    elif cmd == "record":
        record(sys.argv[2], sys.argv[3], sys.argv[4], "--lean" in sys.argv[5:], "--long" in sys.argv[5:])
    elif cmd == "compare":
        flag = "--metrics" if "--metrics" in sys.argv else ("--metrics-file" if "--metrics-file" in sys.argv else None)
        m = sys.argv[sys.argv.index(flag) + 1] if flag else None
        opt = lambda f: sys.argv[sys.argv.index(f) + 1] if f in sys.argv else None
        sys.exit(compare(sys.argv[2], sys.argv[3], m, opt("--pkg"), opt("--llama")))
