"""Sampling gate: temperature / top_p / top_k / seed behave as specified.

Checks, on one short prompt with thinking off when the template allows it:
  1. temperature 0 == a request without sampling fields (greedy), and top_k 1 == greedy;
  2. the same seed reproduces the same completion; different seeds vary;
  3. the empirical first-token distribution at temperature 1 (N draws, distinct seeds) matches
     llama.cpp's probabilities for the same prompt ids (total-variation distance), when --llama is given;
  4. penalties and min_p (loom-skills#1797): neutral values (presence 0, frequency 0, repeat 1, min_p 0) == greedy;
     min_p 1 at temperature 1 == greedy; out-of-range values are refused with HTTP 400; presence + frequency change a
     repetitive greedy completion and reproduce; with --llama, the penalized greedy completion (presence + frequency)
     follows llama.cpp's token for token up to a near tie of the penalized logits (computed from llama.cpp's own top
     log-probs and the window counts), a repeat value the reference reacts to (1.5, 2, 3, 5: the first that changes its
     text; none = skipped) follows it inside the 64-token window (allowances: a near tie of two unpenalized tokens, or of the penalized log-probs at the divergence) and changes the completion (without --llama: only reproducibility), and with draws, the first-token
     distribution under presence + repeat penalties matches llama.cpp's post-sampling probabilities. A vLLM reference
     (safetensors packages) has repeat only: its presence / frequency count generated tokens alone and it samples nothing.

usage: sampling_check.py PKG LOOM_URL [--llama URL] [--draws 200]
  --draws 0: checks 1-2 only (gates.sh LEVEL=dev); --llama then only decides whether check 2's
  "different seeds vary" applies (one cached 1-token reference)
"""
import argparse
import collections
import math
import sys

import requests

from bench_common import Package, llama_completion, llama_greedy, reference_identity

REPEAT_LADDER = (1.5, 2.0, 3.0, 5.0)
PROMPT = "Pick a random fruit: apple, banana, cherry or grape. Answer with just the fruit name in lowercase."
REPEAT_PROMPT = "Write the word apple twenty times, separated by spaces, and nothing else."
PENALTY_WINDOW = 64   # llama.cpp's penalty_last_n default
NEAR_TIE = 1.0        # nats: a penalized top-2 gap below this may flip on numerics alone (golden.py's near-tie rule)


def has_penalties(pkg, url, model_id):
    """Whether the package implements presence_penalty (loom-skills#1797; packages built before it ignore the field). Any of:
    its controller names the field, its programs carry the token ring kernels, or the server refuses an out-of-range value.
    A package that has any marker runs the checks, so a renamed constant cannot turn them into a SKIP."""
    import glob
    import os
    key = "presence_penalty".encode().hex()
    texts = [open(path, encoding="utf-8").read() for path in glob.glob(os.path.join(pkg, "program", "**", "*.loom"), recursive=True)]
    if any(key in t for t in texts) or any("@g_hist_penalize" in t for t in texts):
        return True
    r = requests.post(url + "/v1/chat/completions", timeout=600,
                      json={"model": model_id, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1, "presence_penalty": 2.5})
    return r.status_code == 400


def penalized_divergence(pkg, prompt_ids, loom_text, llama_gen, llama_cp, presence, frequency):
    """(agreeing tokens, None) when Loom's text is llama.cpp's completion, else (index of the first llama.cpp token Loom's
    text leaves, penalized top-2 gap there in nats or None when llama.cpp's top list cannot tell). A special token in llama.cpp's
    completion (its end of turn) matches when Loom's text ends there too: the chat reply carries no special tokens. A
    byte-fallback token that ends inside a UTF-8 character (an emoji's first bytes) decodes to U+FFFD until the
    character's last byte arrives, so the prefix is compared without that trailing replacement character."""
    for i in range(len(llama_gen)):
        if pkg.tok.decode([llama_gen[i]], skip_special_tokens=True) == "" and pkg.tok.decode([llama_gen[i]], skip_special_tokens=False):
            if loom_text == pkg.tok.decode(llama_gen[:i], skip_special_tokens=False).rstrip("\ufffd"):
                return len(llama_gen), None
            break
        if not loom_text.startswith(pkg.tok.decode(llama_gen[:i + 1], skip_special_tokens=False).rstrip("\ufffd")):
            break
    else:
        return len(llama_gen), None
    if i >= len(llama_cp):
        return i, None
    window = (list(prompt_ids) + list(llama_gen[:i]))[-PENALTY_WINDOW:]
    counts = collections.Counter(window)
    scored = sorted(((t["logprob"] - counts[t["id"]] * frequency - (presence if counts[t["id"]] else 0.0), t["id"])
                     for t in llama_cp[i]["top_logprobs"]), reverse=True)
    return i, (scored[0][0] - scored[1][0]) if len(scored) > 1 else None


def default_temperature(pkg):
    """The temperature the package's controller uses when a request sets none (program/**/control.loom, or SDK 0.3.0
    model.json presets.*.options.sampling.temperature), 0.0 when greedy or not stated."""
    import glob
    import json
    import os
    import re
    for path in sorted(glob.glob(os.path.join(pkg, "program", "**", "control.loom"), recursive=True)):
        m = re.search(r"(?m)^\s*%temperature = scalar\.constant ([-+0-9.eE]+) : f32$", open(path, encoding="utf-8").read())
        if m:
            return float(m.group(1))
    mpath = os.path.join(pkg, "model.json")
    if os.path.isfile(mpath):
        try:
            presets = (json.load(open(mpath, encoding="utf-8")).get("presets") or {}).values()
            for preset in presets:
                t = ((preset.get("options") or {}).get("sampling") or {}).get("temperature")
                if t is not None:
                    return float(t)
        except (OSError, ValueError, TypeError):
            pass
    return 0.0


def penalty_checks(a, P, ask, msgs, extra, thinking, greedy):
    """Check 4 (loom-skills#1797) -> [(name, ok)]."""
    checks = []
    checks.append(("neutral penalties == greedy", ask(temperature=0, presence_penalty=0, frequency_penalty=0, repeat_penalty=1.0,
                                                      min_p=0) == greedy))
    checks.append(("min_p 1 at temperature 1 == greedy", ask(temperature=1.0, min_p=1.0, seed=99) == greedy))
    refused = []
    for bad in ({"presence_penalty": 2.5}, {"frequency_penalty": -3}, {"repeat_penalty": 0}, {"min_p": 1.5}):
        r = requests.post(a.url + "/v1/chat/completions", timeout=600,
                          json={"model": P.model_id, "messages": msgs, "max_tokens": 4, **extra, **bad})
        refused.append(r.status_code == 400)
    checks.append((f"out-of-range penalties refused with HTTP 400 ({sum(refused)} of {len(refused)})", all(refused)))
    rmsgs = [{"role": "user", "content": REPEAT_PROMPT}]
    pen = dict(presence_penalty=1.5, frequency_penalty=0.5)

    def ask_repeat(**kw):
        r = requests.post(a.url + "/v1/chat/completions", timeout=600,
                          json={"model": P.model_id, "messages": rmsgs, "max_tokens": 48, "temperature": 0, **extra, **kw}).json()
        if "error" in r:
            raise SystemExit(f"Loom error: {r['error']}")
        ch = r["choices"][0]
        return P.raw_from_chat(ch["message"], ch["finish_reason"] == "stop", thinking)   # the raw text, as llama.cpp's tokens decode
    plain_repeat = ask_repeat()
    pen_repeat = ask_repeat(**pen)
    checks.append(("penalties change a repetitive greedy completion", pen_repeat != plain_repeat))
    checks.append(("penalized greedy reproduces", ask_repeat(**pen) == pen_repeat))
    if not a.llama:   # no reference to compare: the penalty must act (some ladder value changes Loom's own text) and reproduce
        changed = next((v for v in REPEAT_LADDER if ask_repeat(repeat_penalty=v) != plain_repeat), None)
        checks.append((f"repeat_penalty changes a repetitive greedy completion (ladder {REPEAT_LADDER})", changed is not None))
        if changed is not None:
            checks.append((f"repeat_penalty {changed} reproduces", ask_repeat(repeat_penalty=changed) == ask_repeat(repeat_penalty=changed)))
        return checks
    rids = P.ids(P.render_messages(rmsgs, None, thinking))
    checks += repeat_reference(a, P, rids, lambda r: ask_repeat(repeat_penalty=r), plain_repeat)
    if reference_identity(P.cfg) is not None:   # vLLM counts only generated tokens for presence / frequency: the shim refuses them
        print("SKIP penalized greedy == reference: the vLLM reference has no llama.cpp presence / frequency penalties")
        return checks
    lr, lgen, lcp = llama_greedy(a.llama, rids, 48, P, n_probs=20, **pen)
    if lr.get("_pending"):   # deferred (LLAMA_DEFER): the re-run compares from the cache
        print("SKIP penalized greedy == llama.cpp: llama.cpp's answer is pending")
        return checks
    at, gap = penalized_divergence(P, rids, pen_repeat, lgen, lcp, pen["presence_penalty"], pen["frequency_penalty"])
    if not lgen:
        checks.append((f"penalized greedy == llama.cpp (llama.cpp returned no tokens: {lr.get('error', '')})", False))
    elif at == len(lgen):
        checks.append((f"penalized greedy == llama.cpp ({at} tokens)", True))
    elif gap is not None and gap < NEAR_TIE:
        print(f"OK   penalized greedy == llama.cpp for {at} tokens, then a near tie of the penalized logits ({gap:.2f} nats)")
    else:
        checks.append((f"penalized greedy == llama.cpp (differs at token {at} of {len(lgen)}, penalized gap "
                       f"{'unknown' if gap is None else f'{gap:.2f} nats'}): loom {pen_repeat[:80]!r}", False))
    return checks


def loom_token(P, loom_text, llama_gen, at):
    """Loom's token at the divergence: the first token of its text after llama.cpp's first `at` tokens, re-encoded (a listed
    token whose piece only prefixes it is not Loom's); None when Loom's text does not continue that prefix."""
    head = P.tok.decode(llama_gen[:at], skip_special_tokens=False)
    rest = loom_text[len(head):] if loom_text.startswith(head) else ""
    ids = P.ids(rest) if rest else []
    return ids[0] if ids else None


def penalized_tie(a, P, rids, loom_text, llama_gen, at, value):
    """(gap, pending): logp(llama.cpp's token) - logp(Loom's token) in nats under llama.cpp's penalties at `value`, from one more
    request (prompt + its first `at` tokens, penalties then temperature 1, post-sampling log-probs), where
    repeat_penalty's multiplicative effect on either token's logit (inside the window) shows. Loom's token is the first of its
    text re-encoded at the divergence, one token back when the reference's last agreeing token is only the start of it. gap
    None when Loom's token is not in the list or the reference gave none; pending True when the answer is deferred
    (LLAMA_DEFER: the re-run reads it)."""
    if at > 0:   # a reference token that is only the start of Loom's next token (" " then "apple" against " apple"): the split is one back
        back = loom_token(P, loom_text, llama_gen, at - 1)
        if back is not None and back != llama_gen[at - 1]:
            at = at - 1
    loom = loom_token(P, loom_text, llama_gen, at)
    if loom is None or loom == llama_gen[at]:
        return None, False
    body = dict(prompt=list(rids) + list(llama_gen[:at]), n_predict=1, n_probs=20, post_sampling_probs=True,
                samplers=["penalties", "temperature"], temperature=1.0, top_k=0, top_p=1.0, min_p=0.0, repeat_penalty=value,
                presence_penalty=0.0, frequency_penalty=0.0, cache_prompt=False, return_tokens=True)
    r = llama_completion(a.llama, body, P)
    if r.get("_pending"):
        return None, True
    cp = r.get("completion_probabilities") or []
    probs = {t["id"]: t["prob"] for t in (cp[0].get("top_probs") or [])} if cp else {}
    if probs.get(llama_gen[at], 0) <= 0 or probs.get(loom, 0) <= 0:
        top = sorted(probs.items(), key=lambda kv: -kv[1])[:5]
        print(f"     note: penalized log-probs at token {at}: reference token {llama_gen[at]} p={probs.get(llama_gen[at])}, "
              f"loom token {loom} p={probs.get(loom)}, {len(probs)} listed, top {top}, error {r.get('error', '')!r}")
        return None, False
    return math.log(probs[llama_gen[at]]) - math.log(probs[loom]), False


def unpenalized_tie(P, rids, loom_text, llama_gen, llama_cp, at):
    """The gap in nats between llama.cpp's token at `at` and the one Loom's text continues with, when neither is in the
    penalty window (repeat_penalty leaves both logits as they are, so llama.cpp's top log-probs, taken before its samplers,
    rank them exactly); None when either is penalized, Loom's token is not in the top list, or the list is missing."""
    if at >= len(llama_cp):
        return None
    window = set((list(rids) + list(llama_gen[:at]))[-PENALTY_WINDOW:])
    top = {t["id"]: t["logprob"] for t in llama_cp[at]["top_logprobs"]}
    ref = llama_gen[at]
    loom = loom_token(P, loom_text, llama_gen, at)
    if ref in window or ref not in top or loom is None or loom == ref or loom not in top or loom in window:
        return None
    return top[ref] - top[loom]


def repeat_reference(a, P, rids, ask_loom, plain_repeat):
    """repeat_penalty against the reference (llama.cpp, or vLLM's repetition_penalty: the same divide / multiply) -> checks.
    The reference continues for as many tokens as keep the prompt and the completion inside llama.cpp's 64-token window,
    where both engines penalize the whole sequence. A model can be robust to 1.5, so the value steps up REPEAT_LADDER
    until the reference's text differs from its unpenalized text; Loom (ask_loom(value) -> text) must then match the
    reference token for token (the near-tie allowance: a divergence between two tokens outside the penalty window, ranked exactly by the
    reference's top log-probs, or any divergence whose penalized log-probs, one more request, are within NEAR_TIE) and differ from
    its own unpenalized text. When no value on the ladder changes the reference, the check is skipped, not failed; when the reference returns no tokens,
    it fails. All the reference's requests go out before any pending answer is read (one deferred fill round)."""
    n = PENALTY_WINDOW - len(rids)
    if n < 8:
        print(f"SKIP repeat_penalty greedy == reference: the prompt has {len(rids)} tokens (window {PENALTY_WINDOW})")
        return [("repeat_penalty changes a repetitive greedy completion", ask_loom(REPEAT_LADDER[0]) != plain_repeat)]
    probs = 20 if reference_identity(P.cfg) is None else 0   # the near-tie rule reads llama.cpp's lists only
    # every request goes out before any _pending is read: under LLAMA_DEFER one fill round answers the whole ladder
    pr, pgen, _ = llama_greedy(a.llama, rids, n, P, n_probs=0)
    answers = [(v,) + llama_greedy(a.llama, rids, n, P, n_probs=probs, repeat_penalty=v) for v in REPEAT_LADDER]
    if pr.get("_pending") or any(r.get("_pending") for _, r, _, _ in answers):
        print("SKIP repeat_penalty greedy == reference: the reference's answer is pending")
        return []
    if not pgen or not any(g for _, _, g, _ in answers):
        why = pr.get("error") or next((r.get("error") for _, r, _, _ in answers if r.get("error")), "") or ""
        return [(f"repeat_penalty greedy == reference (the reference returned no tokens: {why})", False)]
    for value, _, rgen, rcp in answers:
        if rgen and rgen != pgen:
            break
    else:
        print(f"SKIP repeat_penalty greedy == reference: no repeat_penalty in {REPEAT_LADDER} changes the reference's {n} tokens")
        return []
    repeat = ask_loom(value)
    at, _ = penalized_divergence(P, rids, repeat, rgen, [], 0.0, 0.0)
    gap = None if at == len(rgen) or reference_identity(P.cfg) is not None else unpenalized_tie(P, rids, repeat, rgen, rcp, at)
    if gap is None and at < len(rgen) and reference_identity(P.cfg) is None:   # a penalized token: ask llama.cpp's penalized log-probs
        gap, pending = penalized_tie(a, P, rids, repeat, rgen, at, value)
        if pending:
            print(f"SKIP repeat_penalty {value} greedy == reference: the penalized log-probs at token {at} are pending")
            return []
    if gap is not None and gap < NEAR_TIE:
        print(f"OK   repeat_penalty {value} greedy == reference for {at} tokens, then a near tie of the penalized log-probs "
              f"({gap:.2f} nats)")
        checks = []
    else:
        checks = [(f"repeat_penalty {value} greedy == reference ({at} of {len(rgen)} tokens"
                   + (f", gap {gap:.2f} nats" if gap is not None else "") + f"): loom {repeat[:80]!r}", at == len(rgen))]
    return checks + [(f"repeat_penalty {value} changes a repetitive greedy completion (as the reference's does)", repeat != plain_repeat)]


def penalized_first_token(a, P, ask, msgs, thinking):
    """The first-token distribution under presence + repeat penalties vs llama.cpp's post-sampling probabilities -> fails."""
    # Penalized first-token distribution: the prompt is the window (llama.cpp feeds the prompt to its penalty sampler).
    pdraw = dict(presence_penalty=1.5, repeat_penalty=1.3)
    pfirst = collections.Counter()
    for s in range(a.draws):
        t1 = P.ids(ask(max_tokens=1, temperature=1.0, top_p=1.0, top_k=0, seed=5000 + s, **pdraw))
        if t1:
            pfirst[t1[0]] += 1
    if pfirst:
        ids0 = P.ids(P.render_messages(msgs, None, thinking))
        body = dict(prompt=ids0, n_predict=1, n_probs=20, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0, frequency_penalty=0.0,
                    post_sampling_probs=True, cache_prompt=False, return_tokens=True, **pdraw)
        if reference_identity(P.cfg) is not None:
            print("SKIP penalized first-token distribution: the vLLM reference is greedy only")
            return 0
        r = llama_completion(a.llama, body, P)
        cp = r.get("completion_probabilities") or []
        if r.get("_pending"):   # deferred (LLAMA_DEFER): the re-run reads it from the cache
            print("SKIP penalized first-token distribution: llama.cpp's answer is pending")
            return 0
        if not cp:
            print(f"FAIL penalized first-token distribution: llama.cpp returned no probabilities ({r.get('error', '')})")
            return 1
        pprobs = {t["id"]: t["prob"] for t in cp[0]["top_probs"]}
        n = sum(pfirst.values())
        support = set(pprobs) | set(pfirst)
        tv = 0.5 * sum(abs(pprobs.get(t, 0.0) - pfirst[t] / n) for t in support)
        bound = 3 * math.sqrt(max(2, len([q for q in pprobs.values() if q > 0.01])) / n) / 2 + 0.05
        ok = tv <= bound
        print(("OK  " if ok else "FAIL"), f"penalized first-token distribution (presence 1.5, repeat 1.3): total variation {tv:.3f} "
              f"(bound {bound:.3f})")
        return 0 if ok else 1
    print("SKIP penalized first-token distribution: no draw produced a text token (a structural first token)")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pkg")
    ap.add_argument("url")
    ap.add_argument("--llama", default=None)
    ap.add_argument("--draws", type=int, default=200)
    a = ap.parse_args()
    P = Package(a.pkg)
    thinking = False if P.chat.get("thinking") == "toggle" else None
    extra = {"chat_template_kwargs": {"enable_thinking": False}} if thinking is False else {}
    msgs = [{"role": "user", "content": PROMPT}]

    def ask(max_tokens=16, **kw):
        r = requests.post(a.url + "/v1/chat/completions", timeout=600,
                          json={"model": P.model_id, "messages": msgs, "max_tokens": max_tokens, **extra, **kw}).json()
        if "error" in r:
            raise SystemExit(f"Loom error: {r['error']}")
        m = r["choices"][0]["message"]
        return (m.get("reasoning_content") or "") + (m.get("content") or "")

    fails = 0
    default_t = default_temperature(a.pkg)
    if default_t:
        # The package samples a request without sampling fields (the model's recommended defaults, e.g. temperature 1.0,
        # top_p 0.95, top_k 20 on the SDK 0.3.0 Qwen3.5-35B-A3B card): greedy is an explicit temperature 0.
        print(f"note: the package's default temperature is {default_t}: greedy = an explicit temperature 0")
        greedy = ask(temperature=0)
        checks = [("temperature 0 reproduces", ask(temperature=0) == greedy)]
    else:
        greedy = ask()
        checks = [("temperature 0 == greedy", ask(temperature=0) == greedy)]
    checks.append(("top_k 1 == greedy", ask(temperature=1.0, top_k=1, seed=7) == greedy))
    same = [ask(temperature=1.0, seed=1234) for _ in range(2)]
    checks.append(("same seed reproduces", same[0] == same[1]))
    varied = {ask(temperature=1.5, seed=s) for s in range(12)}
    # A prompt this model answers almost deterministically says nothing about seeds (Muse-Glimmer:
    # llama.cpp itself gave 2 distinct of 12): skip the check when llama.cpp's top token is near-certain.
    top_p1 = None
    if a.llama:
        ids0 = P.ids(P.render_messages(msgs, None, thinking))
        g0 = llama_greedy(a.llama, ids0, 1, P, n_probs=20)[0]
        top_p1 = max(math.exp(t["logprob"]) for t in g0["completion_probabilities"][0]["top_logprobs"])
    if len(varied) > 1 or top_p1 is None or top_p1 < 0.9:
        checks.append((f"different seeds vary ({len(varied)} distinct of 12)", len(varied) > 1))
    else:
        print(f"SKIP different seeds vary ({len(varied)} distinct of 12): llama.cpp's top first token has p={top_p1:.3f}")
    # 4. penalties and min_p
    penalties = has_penalties(a.pkg, a.url, P.model_id)
    if penalties:
        checks += penalty_checks(a, P, ask, msgs, extra, thinking, greedy)
    else:
        print("SKIP penalties and min_p: the package's controller predates them (loom-skills#1797)")
    for name, ok in checks:
        fails += not ok
        print(("OK  " if ok else "FAIL"), name)
    if a.llama and a.draws > 0:
        if penalties:
            fails += penalized_first_token(a, P, ask, msgs, thinking)
        first = collections.Counter()
        for s in range(a.draws):
            t1 = P.ids(ask(max_tokens=1, temperature=1.0, top_p=1.0, top_k=0, seed=1000 + s))
            if not t1:   # the first token is structural (a channel header stripped from the text)
                if s >= 4:
                    break
                continue
            first[t1[0]] += 1
        if not first:
            print("SKIP first-token distribution: the first generated token is a structural channel header (not in the text)")
            sys.exit(1 if fails else 0)
        g = g0 if top_p1 is not None else llama_greedy(a.llama, P.ids(P.render_messages(msgs, None, thinking)), 1, P, n_probs=20)[0]
        probs = {t["id"]: math.exp(t["logprob"]) for t in g["completion_probabilities"][0]["top_logprobs"]}
        support = set(probs) | set(first)
        tv = 0.5 * sum(abs(probs.get(t, 0.0) - first[t] / a.draws) for t in support)
        # Sampling noise alone gives TV ~ sqrt(k / N); allow 3x that plus a small numerical margin.
        bound = 3 * math.sqrt(max(2, len([p for p in probs.values() if p > 0.01])) / a.draws) / 2 + 0.05
        ok = tv <= bound
        fails += not ok
        top = sorted(support, key=lambda t: -probs.get(t, 0))[:5]
        print(("OK  " if ok else "FAIL"), f"first-token distribution: total variation {tv:.3f} (bound {bound:.3f}); "
              + ", ".join(f"{P.tok.id_to_token(t)!r} llama {probs.get(t, 0):.2f} loom {first[t] / a.draws:.2f}" for t in top))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
