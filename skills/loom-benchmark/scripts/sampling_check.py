"""Sampling gate: temperature / top_p / top_k / seed behave as specified.

Checks, on one short prompt with thinking off when the template allows it:
  1. temperature 0 == a request without sampling fields (greedy), and top_k 1 == greedy;
  2. the same seed reproduces the same completion; different seeds vary;
  3. the empirical first-token distribution at temperature 1 (N draws, distinct seeds) matches
     llama.cpp's probabilities for the same prompt ids (total-variation distance), when --llama is given;
  4. penalties and min_p (loom-skills#1797): the rules are the sampling_check.py entry of skills/loom-benchmark/SKILL.md
     (`penalty_checks`, `penalty_behavior`, `penalty_probe`).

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
PENALTY_LADDER = ((1.5, 0.5), (1.5, 1.0), (2.0, 2.0))   # (presence, frequency); one weak, one asymmetric, one strong
# The bar for Loom's cut is llama.cpp's own range at these multiples of a setting's strength (repeat: of repeat - 1). Valid while
# the bugs the check targets move the strength by x0, x2 or x-1 or swap the two terms (all outside 0.75-1.25x) and numerics move
# a penalized logit by far less than 25 % of the penalty (sub-nat near ties against penalties of several nats).
STRENGTH_BAND = (0.75, 1.25)
DOUBLED = 2.0   # llama.cpp at 2x strength: at least one presence / frequency setting must put it outside the bar
PROBE_SETTINGS = (dict(presence_penalty=2.0, frequency_penalty=0.0), dict(presence_penalty=0.0, frequency_penalty=2.0))
# The penalty probe's prompts: two options, the first opening a line (the same token id as the start of the reply, so it is in
# the penalty window), the second after a space (another id, outside it); each pair in both orders, so the option the model
# prefers is the windowed one in one of them. llama.cpp picks the first prompt whose distribution it moves.
PROBE_PROMPTS = tuple(f"Pick one and answer with just its name in lowercase:\n{x} or {y}"
                      for pair in (("cherry", "banana"), ("blue", "green"), ("cat", "dog")) for x, y in (pair, pair[::-1]))
PROBE_DRAWS = 1000   # per setting and once unpenalized: the shift's standard error is about 0.1 nat where m is 0.2..0.8
PROBE_MARGIN = 0.25  # nats beyond 3 standard errors: the shift cancels the shared logits, so numerics move it far less
PROMPT = "Pick a random fruit: apple, banana, cherry or grape. Answer with just the fruit name in lowercase."
REPEAT_PROMPT = "Write the word apple twenty times, separated by spaces, and nothing else."
PENALTY_WINDOW = 64   # llama.cpp's penalty_last_n default
PENALTY_TOKENS = 48   # the presence / frequency comparison's completion length
# ... when the reply opens in a reasoning channel (`penalty_tokens`): Muse-Glimmer 1.0 restates the prompt there first, so
# llama.cpp's 48 tokens repeat "apple" 5 times and no setting is informative; at 128 every Glimmer 1.0 / 1.5 ladder setting
# that matters is informative and discriminating (2 / 2 on 1.0, all three on 1.5), measured with llama.cpp b1414.
PENALTY_TOKENS_REASONING = 128


def penalty_tokens(P, thinking):
    """The presence / frequency completion length: PENALTY_TOKENS, or PENALTY_TOKENS_REASONING when the reply starts in a
    reasoning channel (chat starts_in_reasoning with thinking on: the request's selection, else the template default)."""
    on = P.chat.get("thinking_default", True) if thinking is None else thinking
    return PENALTY_TOKENS_REASONING if P.chat.get("starts_in_reasoning") and on else PENALTY_TOKENS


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


def default_temperature(pkg):
    """The temperature the package uses when a request sets none: the served preset's options.sampling (model.json; env PRESET,
    else the first preset: loom-serve's request defaults), else the controller's (program/**/control.loom); 0.0 when greedy
    or not stated."""
    import glob
    import json
    import os
    import re
    try:
        presets = json.load(open(os.path.join(pkg, "model.json"), encoding="utf-8")).get("presets") or {}
    except (OSError, ValueError):
        presets = {}
    name = os.environ.get("PRESET") or next(iter(presets), None)
    t = (((presets.get(name) or {}).get("options") or {}).get("sampling") or {}).get("temperature")
    if t is not None:
        return float(t)
    for path in sorted(glob.glob(os.path.join(pkg, "program", "**", "control.loom"), recursive=True)):
        m = re.search(r"(?m)^\s*%temperature = scalar\.constant ([-+0-9.eE]+) : f32$", open(path, encoding="utf-8").read())
        if m:
            return float(m.group(1))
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
    n = penalty_tokens(P, thinking)

    def ask_repeat(**kw):
        r = requests.post(a.url + "/v1/chat/completions", timeout=600,
                          json={"model": P.model_id, "messages": rmsgs, "max_tokens": n, "temperature": 0, **extra, **kw}).json()
        if "error" in r:
            raise SystemExit(f"Loom error: {r['error']}")
        ch = r["choices"][0]
        return P.raw_from_chat(ch["message"], ch["finish_reason"] == "stop", thinking)   # the raw text, as llama.cpp's tokens decode
    plain_repeat = ask_repeat()

    def fixed():   # without a llama.cpp comparison (no reference, or vLLM's): the fixed 1.5 / 0.5 must change Loom's text, reproducibly
        pen_repeat = ask_repeat(**pen)
        return [("penalties change a repetitive greedy completion", pen_repeat != plain_repeat),
                ("penalized greedy reproduces", ask_repeat(**pen) == pen_repeat)]
    if not a.llama:   # no reference to compare: the penalty must act (some ladder value changes Loom's own text) and reproduce
        checks += fixed()
        changed = next((v for v in REPEAT_LADDER if ask_repeat(repeat_penalty=v) != plain_repeat), None)
        checks.append((f"repeat_penalty changes a repetitive greedy completion (ladder {REPEAT_LADDER})", changed is not None))
        if changed is not None:
            checks.append((f"repeat_penalty {changed} reproduces", ask_repeat(repeat_penalty=changed) == ask_repeat(repeat_penalty=changed)))
        return checks
    rids = P.ids(P.render_messages(rmsgs, None, thinking))
    checks += repeat_reference(a, P, rids, ask_repeat, plain_repeat)
    if reference_identity(P.cfg) is not None:   # vLLM counts only generated tokens for presence / frequency: the shim refuses them
        print("SKIP penalties cut repetition as the reference's do: the vLLM reference has no llama.cpp presence / frequency penalties")
        return checks + fixed()
    checks += penalty_reference(a, P, rids, ask_repeat, plain_repeat, n)
    return checks


def repetition(P, text, n):
    """The count of the most repeated token among the first n tokens of `text` (re-encoded: both engines' text is counted
    by the same tokenizer)."""
    ids = P.ids(text)[:n] if text else []
    return max(collections.Counter(ids).values(), default=0)


def scaled(setting, k):
    """A penalty setting at k times its strength (presence and frequency times k; repeat_penalty 1 + k * (repeat - 1))."""
    return {f: round(1 + k * (v - 1) if f == "repeat_penalty" else k * v, 4) for f, v in setting.items()}


def label_of(setting):
    return ", ".join(f"{f.replace('_penalty', '')} {v}" for f, v in setting.items())


def penalty_behavior(url, P, rids, ask_loom, plain_loom, settings, n, probs, ref="llama.cpp"):
    """Do Loom's penalties cut repetition about as much as the reference's do? For each setting, the cut is the drop in the
    count of the most repeated token (`repetition`, first n tokens of the repetitive greedy completion) from the engine's own
    unpenalized text to its penalized text. The reference is also asked at STRENGTH_BAND times each setting's strength and at
    DOUBLED times it; Loom's cut passes when it lies inside the range of the reference's cuts across STRENGTH_BAND, widened by
    one token (a near tie flips one position). -> (checks, informative settings, discriminating settings), or None while the
    reference's answer is pending. Informative: the reference's weakest cut is 2 tokens or more (a dropped or sign-flipped
    penalty, cut 0 or less, falls outside the bar). Discriminating: the reference's cut at DOUBLED times the strength falls
    outside the bar (doubled penalties fail there). `ask_loom(**setting)` -> Loom's raw text; the central requests are the
    ones earlier gates cached (n_probs `probs`). All of the reference's requests go out before any pending answer is read
    (one deferred fill round)."""
    pr, pgen, _ = llama_greedy(url, rids, n, P, n_probs=0)
    asked = [[llama_greedy(url, rids, n, P, n_probs=probs if k == 1 else 0, **scaled(s, k))
              for k in (1,) + STRENGTH_BAND + (DOUBLED,)] for s in settings]
    if pr.get("_pending") or any(r.get("_pending") for row in asked for r, _, _ in row):
        return None
    if not pgen or not all(g for row in asked for _, g, _ in row):
        why = pr.get("error") or next((r.get("error") for row in asked for r, _, _ in row if r.get("error")), "") or ""
        return [(f"penalties cut repetition ({ref} returned no tokens: {why})", False)], [], []

    def text(gen):
        return P.tok.decode(list(gen), skip_special_tokens=True)
    ref0, loom0 = repetition(P, text(pgen), n), repetition(P, plain_loom, n)
    checks, informative, discriminating = [], [], []
    for s, row in zip(settings, asked):
        cuts = [ref0 - repetition(P, text(g), n) for _, g, _ in row]
        cuts, doubled = cuts[:-1], cuts[-1]
        lo, hi = min(cuts) - 1, max(cuts) + 1
        r = repetition(P, ask_loom(**s), n)
        cut = loom0 - r
        if min(cuts) >= 2:
            informative.append(s)
        if not lo <= doubled <= hi:
            discriminating.append(s)
        checks.append((f"penalties cut repetition at {label_of(s)} as {ref}'s do: cut {cut} vs {ref} range {min(cuts)}..{max(cuts)} "
                       f"(the most repeated token in {n} tokens: Loom {loom0} -> {r}, {ref} {ref0} -> {ref0 - cuts[0]}; {ref}'s range at "
                       f"{STRENGTH_BAND[0]}-{STRENGTH_BAND[1]}x strength, bar {lo}..{hi}; at {DOUBLED}x it cuts {doubled})", lo <= cut <= hi))
    return checks, informative, discriminating


def penalty_reference(a, P, rids, ask_loom, plain_repeat, n=PENALTY_TOKENS):
    """presence / frequency against llama.cpp -> checks: `penalty_behavior` at each PENALTY_LADDER setting; at least one setting
    informative and one discriminating (otherwise the check cannot tell a working penalty from a dropped or a doubled one: a
    failure); Loom's penalized greedy text reproduces at each setting (a penalty history that leaks from one request into
    the next changes it)."""
    settings = [dict(presence_penalty=p, frequency_penalty=f) for p, f in PENALTY_LADDER]
    out = penalty_behavior(a.llama, P, rids, ask_loom, plain_repeat, settings, n, 20)
    if out is None:   # deferred (LLAMA_DEFER): the re-run compares from the cache
        print("SKIP penalties cut repetition: llama.cpp's answer is pending")
        return []
    checks, informative, discriminating = out
    if not informative:
        checks.append((f"penalties cut repetition: no setting of {PENALTY_LADDER} cuts llama.cpp's repetition by 2 tokens or more at "
                       f"{STRENGTH_BAND[0]}x strength (cannot tell a working penalty from none)", False))
    if not discriminating:
        checks.append((f"penalties cut repetition: at no setting of {PENALTY_LADDER} does llama.cpp's cut at {DOUBLED}x strength leave "
                       f"the bar (cannot tell a working penalty from a doubled one)", False))
    same = sum(ask_loom(**s) == ask_loom(**s) for s in settings)
    return checks + [(f"penalized greedy reproduces ({same} of {len(settings)} settings)", same == len(settings))]


def repeat_reference(a, P, rids, ask_loom, plain_repeat):
    """repeat_penalty against the reference (llama.cpp, or vLLM's repetition_penalty: the same divide / multiply) -> checks:
    `penalty_behavior` at each REPEAT_LADDER value, inside llama.cpp's 64-token window (the reference continues for as many
    tokens as keep the prompt and the completion inside it, where both engines penalize the whole sequence). A model robust
    to every value (no informative one) still has its cuts checked, but its silence is not a failure."""
    n = PENALTY_WINDOW - len(rids)
    if n < 8:
        print(f"SKIP repeat_penalty cuts repetition: the prompt has {len(rids)} tokens (window {PENALTY_WINDOW})")
        return [("repeat_penalty changes a repetitive greedy completion", ask_loom(repeat_penalty=REPEAT_LADDER[0]) != plain_repeat)]
    probs = 20 if reference_identity(P.cfg) is None else 0   # the requests earlier gates cached
    out = penalty_behavior(a.llama, P, rids, ask_loom, plain_repeat, [dict(repeat_penalty=v) for v in REPEAT_LADDER], n, probs,
                           ref="reference")
    if out is None:
        print("SKIP repeat_penalty cuts repetition: the reference's answer is pending")
        return []
    checks, informative, discriminating = out
    if not informative:
        print(f"note: no repeat_penalty in {REPEAT_LADDER} cuts the reference's repetition by 2 tokens or more: a dropped "
              f"repeat_penalty cannot be told from a working one on this model")
    if not discriminating:
        print(f"note: at no repeat_penalty in {REPEAT_LADDER} does the reference's cut at {DOUBLED}x strength leave the bar: a "
              f"doubled repeat_penalty cannot be told from a working one on this model")
    return [(name.replace("penalties cut", "repeat_penalty cuts").replace("'s do:", "'s does:"), ok) for name, ok in checks]


def first_token_body(ids, **pen):
    """llama.cpp's post-sampling probabilities of the first token at temperature 1 with every truncation off."""
    return dict(dict(prompt=list(ids), n_predict=1, n_probs=20, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0, repeat_penalty=1.0,
                     presence_penalty=0.0, frequency_penalty=0.0, post_sampling_probs=True, cache_prompt=False, return_tokens=True),
                **pen)


def next_token_probs(a, P, ids, **pen):
    """The reference's top-20 next-token probabilities at temperature 1 after `ids` -> {id: p}; {} when it returned none, None
    while its answer is pending. A vLLM reference answers greedy requests only: its unpenalized log-probabilities."""
    vllm = reference_identity(P.cfg) is not None
    r = llama_greedy(a.llama, list(ids), 1, P, n_probs=20, **pen)[0] if vllm else llama_completion(a.llama, first_token_body(ids, **pen), P)
    if r.get("_pending"):
        return None
    cp = (r.get("completion_probabilities") or [{}])[0]
    return {t["id"]: math.exp(t["logprob"]) for t in cp.get("top_logprobs") or []} if vllm else {t["id"]: t["prob"] for t in cp.get("top_probs") or []}


HEADER_P = 0.99   # llama.cpp's probability of a declared header's first token for it to count as structural


def declared_header(P):
    """The text a format that always reasons (chat thinking "always") generates before its reasoning's first text token,
    which the reply's parse strips: its reasoning opener (chat think_open) less the part the generation prompt already
    holds. Muse-Glimmer: " to=self<|message|>" (think_open = generation prompt + it); gpt-oss: "<|channel|>analysis<|message|>".
    "" for every other format, and where the generation prompt already ends with the opener ("<think>")."""
    c = P.chat
    gp, opener = c.get("generation_prompt") or "", c.get("think_open") or ""
    if c.get("thinking") != "always" or not opener or gp.endswith(opener):
        return ""
    return opener[len(gp):] if gp and opener.startswith(gp) else opener


def reply_headers(a, P, prompts):
    """The structural header after each rendered prompt -> [header ids] (one list per prompt), or None while llama.cpp's
    answer is pending. A header is used only when the package declares it (`declared_header`) and llama.cpp confirms it
    on that prompt: each header token is llama.cpp's top next token after the prompt and the header so far, the first at
    p >= HEADER_P. Otherwise [] (the reply's first generated token must be a text token, or the first-token checks fail).
    The first-token checks then compare the token after the header: llama.cpp is given prompt + header, Loom generates
    the header itself (both engines' penalty windows hold the same tokens: llama.cpp feeds the prompt to its penalty
    sampler)."""
    text = declared_header(P)
    if not text:
        return [[] for _ in prompts]
    h = P.ids(text)
    answers = [[next_token_probs(a, P, list(ids) + h[:k]) for k in range(len(h))] for ids in prompts]
    if any(r is None for row in answers for r in row):
        return None
    out = []
    for i, row in enumerate(answers):
        ok = bool(h)
        for k, r in enumerate(row):
            top = max(r, key=r.get) if r else None
            if top != h[k] or (k == 0 and r[top] < HEADER_P):
                ok = False
                print(f"note: the declared reply header {text!r} is not llama.cpp's continuation of prompt {i} at its token {k} "
                      f"(top {top}, p {r.get(top, 0.0):.3f}): its first generated token must be text")
                break
        out.append(h if ok else [])
    return out


def header_leave(a, P, ids, header, **pen):
    """llama.cpp's probability that a reply to prompt `ids` leaves the header path (another channel) under penalties `pen`:
    1 - the product of each header token's probability after the prompt and the header so far (post-sampling, temperature
    1). 0 without a header; None while llama.cpp's answer is pending; nan when it returned no probabilities for a step (every
    comparison with it is false, so the check that uses it fails)."""
    if not header:
        return 0.0
    answers = [next_token_probs(a, P, list(ids) + list(header[:k]), **pen) for k in range(len(header))]
    if any(r is None for r in answers):   # every step is asked before any answer is read (one deferred round)
        return None
    q = 1.0
    for k, r in enumerate(answers):
        q *= r.get(header[k], 0.0) if r else math.nan
    return 1.0 - q


LEAVE = -1   # a Loom draw with no text token (after a header: a reply in another channel)


def first_token_check(name, first, draws, seed0, ref, q, **pen):
    """Loom's first generated text token at temperature 1 vs llama.cpp's probabilities -> (ok, report). `first(seed, **pen)`
    -> token id or None (no text token: LEAVE); `ref`: llama.cpp's probabilities of the token (after the header, conditioned
    on it); `q`: llama.cpp's probability of leaving the header path (0 without one). The two distributions are compared
    whole, LEAVE included (total variation within `tv_bound`): a Loom with no text token, or one that leaves the header path
    more or less often than llama.cpp, fails. No text token in any draw fails whatever `q` is (nothing was compared), and at
    once after five draws when llama.cpp leaves under half the time."""
    got = collections.Counter()
    n = 0
    for k in range(draws):
        t = first(seed0 + k, **pen)
        got[LEAVE if t is None else t] += 1
        n += 1
        if n == 5 and got[LEAVE] == n and q < 0.5:
            return False, f"{name}: no text token in the first {n} Loom draws (llama.cpp leaves the header path at {q:.3f})"
    if got[LEAVE] == n:
        return False, f"{name}: no text token in any of {n} Loom draws (llama.cpp leaves the header path at {q:.3f})"
    want = {t: v * (1 - q) for t, v in ref.items()}
    want[LEAVE] = want.get(LEAVE, 0.0) + q
    tv = total_variation(want, {t: c / n for t, c in got.items()})
    bound = tv_bound(want, n)
    top = sorted(set(want) | set(got), key=lambda t: -want.get(t, 0))[:5]
    return tv <= bound, (f"{name}: total variation {tv:.3f} (bound {bound:.3f}, {n} draws, {got[LEAVE]} with no text token vs "
                         f"llama.cpp {q:.3f}); " + ", ".join(f"{t} llama {want.get(t, 0):.2f} loom {got[t] / n:.2f}" for t in top))


def leave_ok(k, n, q):
    """Loom's count k of draws with no text token (out of n) within 3 binomial standard errors of llama.cpp's rate q (at
    least the error of one draw in n)."""
    return abs(k / n - q) <= 3 * math.sqrt(max(q * (1 - q), 1 / n) / n)


def first_text_id(P, message, header):
    """Loom's first generated text token in a chat reply of len(header) + 1 tokens -> id, or None (LEAVE). After a header it is
    the reasoning channel's only token. None: the reply left for another channel (Muse-Glimmer's " to=user"), or the reasoning
    holds more than one token or answer text comes with it (Loom generated only part of the header, or none of it)."""
    ids = P.ids((message.get("reasoning_content") or "") + ("" if header else message.get("content") or ""))
    return ids[0] if ids and (not header or (len(ids) == 1 and not message.get("content"))) else None


def tv_bound(probs, n):
    """Sampling noise alone gives a total variation of about sqrt(k / n) (k: tokens above 1 %); 1.5x that plus a margin."""
    return 3 * math.sqrt(max(2, len([q for q in probs.values() if q > 0.01])) / n) / 2 + 0.05


def total_variation(p, q):
    return 0.5 * sum(abs(p.get(t, 0.0) - q.get(t, 0.0)) for t in set(p) | set(q))


def logit(m):
    return math.log(m / (1 - m))


def logit_se(m, n):
    """The standard error of logit(m) estimated from n draws."""
    return math.sqrt(1 / (n * m * (1 - m)))


def probe_usable(m0, shift, draws, z=3.0):
    """Whether a probe with the reference's unpenalized window mass m0 (0.1..0.9) and shift tells a dropped and a doubled
    penalty from a working one, from `draws` draws each way. A dropped penalty's statistic is about 0, a doubled one's about
    2 x shift at the window mass m2 it leaves (exact for presence, and for frequency when the window's likely tokens are
    each seen once, as these prompts' answer word is; less when they repeat). Each must lie beyond the bar Loom would get
    there plus z of its own standard errors, so it passes in under 1 % of runs, not just half the time (0.1-0.2 % at the
    acceptance boundary, up to about 1 % with a 0.3-nat numerics offset in the unpenalized logit; a sign-flipped one lies
    further out still). m2 must satisfy draws * m2 * (1 - m2) >= 10, where the standard error of a logit is still sound."""
    if not 0.1 <= m0 <= 0.9 or shift <= 0:
        return False
    m2 = 1 / (1 + math.exp(2 * shift - logit(m0)))   # the window's mass under a doubled penalty
    if draws * m2 * (1 - m2) < 10:
        return False

    def clear(m):   # the bar at masses (m0, m) plus z standard errors of the statistic there
        s = math.hypot(logit_se(m0, draws), logit_se(m, draws))
        return 3 * s + PROBE_MARGIN + z * s
    return shift > max(clear(m0), clear(m2))


def penalty_probe(a, P, probes, ask_first, draws, leave=None):
    """Presence and frequency each shift the first-token distribution as llama.cpp's do -> checks, or None while llama.cpp's
    answer is pending. Presence is a constant of at most 2 nats, which moves a repetitive completion only where its margin
    is under 2 nats, so this probe uses prompts whose likely first answer token is in the penalty window (`probes`:
    rendered prompt ids). The statistic is the shift of the log-odds of the window's tokens (their total probability m)
    from the unpenalized to the penalized first token: logit(m0) - logit(m1), the penalty itself for tokens seen once. It
    does not depend on where the unpenalized distribution starts (the first-token distribution check covers that). For
    each PROBE_SETTINGS setting, the first probe where `probe_usable` accepts llama.cpp's unpenalized mass and shift is
    used. Loom's shift (`draws` first tokens each way, `ask_first(probe index, seed, **setting)` -> token id or None) must
    be within the bar of llama.cpp's: 3 standard errors of Loom's estimate plus PROBE_MARGIN. The unpenalized and
    penalized draws use the same seeds; the bar treats them as independent. They are typically positively correlated, so
    the bar overstates the noise of the difference: fewer false failures of a correct engine, a little less power. No
    usable probe, or no Loom draw with a text token: a failure (the check cannot tell a working penalty from none). A
    reasoning-first format's probes end in their structural header (`reply_headers`); `leave(i, **setting)`: llama.cpp's
    probability of leaving it (`header_leave`), and Loom's draws with no text token must match it (`leave_ok`) in each
    arm. Without `leave`, 0 (every draw must yield a text token, within one draw's error)."""
    bodies = [[first_token_body(ids)] + [first_token_body(ids, **s) for s in PROBE_SETTINGS] for ids in probes]
    answers = [[llama_completion(a.llama, b, P) for b in row] for row in bodies]   # all requests before any answer is read
    qs = [[leave(i, **s) if leave else 0.0 for s in ({},) + PROBE_SETTINGS] for i in range(len(probes))]
    if any(r.get("_pending") for row in answers for r in row) or any(q is None for row in qs for q in row):
        return None

    def probs(r):
        cp = r.get("completion_probabilities") or []
        return {t["id"]: t["prob"] for t in cp[0]["top_probs"]} if cp else None

    def mass(dist, i):   # the probability of the tokens in probe i's penalty window
        window = set(list(probes[i])[-PENALTY_WINDOW:])
        return sum(q for t, q in dist.items() if t in window)

    se = logit_se
    tables = [[probs(r) for r in row] for row in answers]
    checks, unpen = [], {}

    def draw(i, **pen):   # Loom's share of window tokens among its text first tokens on probe i (smoothed), their count
        got = [t for t in (ask_first(i, 7000 + k, **pen) for k in range(draws)) if t is not None]
        window = set(list(probes[i])[-PENALTY_WINDOW:])
        return (sum(t in window for t in got) + 0.5) / (len(got) + 1), len(got)
    for j, s in enumerate(PROBE_SETTINGS):
        label = label_of(s)
        pick = None
        for i, t in enumerate(tables):
            if not (t[0] and t[j + 1]) or not 0.1 <= mass(t[0], i) <= 0.9 or not 0.01 <= mass(t[j + 1], i) <= 0.99:
                continue
            m0, shift = mass(t[0], i), logit(mass(t[0], i)) - logit(mass(t[j + 1], i))
            if probe_usable(m0, shift, draws):
                pick, ref = i, shift
                break
        if pick is None:
            checks.append((f"penalty first-token probe at {label}: no probe prompt where a dropped and a doubled penalty "
                           f"fall clear of the bar (cannot tell a working penalty from none)", False))
            continue
        if pick not in unpen:
            unpen[pick] = draw(pick)
        (l0, n0), (l1, n1) = unpen[pick], draw(pick, **s)
        q0, q1 = qs[pick][0], qs[pick][j + 1]
        if not (n0 and n1) or not (leave_ok(draws - n0, draws, q0) and leave_ok(draws - n1, draws, q1)):
            checks.append((f"penalty first-token probe at {label}: Loom draws with no text token {draws - n0} unpenalized, "
                           f"{draws - n1} penalized of {draws} each (llama.cpp leaves the header path at {q0:.3f} / {q1:.3f})", False))
            continue
        shift, bar = logit(l0) - logit(l1), 3 * math.hypot(se(l0, n0), se(l1, n1)) + PROBE_MARGIN
        checks.append((f"penalty first-token probe at {label}: shift {shift:.2f} vs llama.cpp {ref:.2f} nats (bar {bar:.2f}; the "
                       f"window tokens' probability: Loom {l0:.2f} -> {l1:.2f} in {n0} + {n1} draws, llama.cpp "
                       f"{mass(tables[pick][0], pick):.2f} -> {mass(tables[pick][j + 1], pick):.2f}; probe {pick})", abs(shift - ref) <= bar))
    return checks


def penalized_first_token(a, P, first, ids0, header=()):
    """The first-token distribution under presence + repeat penalties vs llama.cpp's post-sampling probabilities -> fails.
    `first(seed, **penalties)` -> Loom's first generated text token or None; `ids0`: the prompt ids, `header`: the reply
    header after them (`reply_headers`); compared by `first_token_check`."""
    # Penalized first-token distribution: the prompt is the window (llama.cpp feeds the prompt to its penalty sampler).
    pdraw = dict(presence_penalty=1.5, repeat_penalty=1.3)
    if reference_identity(P.cfg) is not None:
        print("SKIP penalized first-token distribution: the vLLM reference is greedy only")
        return 0
    body = dict(prompt=list(ids0) + list(header), n_predict=1, n_probs=20, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0,
                frequency_penalty=0.0, post_sampling_probs=True, cache_prompt=False, return_tokens=True, **pdraw)
    r = llama_completion(a.llama, body, P)
    q = header_leave(a, P, ids0, header, **pdraw)
    if r.get("_pending") or q is None:   # deferred (LLAMA_DEFER): the re-run reads it from the cache
        print("SKIP penalized first-token distribution: llama.cpp's answer is pending")
        return 0
    cp = r.get("completion_probabilities") or []
    if not cp:
        print(f"FAIL penalized first-token distribution: llama.cpp returned no probabilities ({r.get('error', '')})")
        return 1
    ok, report = first_token_check("penalized first-token distribution (presence 1.5, repeat 1.3)", first, a.draws, 5000,
                                   {t["id"]: t["prob"] for t in cp[0]["top_probs"]}, q, **pdraw)
    print(("OK  " if ok else "FAIL"), report)
    return 0 if ok else 1


def first_token_gates(a, P, msgs, thinking, first, penalties, g0=None):
    """The first-token checks (distribution, penalized distribution, penalty probe) -> failures. `first(messages, header,
    seed, **penalties)` -> Loom's first generated text token or None; g0: llama.cpp's cached greedy answer on `msgs`."""
    fails = 0
    probes = [[{"role": "user", "content": t}] for t in PROBE_PROMPTS]
    ids0 = P.ids(P.render_messages(msgs, None, thinking))
    pids = [P.ids(P.render_messages(m, None, thinking)) for m in probes]
    heads = reply_headers(a, P, [ids0] + pids)   # a format that always reasons: the token after its structural header
    if heads is None:
        print("SKIP first-token checks: llama.cpp's answer is pending")
        return fails
    h0, heads = heads[0], heads[1:]
    if h0:
        print(f"note: the first-token checks compare the token after the reply header {P.tok.decode(h0)!r} (llama.cpp "
              f"is given it in the prompt, Loom generates it)")
    if penalties:
        fails += penalized_first_token(a, P, lambda seed, **pen: first(msgs, h0, seed, **pen), ids0, h0)
    if penalties and reference_identity(P.cfg) is None:
        out = penalty_probe(a, P, [ids + h for ids, h in zip(pids, heads)],
                            lambda i, seed, **pen: first(probes[i], heads[i], seed, **pen), PROBE_DRAWS,
                            lambda i, **pen: header_leave(a, P, pids[i], heads[i], **pen))
        if out is None:
            print("SKIP penalty first-token probe: llama.cpp's answer is pending")
        for name, ok in out or []:
            fails += not ok
            print(("OK  " if ok else "FAIL"), name)
    g = g0 if g0 is not None and not h0 else llama_greedy(a.llama, ids0 + h0, 1, P, n_probs=20)[0]
    q0 = header_leave(a, P, ids0, h0)
    if g.get("_pending") or q0 is None:
        print("SKIP first-token distribution: llama.cpp's answer is pending")
        return fails
    ok, report = first_token_check("first-token distribution", lambda seed: first(msgs, h0, seed), a.draws, 1000,
                                   {t["id"]: math.exp(t["logprob"]) for t in g["completion_probabilities"][0]["top_logprobs"]}, q0)
    print(("OK  " if ok else "FAIL"), report)
    return fails + (not ok)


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

    def reply(messages, **kw):
        r = requests.post(a.url + "/v1/chat/completions", timeout=600,
                          json={"model": P.model_id, "messages": messages, **extra, **kw}).json()
        if "error" in r:
            raise SystemExit(f"Loom error: {r['error']}")
        return r["choices"][0]["message"]

    def ask(max_tokens=16, **kw):
        m = reply(msgs, max_tokens=max_tokens, **kw)
        return (m.get("reasoning_content") or "") + (m.get("content") or "")

    def first(messages, header, seed, **pen):   # Loom's first generated text token at temperature 1, truncation off
        m = reply(messages, max_tokens=1 + len(header), temperature=1.0, top_p=1.0, top_k=0, seed=seed, **pen)
        return first_text_id(P, m, header)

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
        fails += first_token_gates(a, P, msgs, thinking, first, penalties, g0 if top_p1 is not None else None)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
