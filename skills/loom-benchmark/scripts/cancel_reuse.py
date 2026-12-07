"""Cancel-and-reuse probe (a check, not a gate): a long streamed reply is cancelled after ~TOKENS tokens, then a follow-up that
repeats the conversation (its prefix is in the server's prompt cache) must be answered and the server must stay healthy.

Reported failure (qsa_plan's unwritten tile-list entries, read by qsa_attend_tiles): the follow-up faulted the GPU and the model
went to failed. Each round: a greedy request (thinking off where the template can switch it) whose user turn is a numbered list of
about TOKENS - 2000 tokens (--filler; 0: none) and asks to continue it without end is streamed and the connection closed once the
conversation holds ~TOKENS tokens (prompt plus reply, reasoning included); the follow-up sends the same user turn, the received
partial reply as the assistant turn and "Continue." (max_tokens 64), then "Say OK." must answer too. A model rarely writes 31k
tokens on request (one stopped at 3,892), hence the filler.

usage: cancel_reuse.py PKG LOOM_URL [--tokens 31000] [--filler 29000] [--rounds 3] [--out FILE]
Prints "PASS ...", "FAIL ..." (exit 1) or "INCONCLUSIVE ..." (exit 2: a reply ended before the cancel point, so nothing was tested).
"""
import argparse
import json
import sys
import time

import requests

from bench_common import Package

PROMPT = "Continue this list from where it stops, one numbered line at a time, and never stop. Print only the lines."
LINE = "{}. The quick brown fox jumps over the lazy dog near the river bank."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pkg")
    ap.add_argument("url")
    ap.add_argument("--tokens", type=int, default=31000, help="conversation tokens (prompt plus reply) at the cancel")
    ap.add_argument("--filler", type=int, default=None, help="user-turn list tokens (default: TOKENS - 2000)")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    P = Package(a.pkg)
    extra = {"temperature": 0}
    if P.chat.get("thinking") == "toggle":
        extra["chat_template_kwargs"] = {"enable_thinking": False}
    filler = max(0, a.tokens - 2000) if a.filler is None else a.filler
    lines, i = [], 0
    while filler and len(P.ids("\n".join(lines))) < filler:   # grow in blocks (tokenizing per line is slow)
        lines += [LINE.format(j) for j in range(i + 1, i + 201)]
        i += 200
    while filler and len(lines) > 20 and len(P.ids("\n".join(lines))) > filler:   # back to the target (a block is ~3k tokens)
        lines = lines[:-20]
    rounds, ok, short = [], True, False
    for k in range(a.rounds):
        t0 = time.time()
        user = "\n".join(lines[:len(lines) - 37 * k] + [f"{PROMPT} (run {k + 1})"])   # each round a different prompt length
        base = len(P.ids(user))
        text, think, n, err = "", "", 0, None
        try:
            r = requests.post(a.url + "/v1/chat/completions", stream=True, timeout=(30, 600), json={
                "model": P.model_id, "messages": [{"role": "user", "content": user}], "max_tokens": a.tokens + 4096,
                "stream": True, **extra})
            if r.status_code != 200:
                err = f"first request HTTP {r.status_code}: {r.text[:200]}"
            else:
                for line in r.iter_lines():
                    if not line.startswith(b"data: ") or line == b"data: [DONE]":
                        continue
                    d = json.loads(line[6:])
                    dd = (d.get("choices") or [{}])[0].get("delta") or {}
                    delta = dd.get("content") or ""
                    rdelta = dd.get("reasoning_content") or dd.get("reasoning") or ""
                    text += delta
                    think += rdelta
                    m = len(text) + len(think)
                    if m // 64 != (m - len(delta) - len(rdelta)) // 64:   # recount now and then (tokenizing every chunk is slow)
                        n = base + len(P.ids(think + text))
                        if n >= a.tokens:
                            break
                    if ((d.get("choices") or [{}])[0].get("finish_reason")):
                        break
                r.close()
                n = base + len(P.ids(think + text))
        except Exception as e:
            err = f"first request: {str(e)[:200]}"
        cancel_s = time.time() - t0
        follow = None
        if err is None:
            time.sleep(2)   # the server drops the cancelled request
            try:
                f = requests.post(a.url + "/v1/chat/completions", timeout=1800, json={
                    "model": P.model_id, "max_tokens": 64, **extra,
                    "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": text},
                                 {"role": "user", "content": "Continue."}]})
                follow = f.status_code
                if f.status_code != 200 or not (f.json()["choices"][0]["message"].get("content") or "").strip():
                    err = f"follow-up HTTP {f.status_code}: {f.text[:200]}"
            except Exception as e:
                err = f"follow-up: {str(e)[:200]}"
        try:
            h = requests.post(a.url + "/v1/chat/completions", timeout=300, json={
                "model": P.model_id, "max_tokens": 8, **extra, "messages": [{"role": "user", "content": "Say OK."}]})
            healthy = h.status_code == 200
        except Exception as e:
            healthy = False
            err = err or f"health: {str(e)[:200]}"
        rounds.append({"round": k + 1, "prompt_tokens": base, "tokens_at_cancel": n, "cancel_after_s": round(cancel_s, 1), "follow_up_status": follow,
                       "healthy": healthy, "error": err, "seconds": round(time.time() - t0, 1)})
        print(json.dumps(rounds[-1]), flush=True)
        if err or not healthy:
            ok = False
            break
        if n < a.tokens:
            short = True
            print(f"note: the reply ended with {n} tokens in the conversation, before {a.tokens}", flush=True)
    at = [x["tokens_at_cancel"] for x in rounds]
    if not ok:
        msg = f"FAIL round {rounds[-1]['round']}: {rounds[-1]['error'] or 'server unhealthy'}"
    elif short:
        msg = f"INCONCLUSIVE {len(rounds)} rounds: a reply ended before the cancel point ({at} tokens, wanted {a.tokens})"
    else:
        msg = f"PASS {len(rounds)} rounds: cancelled at {at} tokens, follow-up answered, server healthy"
    print(msg, flush=True)
    if a.out:
        json.dump({"pass": ok and not short, "inconclusive": ok and short, "rounds": rounds, "detail": msg}, open(a.out, "w"), indent=1)
    sys.exit(1 if not ok else 2 if short else 0)


if __name__ == "__main__":
    main()
