"""Cancel-and-reuse probe (a check, not a gate): a long streamed reply is cancelled after ~TOKENS tokens, then a follow-up that
repeats the conversation (its prefix is in the server's prompt cache) must be answered and the server must stay healthy.

Reported failure (qsa_plan's unwritten tile-list entries, read by qsa_attend_tiles): the follow-up faulted the GPU and the model
went to failed. Each round: a greedy request that counts upward without end (thinking off where the template can switch it) is
streamed and the connection closed once ~TOKENS tokens arrived; the follow-up sends the same user turn, the received partial reply
as the assistant turn and "Continue." (max_tokens 64), then "Say OK." must answer too.

usage: cancel_reuse.py PKG LOOM_URL [--tokens 31000] [--rounds 2] [--out FILE]
Prints "PASS ..." or "FAIL ..."; exit status 1 on a failure.
"""
import argparse
import json
import sys
import time

import requests

from bench_common import Package

PROMPT = "Count upward from 1, one number per line, and never stop. Print only the numbers."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pkg")
    ap.add_argument("url")
    ap.add_argument("--tokens", type=int, default=31000, help="reply tokens before the cancel")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    P = Package(a.pkg)
    extra = {"temperature": 0}
    if P.chat.get("thinking") == "toggle":
        extra["chat_template_kwargs"] = {"enable_thinking": False}
    rounds, ok = [], True
    for k in range(a.rounds):
        t0 = time.time()
        user = f"{PROMPT} (run {k + 1})"
        text, n, err = "", 0, None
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
                    delta = ((d.get("choices") or [{}])[0].get("delta") or {}).get("content") or ""
                    text += delta
                    if len(text) // 64 != (len(text) - len(delta)) // 64:   # recount now and then (tokenizing every chunk is slow)
                        n = len(P.ids(text))
                        if n >= a.tokens:
                            break
                    if ((d.get("choices") or [{}])[0].get("finish_reason")):
                        break
                r.close()
                n = len(P.ids(text))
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
        rounds.append({"round": k + 1, "reply_tokens": n, "cancel_after_s": round(cancel_s, 1), "follow_up_status": follow,
                       "healthy": healthy, "error": err, "seconds": round(time.time() - t0, 1)})
        print(json.dumps(rounds[-1]), flush=True)
        if err or not healthy:
            ok = False
            break
        if n < a.tokens:
            print(f"note: the reply ended at {n} tokens, before {a.tokens}", flush=True)
    msg = (f"PASS {len(rounds)} rounds: cancelled at {[x['reply_tokens'] for x in rounds]} tokens, follow-up answered, server healthy" if ok else
           f"FAIL round {rounds[-1]['round']}: {rounds[-1]['error'] or 'server unhealthy'}")
    print(msg, flush=True)
    if a.out:
        json.dump({"pass": ok, "rounds": rounds, "detail": msg}, open(a.out, "w"), indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
