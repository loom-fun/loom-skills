"""Repeat determinism of greedy decoding on long prompts across fresh servers (devlab_perf.sh step coldrepeat:V[:N]).

  run URL --model ID --log FILE.jsonl [--max-tokens 160]
      on a freshly started loom-serve, three greedy requests, each appended to FILE as one JSON line:
        cold:  "Summarize ..." + doc(16000)          (~16k tokens, nothing cached)
        prime: "Describe ..." + doc(8000)            (~8k tokens; leaves a 4096-token prefix checkpoint)
        warm:  "Describe ..." + doc(16000)           (resumes that checkpoint, over pages the cold request left)
  check FILE.jsonl
      per kind, the texts of every run (one run per fresh server) must be identical: prints one line per kind and
      DETERMINISM PASS / FAIL; exit 1 on FAIL or on fewer than 2 runs.

A run-to-run difference on the cold request is a race or uninitialized read in the prefill path (a QSA union that lost
mask bits, qsa.sync.global_barrier, gave 4 different texts in 4 fresh-server runs on Strix Halo); one on the warm request
only points at the prefix-checkpoint resume path. A prefix-cache hit may legitimately round differently from a full
prefill, so warm texts are compared with warm texts only.
"""
import argparse
import hashlib
import json
import sys

KINDS = (("cold", "Summarize this documentation in one sentence, then list its three main topics.", 16000),
         ("prime", "Describe the structure of this documentation briefly.", 8000),
         ("warm", "Describe the structure of this documentation briefly.", 16000))


def run(a):
    import requests
    from bench_common import doc
    with open(a.log, "a") as f:
        for kind, text, n in KINDS:
            r = requests.post(a.url + "/v1/chat/completions", timeout=1800, json={
                "model": a.model, "messages": [{"role": "user", "content": f"{text}\n\n" + doc(n)}],
                "max_tokens": a.max_tokens, "temperature": 0}).json()
            m, u = r["choices"][0]["message"], r.get("usage") or {}
            out = (m.get("reasoning_content") or "") + "\x00" + (m.get("content") or "")
            rec = {"kind": kind, "prompt_tokens": u.get("prompt_tokens"),
                   "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                   "sha": hashlib.sha256(out.encode()).hexdigest()[:16], "text": out}
            f.write(json.dumps(rec) + "\n")
            print(kind, rec["prompt_tokens"], rec["cached"], rec["sha"], flush=True)


def check(path):
    """{kind: [sha, ...]} of FILE in run order; the verdict line; True when every kind has one text over >= 2 runs."""
    runs = {}
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            runs.setdefault(r["kind"], []).append(r["sha"])
    ok = bool(runs) and all(len(v) >= 2 and len(set(v)) == 1 for v in runs.values())
    lines = [f"{k}: {len(v)} runs, {len(set(v))} distinct texts" for k, v in runs.items()]
    return ok, lines + [f"DETERMINISM {'PASS' if ok else 'FAIL'} ({'; '.join(lines)})"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("url")
    r.add_argument("--model", required=True)
    r.add_argument("--log", required=True)
    r.add_argument("--max-tokens", type=int, default=160)
    c = sub.add_parser("check")
    c.add_argument("log")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a)
        return 0
    ok, lines = check(a.log)
    print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
