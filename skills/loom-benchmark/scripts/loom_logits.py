#!/usr/bin/env python3
"""Loom's own log-probs at one position, from the package's exported logits row (loom-skills#736), for the agent gate's
two-sided near-tie rule (agent_golden.py, bench_common.near_tie_two_sided).

A package that declares the logits readback (card config `llm.logits`, starter/LOGITS.md) is served by the Gufo bundle with
`--loom-logits=on`: the same runtime path the `logits` gate checks (.github/scripts/logits_check.py). A raw completion of the
prompt's text, one token at temperature 0 with logprobs=20, returns the top log-probs of the row the package exported after the
prompt (Gufo samples that token on the host from the row). The prompt text must tokenize back to the same ids (/tokenize), the
row's top-1 must be the token the device picks for the same prompt, and the row must differ from the previous answer, else the
answer is "unavailable" (a zero, unexported or stale row fails closed), never a guess.

Answers are cached in $LOOM_LOGITS_CACHE (default ./loom_logits_cache), keyed by the package (model.json and its program files),
$LOOM_LOGITS_IDENTITY (the bundle) and the prompt ids. As for the llama.cpp references, a miss under $LLAMA_DEFER (gates.sh: one
model at a time) is appended to that pending file as {"kind": "loom_logits", ...} and a placeholder is returned (PENDING);
llama_fill.py answers it after the llama.cpp requests, with Loom and llama.cpp stopped ($LOOM_LOGITS_START / $LOOM_LOGITS_STOP:
this script's start / stop), and the gate re-runs from the cache. Without a bundle on the runner ($LOOM_LOGITS_URL and
$LOOM_LOGITS_START unset), or for a package that does not declare llm.logits, nothing is requested: the answer is None and the
gate keeps its llama.cpp-only rule.

usage: loom_logits.py start PKG --bundle DIR --port N [--preset NAME] [--memory-bytes N] [--log FILE]
       loom_logits.py stop --port N
"""
import argparse
import glob
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

TOP = 20          # log-probs per position Gufo returns at most
PENDING = "pending"


def supported(pkg_dir):
    """Does the package declare the logits readback (the card config key `llm.logits`, any value)?"""
    try:
        with open(os.path.join(pkg_dir, "model.json"), encoding="utf-8") as f:
            return '"llm.logits"' in f.read()
    except OSError:
        return False


def identity(pkg_dir):
    """sha256 of the package's model.json and every program file (the numerics a cached answer belongs to)."""
    h = hashlib.sha256()
    files = [os.path.join(pkg_dir, "model.json")] + sorted(glob.glob(os.path.join(pkg_dir, "program", "**", "*"), recursive=True))
    for f in files:
        if os.path.isfile(f):
            h.update(os.path.relpath(f, pkg_dir).encode())
            with open(f, "rb") as fh:
                h.update(fh.read())
    return h.hexdigest()


def cache_key(pkg_dir, ids):
    return hashlib.sha256(json.dumps([identity(pkg_dir), os.environ.get("LOOM_LOGITS_IDENTITY", ""), list(ids)]).encode()).hexdigest()


def _path(key):
    d = os.environ.get("LOOM_LOGITS_CACHE", "loom_logits_cache")
    return os.path.join(d, key[:2], key + ".json")


def _post(url, body, timeout=1800):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _up(url):
    try:
        urllib.request.urlopen(url + "/health", timeout=3).read()
        return True
    except (urllib.error.URLError, OSError):
        return False


def tops_of(resp):
    """{token text: logprob} of the first generated position of a raw-completion response (OpenAI `logprobs` layout), or None."""
    try:
        lp = resp["choices"][0]["logprobs"]
        first = (lp.get("top_logprobs") or [None])[0]
    except (KeyError, IndexError, TypeError, AttributeError):
        return None
    return {str(k): float(v) for k, v in first.items()} if isinstance(first, dict) and first else None


_last = {}   # the previous answer of this process: a row identical to it is stale


def request(url, ids, text):
    """Ask the running server: the answer record ({"tops": {text: logprob}, "device": text} or {"error": why}) for the token after
    `ids`. Fails closed on a row that is not this request's: the host-sampled reply (logprobs: the exported row) must pick the
    token the device picks for the same prompt (a second request without logprobs, sampled on the device), and its log-probs must
    differ from the previous answer's (a zero, unexported or stale row repeats; Gufo gives no export generation to read)."""
    toks = _post(url + "/tokenize", {"content": text}).get("tokens")
    if [int(t) for t in toks or []] != list(ids):
        return {"error": f"the prompt text tokenizes to {len(toks or [])} ids, not the {len(ids)} ids of the prompt"}
    model = json.loads(urllib.request.urlopen(url + "/v1/models", timeout=30).read())["data"][0]["id"]
    body = {"model": model, "prompt": text, "max_tokens": 1, "temperature": 0, "cache_prompt": False}
    resp = _post(url + "/v1/completions", dict(body, logprobs=TOP))
    tops = tops_of(resp)
    if not tops:
        return {"error": f"no top log-probs in the response: {json.dumps(resp)[:200]}"}
    device = _post(url + "/v1/completions", body)["choices"][0].get("text")
    host = max(tops.items(), key=lambda kv: kv[1])[0]
    if host != device:
        return {"error": f"stale or missing row: the row's top-1 {host!r} is not the device's token {device!r}"}
    if _last.get("tops") == tops:
        return {"error": "stale row: the same log-probs as the previous request"}
    _last["tops"] = tops
    return {"tops": tops, "device": device}


def store(key, rec):
    path = _path(key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f".{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(rec, f)
    os.replace(tmp, path)


def top(pkg, ids):
    """Loom's top log-probs {token text: logprob} for the token after `ids` (a bench_common.Package), PENDING when deferred,
    None when unavailable (no logits readback in the package, no server on this runner, or the server could not answer)."""
    if not supported(pkg.path):
        return None
    key = cache_key(pkg.path, ids)
    path = _path(key)
    if os.path.exists(path):
        try:
            with open(path) as f:
                return json.load(f).get("tops")
        except ValueError:
            pass
    url = os.environ.get("LOOM_LOGITS_URL")
    text = pkg.tok.decode(list(ids), skip_special_tokens=False)
    if url and _up(url):
        rec = request(url, ids, text)
        store(key, rec)
        return rec.get("tops")
    defer = os.environ.get("LLAMA_DEFER")
    if defer and os.environ.get("LOOM_LOGITS_START"):
        with open(defer, "a") as f:
            f.write(json.dumps({"kind": "loom_logits", "key": key, "ids": list(ids), "text": text}) + "\n")
        return PENDING
    return None


def fill(entries):
    """llama_fill.py: answer deferred entries with Loom's logits server ($LOOM_LOGITS_START starts it, $LOOM_LOGITS_STOP stops it)."""
    from shell_command import bash_command
    url = os.environ.get("LOOM_LOGITS_URL")
    if not entries:
        return 0
    if not url or not os.environ.get("LOOM_LOGITS_START"):
        for e in entries:   # recorded as unavailable, so the gate's next round does not defer them again
            store(e["key"], {"error": "no Loom logits server configured ($LOOM_LOGITS_URL / $LOOM_LOGITS_START)"})
        return 0
    r = subprocess.run(bash_command(os.environ["LOOM_LOGITS_START"]))
    done = 0
    try:
        if r.returncode:
            print(f"[fill] the Loom logits server did not start (exit {r.returncode}); {len(entries)} requests left unanswered", flush=True)
            for e in entries:   # recorded, so the gate re-runs with "unavailable" instead of deferring forever
                store(e["key"], {"error": "the Loom logits server did not start"})
            return 0
        for i, e in enumerate(entries):
            try:
                rec = request(url, e["ids"], e["text"])
            except (urllib.error.URLError, OSError, ValueError, KeyError) as x:
                rec = {"error": f"request failed: {x}"}
            store(e["key"], rec)
            done += "tops" in rec
            print(f"[fill loom logits {i + 1}/{len(entries)}] {len(e['ids'])} prompt tokens -> "
                  + (f"{len(rec['tops'])} log-probs" if "tops" in rec else rec["error"]), flush=True)
    finally:
        if os.environ.get("LOOM_LOGITS_STOP"):
            subprocess.run(bash_command(os.environ["LOOM_LOGITS_STOP"]))
    return done


def _pidfile(port):
    return os.path.join(os.environ.get("LOOM_LOGITS_STATE", os.path.join(os.path.expanduser("~"), ".cache", "loom-logits")), f"gufo-{port}.pid")


def start(a):
    url = f"http://127.0.0.1:{a.port}"
    if _up(url):
        return 0
    os.makedirs(os.path.dirname(_pidfile(a.port)), exist_ok=True)
    extra = (["--loom-preset", a.preset] if a.preset else []) + (["--loom-memory-bytes", str(a.memory_bytes)] if a.memory_bytes else [])
    log = open(a.log or os.devnull, "w")
    p = subprocess.Popen([os.path.join(a.bundle, "run-gufo.sh"), "serve", "llm", "--model", os.path.abspath(a.package), "--sessions", "1",
                          "--port", str(a.port), "--host", "127.0.0.1", "--loom-logits=on", *extra],
                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    with open(_pidfile(a.port), "w") as f:
        f.write(str(p.pid))
    for _ in range(900):   # up to 30 minutes: loading and the package's JIT
        if _up(url):
            print(f"loom logits server up at {url}", flush=True)
            return 0
        if p.poll() is not None:
            print(f"loom logits server exited while loading (exit {p.returncode}; see {a.log})", flush=True)
            return 1
        time.sleep(2)
    stop(a)
    print("loom logits server did not come up in 30 minutes", flush=True)
    return 1


def stop(a):
    try:
        with open(_pidfile(a.port)) as f:
            pid = int(f.read())
    except (OSError, ValueError):
        return 0
    def gone(seconds):
        for _ in range(seconds * 2):
            try:
                os.killpg(pid, 0)
            except ProcessLookupError:
                return True
            time.sleep(0.5)
        return False
    for sig, seconds in ((signal.SIGTERM, 60), (signal.SIGKILL, 30)):   # the GPU must be free for the next load
        try:
            os.killpg(pid, sig)
        except ProcessLookupError:
            break
        if gone(seconds):
            break
    os.remove(_pidfile(a.port))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("package")
    s.add_argument("--bundle", required=True)
    s.add_argument("--port", type=int, required=True)
    s.add_argument("--preset", default="")
    s.add_argument("--memory-bytes", type=int)
    s.add_argument("--log")
    t = sub.add_parser("stop")
    t.add_argument("--port", type=int, required=True)
    a = ap.parse_args(argv)
    return start(a) if a.cmd == "start" else stop(a)


if __name__ == "__main__":
    sys.exit(main())
