#!/usr/bin/env python3
"""Penalties together with exported logits through a running Gufo server (issue: the logits flag used to drop the 32-byte record's penalties).

usage: gufo_sampling_probe.py BASE_URL OUT.json
Per penalty setting: greedy output (a) without logprobs (device path, penalties honored), (b) with logprobs + penalties (logits exported),
(c) with logprobs, no penalties. Fixed Gufo: b == a, a != c, logprobs present. Bug: b == c."""
import json, sys, urllib.request

base, out = sys.argv[1:3]


def post(body):
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))


mid = json.load(urllib.request.urlopen(base + "/v1/models"))["data"][0]["id"]
prompt = [{"role": "user", "content": "Repeat the word apple 40 times, separated by spaces. Output only the words."}]
common = {"model": mid, "messages": prompt, "temperature": 0, "max_tokens": 60, "chat_template_kwargs": {"enable_thinking": False}}
text = lambda r: (r["choices"][0]["message"].get("reasoning_content") or "") + (r["choices"][0]["message"].get("content") or "")
lp = lambda r: (r["choices"][0].get("logprobs") or {}).get("content") or []
cases = {"repeat_penalty=2": {"repeat_penalty": 2.0}, "frequency_penalty=2": {"frequency_penalty": 2.0},
         "presence_penalty=2": {"presence_penalty": 2.0}}
res = {"model": mid, "cases": {}}
plain = post({**common, "logprobs": True, "top_logprobs": 3})
res["unpenalized"] = text(plain)
res["logprobs_tokens"] = len(lp(plain))
res["logits_exported"] = len(lp(plain)) > 0 and len(lp(plain)[0].get("top_logprobs") or []) > 0
for name, pen in cases.items():
    a = post({**common, **pen})
    b = post({**common, **pen, "logprobs": True, "top_logprobs": 3})
    res["cases"][name] = {"no_logprobs": text(a), "with_logprobs": text(b), "logprobs_tokens": len(lp(b)),
                          "penalty_changes_output": text(a) != res["unpenalized"],
                          "penalty_kept_with_logits": text(b) == text(a),
                          "dropped_with_logits": text(b) == res["unpenalized"] and text(a) != res["unpenalized"]}
cs = res["cases"].values()
res["fixed"] = res["logits_exported"] and all(c["penalty_changes_output"] and c["penalty_kept_with_logits"] for c in cs)
res["bug"] = any(c["dropped_with_logits"] for c in cs)
json.dump(res, open(out, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "cases"}), {n: (c["penalty_changes_output"], c["penalty_kept_with_logits"]) for n, c in res["cases"].items()})
