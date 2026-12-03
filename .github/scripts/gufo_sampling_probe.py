#!/usr/bin/env python3
"""Gufo's logits flag and the package's sampling record, through a running Gufo server (gufo-org/gufo#1606).

usage: gufo_sampling_probe.py BASE_URL OUT.json
Requests (greedy, "Repeat the word apple 40 times", 60 tokens): none = device sampling; logprobs = Gufo asks the package for logits;
pen = repeat_penalty 2 (Gufo samples on the host from the exported row); pen_lp = both; neutral = repeat_penalty 1.0 explicit (a preset's
sampling default overridden). Every response is recorded with its HTTP status; an error or a uniform logit row (no logits exported) is a finding."""
import json, sys, urllib.error, urllib.request

base, out = sys.argv[1:3]
mid = json.load(urllib.request.urlopen(base + "/v1/models"))["data"][0]["id"]
prompt = [{"role": "user", "content": "Repeat the word apple 40 times, separated by spaces. Output only the words."}]
common = {"model": mid, "messages": prompt, "temperature": 0, "max_tokens": 60, "chat_template_kwargs": {"enable_thinking": False}}
LP = {"logprobs": True, "top_logprobs": 3}


def post(extra):
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps({**common, **extra}).encode(), {"Content-Type": "application/json"})
    try:
        r = json.load(urllib.request.urlopen(req, timeout=600))
    except urllib.error.HTTPError as e:
        return {"status": e.code, "error": e.read().decode()[:300]}
    except Exception as e:
        return {"status": 0, "error": repr(e)[:300]}
    m = r["choices"][0]["message"]
    lp = (r["choices"][0].get("logprobs") or {}).get("content") or []
    top = [round(t["logprob"], 3) for e in lp[:3] for t in (e.get("top_logprobs") or [])]
    return {"status": 200, "text": (m.get("reasoning_content") or "") + (m.get("content") or ""), "logprob_tokens": len(lp),
            "first_top_logprobs": top, "uniform_row": bool(lp) and len(set(top)) == 1}


res = {"model": mid, "requests": {"none": post({}), "logprobs": post(LP), "pen": post({"repeat_penalty": 2.0}),
                                  "pen_lp": post({"repeat_penalty": 2.0, **LP}), "neutral": post({"repeat_penalty": 1.0}),
                                  "neutral_lp": post({"repeat_penalty": 1.0, **LP})}}
q = res["requests"]
t = lambda k: q[k].get("text")
res["logits_exported"] = q["logprobs"]["status"] == 200 and q["logprobs"]["logprob_tokens"] > 0 and not q["logprobs"]["uniform_row"]
res["penalty_changes_output"] = t("pen") is not None and set(t("pen").split()) != {"apple"}
res["preset_default_changes_output"] = t("none") is not None and set(t("none").split()) != {"apple"}   # the unpenalized answer is only "apple"s; Gufo never forwards a request penalty, so the preset default is the only one the device path sees
res["logprobs_keeps_preset"] = t("logprobs") == t("none")
res["fixed"] = res["logits_exported"] and (not res["preset_default_changes_output"] or res["logprobs_keeps_preset"]) and t("pen_lp") == t("pen")
res["bug"] = not res["logits_exported"] or (res["preset_default_changes_output"] and not res["logprobs_keeps_preset"])
json.dump(res, open(out, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "requests"}))
for k, v in q.items():
    print(k, v["status"], repr(v.get("text", v.get("error")))[:110], v.get("logprob_tokens"), v.get("uniform_row"))
