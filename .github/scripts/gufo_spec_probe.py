#!/usr/bin/env python3
"""Experiment (do not merge): MTP draft acceptance of a running Gufo server, greedy and sampled.

usage: gufo_spec_probe.py BASE_URL OUT.json      (one server)
       gufo_spec_probe.py --summary A.json ...    (markdown table)
Requests: the draft tuner's request set (loom-port-llm/starter/draft/tune.py WORK), max_tokens 512, non-streaming. Modes:
greedy (temperature 0, one pass, thinking off and on), sampled thinking off (0.7 / 0.8 / 20, presence 1.5) and thinking on (1.0 / 0.95 / 20), seeds 1-3.
Per request: the server's timings (draft_rounds, draft_n, draft_n_accepted, lookup_n*, predicted_per_second) and client wall time."""
import json, os, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
MODES = {
    "greedy": ({"temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}, [None]),
    "greedy_on": ({"temperature": 0, "chat_template_kwargs": {"enable_thinking": True}}, [None]),
    "sampled_off": ({"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5,
                     "chat_template_kwargs": {"enable_thinking": False}}, [1, 2, 3]),
    "sampled_on": ({"temperature": 1.0, "top_p": 0.95, "top_k": 20, "chat_template_kwargs": {"enable_thinking": True}}, [1, 2, 3]),
}


def agg(rows):
    ok = [r for r in rows if "timings" in r]
    t = lambda k: sum(r["timings"].get(k) or 0 for r in ok)
    rounds, acc, drafted, lacc = t("draft_rounds"), t("draft_n_accepted"), t("draft_n"), t("lookup_n_accepted")
    per = [r["timings"]["draft_n_accepted"] / r["timings"]["draft_rounds"] for r in ok if r["timings"].get("draft_rounds")]
    tps = [r["timings"].get("predicted_per_second") or 0 for r in ok]
    return {"n": len(ok), "errors": len(rows) - len(ok), "rounds": rounds, "drafted": drafted, "accepted": acc, "lookup_accepted": lacc,
            "acc_per_round": acc / rounds if rounds else 0, "mtp_acc_per_round": (acc - lacc) / rounds if rounds else 0,
            "drafted_per_round": drafted / rounds if rounds else 0,
            "acc_per_round_req_mean": sum(per) / len(per) if per else 0, "tps_mean": sum(tps) / len(tps) if tps else 0,
            "tokens": sum(r.get("completion_tokens") or 0 for r in ok)}


def summary(paths):
    print("| variant | mode | n | rounds | drafted/round | accepted/round (pooled) | MTP-only acc/round | acc/round (mean of requests) | tok/s (mean) | acc ratio vs greedy |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for p in paths:
        d = json.load(open(p)); v = os.path.basename(os.path.dirname(p)); g = d["agg"]["greedy"]["acc_per_round"] or 1
        for m, a in d["agg"].items():
            print(f"| {v} | {m} | {a['n']}{' (+%d err)' % a['errors'] if a['errors'] else ''} | {a['rounds']} | {a['drafted_per_round']:.3f} | "
                  f"{a['acc_per_round']:.3f} | {a['mtp_acc_per_round']:.3f} | {a['acc_per_round_req_mean']:.3f} | {a['tps_mean']:.1f} | {a['acc_per_round'] / g:.3f} |")


def main():
    if sys.argv[1] == "--summary":
        return summary(sys.argv[2:])
    base, out = sys.argv[1:3]
    sys.path.insert(0, os.path.join(HERE, "..", "..", "skills", "loom-port-llm", "starter", "draft"))
    import tune
    mid = json.load(urllib.request.urlopen(base + "/v1/models"))["data"][0]["id"]

    def post(body):
        req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req, timeout=1800))

    post({"model": mid, "messages": tune.WORK[0][0], "max_tokens": 64, "temperature": 0})   # warm-up
    res = {"model": mid, "rows": [], "agg": {}}
    for mode, (params, seeds) in MODES.items():
        rows = []
        for seed in seeds:
            for i, (messages, extra) in enumerate(tune.WORK):
                body = {"model": mid, "messages": messages, "max_tokens": 512, **params, **extra}
                if seed is not None:
                    body["seed"] = seed
                row = {"mode": mode, "prompt": i, "seed": seed}
                t0 = time.perf_counter()
                try:
                    r = post(body)
                    msg = r["choices"][0]["message"]
                    row.update(wall_s=time.perf_counter() - t0, timings=r.get("timings"), usage=r.get("usage"),
                               completion_tokens=(r.get("usage") or {}).get("completion_tokens"),
                               finish=r["choices"][0].get("finish_reason"), text_head=((msg.get("reasoning_content") or "") + "|" +
                               (msg.get("content") or "") + json.dumps(msg.get("tool_calls") or ""))[:200])
                except Exception as e:   # noqa: BLE001
                    row["error"] = repr(e)[:300]
                rows.append(row); res["rows"].append(row)
                tm = row.get("timings") or {}
                print(mode, i, seed, row.get("error") or f"tok={row.get('completion_tokens')} rounds={tm.get('draft_rounds')} drafted={tm.get('draft_n')} "
                      f"acc={tm.get('draft_n_accepted')} lookup_acc={tm.get('lookup_n_accepted')} tps={tm.get('predicted_per_second')}", flush=True)
        res["agg"][mode] = agg(rows)
        print(mode, json.dumps(res["agg"][mode]), flush=True)
    json.dump(res, open(out, "w"), indent=1)


main()
