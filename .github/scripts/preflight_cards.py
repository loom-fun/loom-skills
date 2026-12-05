"""CPU preflight of a DevLab experiment file: every card it names exists on Hugging Face, at its revision, with the files a GPU job
fetches first (model.json, llm_config.json), BEFORE any GPU runner is taken.

A wrong card name or revision otherwise fails on the GPU runner after the job has installed the SDK and downloaded the job's main
card (Nov 21 - Dec 5 2026: 51 experiment jobs held a Strix Halo runner for 6.8 h in total to report "FAIL: no model.json").

  python3 .github/scripts/preflight_cards.py EXPERIMENT.json        (devlab-perf jobs/variants, or devlab-experiment variants)

Exit 1 with a ::error:: line per card that does not exist (HTTP 404 with or without HF_TOKEN). A private card without a token
(401/403) or a network error is a ::warning:: only: the GPU job may still be able to fetch it.
"""
import json
import os
import sys
import urllib.error
import urllib.request


def card_refs(doc):
    """{ORG/REPO[@REV]: [where it is named]} of an experiment document (devlab_perf.sh or devlab_experiment.sh format)."""
    refs = {}

    def add(ref, where):
        if isinstance(ref, str) and ref.count("/") == 1 and ref.split("@")[0].strip():
            refs.setdefault(ref, []).append(where)

    units = (doc.get("jobs") or []) + (doc.get("variants") or [])
    if not units or any(not u.get("card") for u in units):   # a top-level card every job overrides is never fetched
        add(doc.get("card"), "experiment")
    for j in doc.get("jobs") or []:
        add(j.get("card"), f"job {j.get('name')}")
        for v in j.get("variants") or []:
            add(v.get("card"), f"job {j.get('name')} variant {v.get('name')}")
    for v in doc.get("variants") or []:   # devlab_experiment.sh: variants at the top level
        add(v.get("card"), f"variant {v.get('name')}")
    return refs


def split_downloads(doc):
    """[(card, runner, [job or variant names])] of the ungrouped jobs (devlab-perf) or variants (devlab-experiment) that download the
    same card on the same kind of runner: each takes its own runner and fetches the card again; "group" runs them on one."""
    seen = {}
    for j in doc.get("jobs") or []:
        if not j.get("group"):
            key = (j.get("card") or doc.get("card"), j.get("runner") or doc.get("runner") or "strix")
            seen.setdefault(key, []).append(j.get("name"))
    for v in doc.get("variants") or []:
        if not v.get("group"):
            seen.setdefault((v.get("card") or doc.get("card"), "strix"), []).append(v.get("name"))
    return [(c, r, n) for (c, r), n in seen.items() if c and len(n) > 1]


def status(url, token, method="GET"):
    """The HTTP status of URL (0: no answer)."""
    req = urllib.request.Request(url, method=method, headers={"Authorization": f"Bearer {token}"} if token else {})
    for _ in range(3):
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return r.status
        except urllib.error.HTTPError as e:
            if e.code < 500:
                return e.code
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
    return 0


def check(ref, token, get=status):
    """(errors, warnings) for one card reference."""
    repo, _, rev = ref.partition("@")
    rev = rev or "main"
    code = get(f"https://huggingface.co/api/models/{repo}/revision/{rev}", token)
    if code == 404:
        return [f"{ref}: no such model repository or revision on Hugging Face"], []
    if code in (401, 403):
        return [], [f"{ref}: not readable without a token here (private or gated); not checked"]
    if code != 200:
        return [], [f"{ref}: Hugging Face did not answer ({code or 'no response'}); not checked"]
    errors = []
    for f in ("model.json", "llm_config.json"):
        c = get(f"https://huggingface.co/{repo}/resolve/{rev}/{f}", token, "HEAD")
        if c == 404:
            errors.append(f"{ref}: no {f} at {rev} (the GPU job would fail with 'FAIL: no {f}')")
    return errors, []


def main(path, get=status):
    doc = json.load(open(path))
    token = os.environ.get("HF_TOKEN") or None
    errors, warnings = [], []
    for ref, where in card_refs(doc).items():
        if "@" in ref and doc.get("variants") and not doc.get("jobs"):
            errors.append(f"{ref}: devlab_experiment.sh fetches ORG/REPO at main and takes no @REV (named by {', '.join(where)})")
            continue
        e, w = check(ref, token, get)
        errors += [f"{x} (named by {', '.join(where)})" for x in e]
        warnings += w
    for card, runner, names in split_downloads(doc):
        print(f"::notice::{len(names)} jobs download {card} on a {runner} runner each ({', '.join(names)}); "
              f"the same \"group\" runs them on one runner with one download (keep them apart only for replicas)")
    for w in warnings:
        print(f"::warning::preflight: {w}")
    for e in errors:
        print(f"::error::preflight: {e}")
    if errors:
        print(f"preflight: {len(errors)} card reference(s) cannot be fetched; no GPU job started")
        return 1
    print(f"preflight: {len(card_refs(doc))} card reference(s) resolve")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
