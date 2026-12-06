"""Unit tests of the KL accuracy gate (kl/kl_ref.py score + verdict, bench_common.kl_waiver): python test_kl_gate.py
Synthetic reference and candidates: an identical build passes, a rounding-sized move passes, an accuracy-loss mutant
(a weight perturbation's worth of extra KL) fails, and a waiver applies only to the exact build inside the reference's context."""
import json
import os
import sys
import tempfile

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "kl"))
import kl_ref  # noqa: E402
from bench_common import kl_waiver  # noqa: E402
from pkg_identity import pkg_hash  # noqa: E402

rng = np.random.default_rng(1)
N_CHUNK, PER, V, K = 8, 200, 512, 32
d = tempfile.mkdtemp()


def logsoftmax(x):
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


logits = rng.normal(0, 3, (N_CHUNK * PER, V))
nxt = rng.integers(0, V, N_CHUNK * PER)
lp = logsoftmax(logits)
ids = np.argsort(-lp, 1)[:, :K]
chunk, pos = np.repeat(np.arange(N_CHUNK), PER), np.tile(np.arange(PER) + 1000, N_CHUNK)
ref = {"chunk": chunk, "pos": pos, "ids": ids.astype(np.int32), "lp": np.take_along_axis(lp, ids, 1).astype(np.float32),
       "lp_next": lp[np.arange(len(nxt)), nxt].astype(np.float32), "n_ctx": np.int32(2048)}
np.savez(os.path.join(d, "ref.npz"), **ref)


def cand(name, noise):
    lq = logsoftmax(logits + rng.normal(0, noise, logits.shape)) if noise else lp
    top = np.take_along_axis(lq, ids, 1)
    rest = np.log(np.clip(1 - np.exp(top).sum(1), 1e-30, None))
    np.savez(os.path.join(d, name + ".npz"), chunk=chunk, pos=pos, lq=top.astype(np.float32), lq_rest=rest.astype(np.float32),
             argmax=lq.argmax(1).astype(np.int32), lq_next=lq[np.arange(len(nxt)), nxt].astype(np.float32))
    return os.path.join(d, name + ".npz")


card = cand("card", 0.10)
pkg = os.path.join(d, "pkg")
os.makedirs(os.path.join(pkg, "program"))
open(os.path.join(pkg, "model.json"), "w").write("{}")
open(os.path.join(pkg, "program", "llm.loom"), "w").write("x")


def verdict(c, tol=(0.002, 0.02)):
    out = os.path.join(d, "v.json")
    try:
        kl_ref.main(["verdict", os.path.join(d, "ref.npz"), c, "--base", card, "--pkg", pkg, "--out", out,
                     "--tol-mean", str(tol[0]), "--tol-p99", str(tol[1])])
    except SystemExit:
        pass
    return json.load(open(out)), out


bad = 0


def check(name, got, want):
    global bad
    bad += got != want
    print(f"{'ok  ' if got == want else 'FAIL'} {name} -> {got}")


check("identical build passes", verdict(card)[0]["verdict"], "PASS")
check("rounding-sized move passes", verdict(cand("rounding", 0.102))[0]["verdict"], "PASS")
check("accuracy-loss mutant fails", verdict(cand("mutant", 0.30))[0]["verdict"], "FAIL")
v, vpath = verdict(card)
check("verdict carries the build identity", v["pkg_hash"], pkg_hash(pkg))
os.environ["KL_VERDICT"] = vpath
check("waiver: PASS, same build, inside the context", kl_waiver(pkg, 1500)[0], True)
check("waiver: beyond the reference's context", kl_waiver(pkg, 4000)[0], False)
open(os.path.join(pkg, "program", "llm.loom"), "w").write("y")
check("waiver: another build", kl_waiver(pkg, 1500)[0], False)
open(os.path.join(pkg, "program", "llm.loom"), "w").write("x")
verdict(cand("mutant2", 0.30))
check("waiver: FAIL verdict waives nothing", kl_waiver(pkg, 1500)[0], False)
del os.environ["KL_VERDICT"]
check("waiver: no verdict", kl_waiver(pkg, 1500)[0], False)
print("all ok" if not bad else f"{bad} failed")
sys.exit(1 if bad else 0)
