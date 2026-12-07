"""Unit tests of the KL accuracy gate (kl/kl_ref.py calibrate + verdict, bench_common.kl_waiver): python test_kl_gate.py
A synthetic reference and candidates: an identical build and a rounding-sized move pass; an accuracy-loss mutant, a rare
localized error, drift past the baseline, a candidate scored against another reference, missing positions, unnormalized
distributions, a non-f32 reference, an uncalibrated reference and another GGUF fail; the waiver applies only to the exact
build with a PASS, inside the scored contexts, and never to a tool-call turn."""
import hashlib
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
N_CHUNK, CTX, V, K = 8, 256, 512, 32
FIRST = CTX // 2
PER = CTX - 1 - FIRST
SHA = "ab" * 32
d = tempfile.mkdtemp()
refd = os.path.join(d, "ref")
os.makedirs(refd)


def logsoftmax(x):
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


logits = rng.normal(0, 3, (N_CHUNK * PER, V))
nxt = rng.integers(0, V, N_CHUNK * PER)
lp = logsoftmax(logits)
ids = np.argsort(-lp, 1)[:, :K]
chunk = np.repeat(np.arange(N_CHUNK), PER).astype(np.int32)
pos = np.tile(np.arange(FIRST, CTX - 1), N_CHUNK).astype(np.int32)


def write_ref(kind="f32-cpu"):
    for f in os.listdir(refd):
        if f != "reference.json":
            os.remove(os.path.join(refd, f))
    half = N_CHUNK // 2 * PER
    for s, sl in enumerate((slice(0, half), slice(half, None))):
        np.savez(os.path.join(refd, f"ref_shard{s}.npz"), chunk=chunk[sl] - s * (N_CHUNK // 2), pos=pos[sl], ids=ids[sl].astype(np.int32),
                 lp=np.take_along_axis(lp, ids, 1)[sl].astype(np.float32), lp_next=lp[np.arange(len(nxt)), nxt][sl].astype(np.float32),
                 n_ctx=np.int32(CTX), first=np.int32(FIRST), tokens=np.zeros((N_CHUNK // 2, CTX), np.int32), kind=np.array(kind))
    with open(os.path.join(refd, "SHA256SUMS"), "w") as f:
        for s in (0, 1):
            f.write(hashlib.sha256(open(os.path.join(refd, f"ref_shard{s}.npz"), "rb").read()).hexdigest() + f"  ref_shard{s}.npz\n")


write_ref()
RID = kl_ref.ref_id(kl_ref.load_ref_dir(refd))


CARD_NOISE = rng.normal(0, 0.10, logits.shape)   # the card's own rounding


def cand(name, noise, stride=1, spike=0.0, rid=RID, drop=0, off=0.0, near_card=None):
    if near_card is not None:   # the card's rounding moved a little (a rounding-only change)
        x = logits + CARD_NOISE + rng.normal(0, near_card, logits.shape)
    else:
        x = logits + rng.normal(0, noise, logits.shape) if noise else logits.copy()
    if spike:   # a localized error: a few positions far off
        x[::1000] += rng.normal(0, spike, x[::1000].shape)
    lq = logsoftmax(x)
    sel = np.nonzero((pos - FIRST) % stride == 0)[0][drop:]
    top = np.take_along_axis(lq, ids, 1)
    rest = np.log(np.clip(1 - np.exp(top).sum(1), 1e-30, None))
    f = os.path.join(d, f"{name}.npz")
    np.savez(f, chunk=chunk[sel], pos=pos[sel], lq=(top[sel] + off).astype(np.float32), lq_rest=rest[sel].astype(np.float32),
             argmax=lq.argmax(1)[sel].astype(np.int32), lq_next=lq[np.arange(len(nxt)), nxt][sel].astype(np.float32), ref_id=np.array(rid))
    return f


S = kl_ref.PREFILL_STRIDE
card_d, card_p = cand("card_d", 0, near_card=0.0), cand("card_p", 0, S, near_card=0.0)
ll = [cand(f"ll{i}", 0.10 + 0.002 * i) for i in range(3)]
kl_ref.main(["calibrate", refd, "--llama", *ll, "--llama-settings", "a;b;c", "--card-decode", card_d, "--card-prefill", card_p,
             "--card-label", "card", "--gguf", "m.gguf", "--gguf-sha", SHA, "--gguf-source", "o/r@x", "--llamacpp", "b0"])
pkg = os.path.join(d, "pkg")
os.makedirs(os.path.join(pkg, "program"))
open(os.path.join(pkg, "model.json"), "w").write("{}")
open(os.path.join(pkg, "program", "llm.loom"), "w").write("x")
bad = 0


def check(name, got, want):
    global bad
    bad += got != want
    print(f"{'ok  ' if got == want else 'FAIL'} {name} -> {got}")


def verdict(cd, cp, base_d=card_d, base_p=card_p, sha=SHA):
    out = os.path.join(d, "v.json")
    try:
        kl_ref.main(["verdict", refd, cd, base_d, cp, base_p, "--pkg", pkg, "--gguf-sha", sha, "--card-label", "card", "--out", out])
    except SystemExit:
        pass
    return json.load(open(out)), out


check("identical build passes", verdict(card_d, card_p)[0]["verdict"], "PASS")
check("rounding-sized move passes", verdict(cand("r_d", 0, near_card=0.01), cand("r_p", 0, S, near_card=0.01))[0]["verdict"], "PASS")
check("accuracy-loss mutant fails", verdict(cand("m_d", 0.30), cand("m_p", 0.30, S))[0]["verdict"], "FAIL")
v = verdict(cand("s_d", 0, near_card=0.0, spike=8.0), card_p)[0]
check("a rare localized error fails on p99.9 where p99 passes", (v["verdict"], {r.split()[1] for r in v["reasons"]} >= {"kl_p999"},
      not any(r.split()[1] == "kl_p99" for r in v["reasons"])), ("FAIL", True, True))
dr_d, dr_p = cand("dr_d", 0, near_card=0.06), cand("dr_p", 0, S, near_card=0.06)
v = verdict(dr_d, dr_p, dr_d, dr_p)[0]   # the card itself drifted there already
check("drift past the baseline fails, even when level with a drifted card",
      (v["verdict"], all("baseline" in r for r in v["reasons"])), ("FAIL", True))
check("scored against another reference fails", verdict(cand("o_d", 0, near_card=0.0, rid="0" * 16), card_p)[0]["verdict"], "FAIL")
check("missing positions fail", verdict(cand("x_d", 0, near_card=0.0, drop=5), card_p)[0]["verdict"], "FAIL")
check("unnormalized distributions fail", verdict(cand("n_d", 0, near_card=0.0, off=0.01), card_p)[0]["verdict"], "FAIL")
check("another GGUF fails", verdict(card_d, card_p, sha="cd" * 32)[0]["verdict"], "FAIL")
v, vpath = verdict(card_d, card_p)
check("verdict carries the build identity", v["pkg_hash"], pkg_hash(pkg))
os.environ["KL_VERDICT"] = vpath
check("waiver: PASS, same build, a scored context", kl_waiver(pkg, FIRST + 50)[0], True)
check("waiver: a shorter context than the reference scores", kl_waiver(pkg, FIRST - 10)[0], False)
check("waiver: beyond the reference's context", kl_waiver(pkg, CTX + 10)[0], False)
check("waiver: never a tool-call turn", kl_waiver(pkg, FIRST + 50, tool_call_turn=True)[0], False)
open(os.path.join(pkg, "program", "llm.loom"), "w").write("y")
check("waiver: another build", kl_waiver(pkg, FIRST + 50)[0], False)
open(os.path.join(pkg, "program", "llm.loom"), "w").write("x")
verdict(cand("m2_d", 0.30), cand("m2_p", 0.30, S))
check("waiver: a FAIL verdict waives nothing", kl_waiver(pkg, FIRST + 50)[0], False)
write_ref("llama-gpu")
check("a GPU stand-in reference never gives a verdict", verdict(card_d, card_p)[0]["verdict"], "FAIL")
write_ref()
os.remove(os.path.join(refd, "reference.json"))
check("an uncalibrated reference (no reference.json) gives no verdict", verdict(card_d, card_p)[0]["verdict"], "FAIL")
del os.environ["KL_VERDICT"]
check("waiver: no verdict", kl_waiver(pkg, FIRST + 50)[0], False)
print("all ok" if not bad else f"{bad} failed")
sys.exit(1 if bad else 0)
