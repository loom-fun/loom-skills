"""Unit tests of the KL accuracy gate (kl/kl_ref.py calibrate + verdict, bench_common.kl_waiver): python test_kl_gate.py
A synthetic reference (long documents and a short-prompt set) and candidates: an identical build and a rounding-sized move pass;
an accuracy-loss mutant, a loss on short prompts only, a rare localized error, drift past the baseline, a build less accurate
than llama.cpp (even the card itself), a candidate scored against another reference, missing positions, unnormalized
distributions, missing short scores, a non-f32 reference, an uncalibrated reference and another GGUF fail; the waiver applies
only to the exact build with a PASS, inside the scored contexts, up to the measured gap cap, and never to a tool-call turn; the
card's cell states its counts."""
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
from bench_common import kl_card_detail, kl_waiver  # noqa: E402
from pkg_identity import pkg_hash  # noqa: E402

rng = np.random.default_rng(1)
V, K, SHA = 512, 32, "ab" * 32
d = tempfile.mkdtemp()
refd = os.path.join(d, "ref")
os.makedirs(os.path.join(refd, "short"))


def logsoftmax(x):
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


class Ref:
    """A synthetic reference set (the long documents, or the short-prompt set in short/) and its candidates."""

    def __init__(self, sub, n_chunk, ctx, first, shards):
        self.dir = os.path.join(refd, sub)
        self.ctx, self.first, self.shards = ctx, first, shards
        per = ctx - 1 - first
        self.logits = rng.normal(0, 3, (n_chunk * per, V))
        self.nxt = rng.integers(0, V, n_chunk * per)
        self.lp = logsoftmax(self.logits)
        self.ids = np.argsort(-self.lp, 1)[:, :K]
        self.chunk = np.repeat(np.arange(n_chunk), per).astype(np.int32)
        self.pos = np.tile(np.arange(first, ctx - 1), n_chunk).astype(np.int32)
        self.n_chunk, self.per = n_chunk, per
        self.card_noise = rng.normal(0, 0.10, self.logits.shape)   # the card's own rounding
        self.write()

    def write(self, kind="f32-cpu"):
        for f in os.listdir(self.dir):
            if f.startswith("ref_shard") or f == "SHA256SUMS":
                os.remove(os.path.join(self.dir, f))
        cps = self.n_chunk // self.shards
        with open(os.path.join(self.dir, "SHA256SUMS"), "w") as sums:
            for s in range(self.shards):
                sl = slice(s * cps * self.per, (s + 1) * cps * self.per)
                f = os.path.join(self.dir, f"ref_shard{s}.npz")
                np.savez(f, chunk=self.chunk[sl] - s * cps, pos=self.pos[sl], ids=self.ids[sl].astype(np.int32),
                         lp=np.take_along_axis(self.lp, self.ids, 1)[sl].astype(np.float32),
                         lp_next=self.lp[np.arange(len(self.nxt)), self.nxt][sl].astype(np.float32), n_ctx=np.int32(self.ctx),
                         first=np.int32(self.first), tokens=np.zeros((cps, self.ctx), np.int32), kind=np.array(kind))
                sums.write(hashlib.sha256(open(f, "rb").read()).hexdigest() + f"  ref_shard{s}.npz\n")
        self.rid = kl_ref.ref_id(kl_ref.merge_parts([os.path.join(self.dir, f"ref_shard{s}.npz") for s in range(self.shards)]))

    def cand(self, name, noise, stride=1, spike=0.0, rid=None, drop=0, off=0.0, near_card=None):
        if near_card is not None:   # the card's rounding moved a little (a rounding-only change)
            x = self.logits + self.card_noise + rng.normal(0, near_card, self.logits.shape)
        else:
            x = self.logits + rng.normal(0, noise, self.logits.shape) if noise else self.logits.copy()
        if spike:   # a localized error: a few positions far off
            x[::1000] += rng.normal(0, spike, x[::1000].shape)
        lq = logsoftmax(x)
        sel = np.nonzero((self.pos - self.first) % stride == 0)[0][drop:]
        top = np.take_along_axis(lq, self.ids, 1)
        rest = np.log(np.clip(1 - np.exp(top).sum(1), 1e-30, None))
        f = os.path.join(d, f"{name}.npz")
        np.savez(f, chunk=self.chunk[sel], pos=self.pos[sel], lq=(top[sel] + off).astype(np.float32), lq_rest=rest[sel].astype(np.float32),
                 argmax=lq.argmax(1)[sel].astype(np.int32), lq_next=lq[np.arange(len(self.nxt)), self.nxt][sel].astype(np.float32),
                 ref_id=np.array(rid or self.rid))
        return f


L = Ref("", 8, 256, 128, 2)        # the long documents: decode (every position) and prefill (every 32nd)
SH = Ref("short", 16, 40, 34, 1)   # the short-prompt set: 5 positions per prompt, prefill
FIRST, CTX, S = L.first, L.ctx, kl_ref.PREFILL_STRIDE
card = {"d": L.cand("card_d", 0, near_card=0.0), "p": L.cand("card_p", 0, S, near_card=0.0), "s": SH.cand("card_s", 0, near_card=0.0)}
NOISE = (0.10, 0.104, 0.108)   # llama.cpp's settings: about the card's level, a small spread


def calibrate(c=card):
    ll = [L.cand(f"ll{i}", n) for i, n in enumerate(NOISE)]
    lls = [SH.cand(f"lls{i}", n) for i, n in enumerate(NOISE)]
    kl_ref.main(["calibrate", refd, "--llama", *ll, "--llama-short", *lls, "--llama-settings", "a;b;c", "--card-decode", c["d"],
                 "--card-prefill", c["p"], "--card-short", c["s"], "--card-label", "card", "--gguf", "m.gguf", "--gguf-sha", SHA,
                 "--gguf-source", "o/r@x", "--llamacpp", "b0", "--device", "strix-halo"])


calibrate()
pkg = os.path.join(d, "pkg")
os.makedirs(os.path.join(pkg, "program"))
open(os.path.join(pkg, "model.json"), "w").write("{}")
open(os.path.join(pkg, "program", "llm.loom"), "w").write("x")
bad = 0


def check(name, got, want):
    global bad
    bad += got != want
    print(f"{'ok  ' if got == want else 'FAIL'} {name} -> {got}")


def verdict(cd, cp, cs=card["s"], base=card, sha=SHA, short=True):
    out = os.path.join(d, "v.json")
    try:
        kl_ref.main(["verdict", refd, cd, base["d"], cp, base["p"], *(["--cand-short", cs, "--card-short", base["s"]] if short else []),
                     "--pkg", pkg, "--gguf-sha", sha, "--card-label", "card", "--out", out])
    except SystemExit:
        pass
    return json.load(open(out)), out


meta = json.load(open(os.path.join(refd, "reference.json")))
check("calibrate: one tolerance per path, prefill and short from their own positions",
      (sorted(meta["paths"]), meta["paths"]["prefill"]["positions"], meta["paths"]["short"]["positions"]),
      (["decode", "prefill", "short"], L.n_chunk * (L.per // S + (L.per % S > 0)), SH.n_chunk * SH.per))
check("calibrate: the waiver cap is a measured gap, above 0", meta["waive_gap_max"] > 0, True)
check("identical build passes", verdict(card["d"], card["p"])[0]["verdict"], "PASS")
check("rounding-sized move passes", verdict(L.cand("r_d", 0, near_card=0.01), L.cand("r_p", 0, S, near_card=0.01),
                                            SH.cand("r_s", 0, near_card=0.01))[0]["verdict"], "PASS")
check("accuracy-loss mutant fails", verdict(L.cand("m_d", 0.30), L.cand("m_p", 0.30, S), SH.cand("m_s", 0.30))[0]["verdict"], "FAIL")
v = verdict(card["d"], card["p"], SH.cand("ms_s", 0.30))[0]
check("a loss only on short prompts fails on the short set", (v["verdict"], all(r.startswith("short") for r in v["reasons"])), ("FAIL", True))
v = verdict(L.cand("s_d", 0, near_card=0.0, spike=8.0), card["p"])[0]
check("a rare localized error fails on p99.9 where p99 passes", (v["verdict"], {r.split()[1] for r in v["reasons"]} >= {"kl_p999"},
      not any(r.split()[1] == "kl_p99" for r in v["reasons"])), ("FAIL", True, True))
dr = {"d": L.cand("dr_d", 0, near_card=0.06), "p": L.cand("dr_p", 0, S, near_card=0.06), "s": SH.cand("dr_s", 0, near_card=0.06)}
v = verdict(dr["d"], dr["p"], dr["s"], base=dr)[0]   # the card itself drifted there already
check("drift past the baseline and llama.cpp fails, even when level with a drifted card",
      (v["verdict"], all("baseline" in r or "llama.cpp" in r for r in v["reasons"]), any("baseline" in r for r in v["reasons"])), ("FAIL", True, True))
check("scored against another reference fails", verdict(L.cand("o_d", 0, near_card=0.0, rid="0" * 16), card["p"])[0]["verdict"], "FAIL")
check("missing positions fail", verdict(L.cand("x_d", 0, near_card=0.0, drop=5), card["p"])[0]["verdict"], "FAIL")
check("unnormalized distributions fail", verdict(L.cand("n_d", 0, near_card=0.0, off=0.01), card["p"])[0]["verdict"], "FAIL")
check("another GGUF fails", verdict(card["d"], card["p"], sha="cd" * 32)[0]["verdict"], "FAIL")
check("a reference with a short set needs short scores", verdict(card["d"], card["p"], short=False)[0]["verdict"], "FAIL")
v, vpath = verdict(card["d"], card["p"])
check("verdict carries the build identity", v["pkg_hash"], pkg_hash(pkg))
os.environ["KL_VERDICT"] = vpath
CAP = v["waive_gap_max"]
check("waiver: PASS, same build, a scored context, a small gap", kl_waiver(pkg, FIRST + 50, CAP / 2)[0], True)
check("waiver: a gap above what llama.cpp itself reaches", kl_waiver(pkg, FIRST + 50, CAP + 0.01)[0], False)
check("waiver: a shorter context than the reference scores", kl_waiver(pkg, FIRST - 10, CAP / 2)[0], False)
check("waiver: beyond the reference's context", kl_waiver(pkg, CTX + 10, CAP / 2)[0], False)
check("waiver: never a tool-call turn", kl_waiver(pkg, FIRST + 50, CAP / 2, tool_call_turn=True)[0], False)
open(os.path.join(pkg, "program", "llm.loom"), "w").write("y")
check("waiver: another build", kl_waiver(pkg, FIRST + 50, CAP / 2)[0], False)
open(os.path.join(pkg, "program", "llm.loom"), "w").write("x")
detail = kl_card_detail(vpath, d)
check("card cell: plain words with denominators", ("next-word" in detail, f"{L.n_chunk * L.per:,}" in detail), (True, True))
json.dump({"waived": 2, "of": 20}, open(os.path.join(d, "kl_info_compare.json"), "w"))
check("card cell: notes counted out of their total", "2 of 20 golden prompts" in kl_card_detail(vpath, d), True)
verdict(L.cand("m2_d", 0.30), L.cand("m2_p", 0.30, S), SH.cand("m2_s", 0.30))
check("waiver: a FAIL verdict waives nothing", kl_waiver(pkg, FIRST + 50, CAP / 2)[0], False)
worse = {"d": L.cand("w_d", 0.13), "p": L.cand("w_p", 0.13, S), "s": SH.cand("w_s", 0.13)}
calibrate(worse)   # a card less accurate than llama.cpp: its own build fails, on the llama.cpp anchor alone
v, vout = verdict(worse["d"], worse["p"], worse["s"], base=worse)
check("a build less accurate than llama.cpp fails even when it is the card", (v["verdict"], all("llama.cpp" in r for r in v["reasons"])), ("FAIL", True))
detail = kl_card_detail(vout, d)
check("card cell on a FAIL: plain words with denominators, no metric names",
      ("further from the model's exact math" in detail, f"{L.n_chunk * L.per:,}" in detail, "kl_" in detail), (True, True, False))
calibrate()
L.write("llama-gpu")
check("a GPU stand-in reference never gives a verdict", verdict(card["d"], card["p"])[0]["verdict"], "FAIL")
L.write()
os.remove(os.path.join(refd, "reference.json"))
check("an uncalibrated reference (no reference.json) gives no verdict", verdict(card["d"], card["p"])[0]["verdict"], "FAIL")
del os.environ["KL_VERDICT"]
check("waiver: no verdict", kl_waiver(pkg, FIRST + 50, 0.0)[0], False)


# BOS: llama-perplexity evaluates every chunk with the tokenizer's BOS at position 0, its file keeps the text's own token there
def base_file(path, tokens, n_vocab):
    n_chunk, n_ctx = tokens.shape
    n_row, nv = n_ctx - 1 - n_ctx // 2, 2 * ((n_vocab + 1) // 2) + 4
    rows = np.zeros((n_chunk * n_row, nv), np.uint16)
    rows[:, :4] = np.array([16.0 / 65535, -16.0], np.float32).view(np.uint16)
    rows[:, 4:4 + n_vocab] = rng.integers(1, 65536, (n_chunk * n_row, n_vocab))
    with open(path, "wb") as f:
        f.write(b"_logits_" + np.array([n_ctx, n_vocab, n_chunk], np.int32).tobytes() + tokens.astype(np.int32).tobytes() + rows.tobytes())


def packed(name, tok, gguf_keys):
    """the reference packed from a base file of tokens tok, for a GGUF with (bos id, add_bos_token) = gguf_keys; None when pack refuses"""
    base, out = os.path.join(d, name + ".bin"), os.path.join(d, name + ".npz")
    base_file(base, tok, 40)
    kl_ref.gguf_bos = lambda path: gguf_keys
    try:
        kl_ref.main(["pack", base, out, "--k", "8", "--kind", "f32-cpu", "--gguf", name])
    except SystemExit:
        return None
    return out


gguf_bos = kl_ref.gguf_bos
tok = rng.integers(10, 40, (3, 16)).astype(np.int32)
state = rng.bit_generator.state
plain = packed("plain", tok, (7, False))
tok_bos = tok.copy()
tok_bos[0, 0] = 7   # llama-perplexity's file for a model that adds BOS (id 7): only the text's first chunk shows it
rng.bit_generator.state = state   # the same distributions
withbos = packed("withbos", tok_bos, (7, True))
t = np.load(withbos)["tokens"]
check("reference of a BOS model: BOS at position 0 of every chunk, the text elsewhere", (t[:, 0].tolist(), np.array_equal(t[:, 1:], tok[:, 1:])), ([7, 7, 7], True))
check("reference of a model without BOS: the file's tokens", np.array_equal(np.load(plain)["tokens"], tok), True)
check("a GGUF without add_bos_token: the file's first token decides", np.load(packed("nokey", tok_bos, (7, None)))["tokens"][:, 0].tolist(), [7, 7, 7])
check("a GGUF that contradicts the file is refused", (packed("no1", tok, (7, True)), packed("no2", tok_bos, (7, False))), (None, None))
ids = [kl_ref.ref_id(kl_ref.merge_parts([f])) for f in (plain, withbos)]
check("scores of a reference without the BOS are not accepted against the one with it",
      (np.array_equal(np.load(plain)["ids"], np.load(withbos)["ids"]), ids[0] != ids[1]), (True, True))
kl_ref.main(["cand-llama", withbos, os.path.join(d, "withbos.bin"), os.path.join(d, "lc.npz")])
check("another llama.cpp run of the same text scores against it", len(np.load(os.path.join(d, "lc.npz"))["pos"]), 3 * 7)
kl_ref.gguf_bos = gguf_bos
print("all ok" if not bad else f"{bad} failed")
sys.exit(1 if bad else 0)
