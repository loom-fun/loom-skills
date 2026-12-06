#!/usr/bin/env python3
"""KL accuracy gate: the f32 reference, the candidates' distributions at the same positions, and the scores (loom-kb topic benchmark, "KL accuracy gate").

The reference is llama.cpp's CPU backend on the GGUF's weights dequantized to f32 (kl_f32.py), f32 KV cache, no flash
attention: the quantized model's own math without an engine's rounding. llama-perplexity --kl-divergence-base writes its
full log-softmax rows (uint16 in a 16-nat window under the max: ~2.4e-4 nat steps; lower values clamp, < 1e-7 of mass);
`pack` keeps the top K tokens of every scored position. A candidate is scored on those K ids plus the rest as one bucket:

    KL(P || Q) ~= sum_{i in topK(P)} p_i (log p_i - log q_i) + p_rest (log p_rest - log q_rest)

which can only under-count the full KL (grouping never raises a divergence); `score` reports the reference's mass outside
the K ids so the bucket's share is visible.

  kl_ref.py pack BASE.bin OUT.npz [--k 128]                  llama-perplexity base file -> reference npz
  kl_ref.py merge OUT.npz SHARD.npz ...                      shards -> one reference / candidate (chunks renumbered in order)
  kl_ref.py loom-input REF.npz OUT.bin [--stride S]          kl_dump's input (S: every S-th scored position of each chunk)
  kl_ref.py cand-loom REF.npz IN.bin DUMP.bin OUT.npz        kl_dump's output -> candidate npz
  kl_ref.py cand-llama REF.npz BASE.bin OUT.npz              another llama-perplexity base file (same tokens) -> candidate npz
  kl_ref.py score REF.npz CAND.npz [--base CAND0.npz] [--json OUT.json] [--label L]
  kl_ref.py verdict REF.npz CAND.npz --base CARD.npz --out V.json [--pkg PKG]   the gate: PASS / FAIL (exit 0 / 1)
"""
import argparse
import json
import math
import os
import struct
import sys

import numpy as np


# The gate's tolerances (loom-kb topic benchmark, "KL accuracy gate"): the largest moves of llama.cpp's own mean and p99 KL
# across its legitimate numerics (max - min over its default, -fa off, -ub 128, -ub 2048 -b 2048), measured against the f32
# reference on the 2048-context corpus (Qwen4-35B-A3B Q4_K_M, llama.cpp b1397 ROCm: mean 0.01421-0.01565, p99 0.1356-0.1405).
TOL_MEAN = 0.0014
TOL_P99 = 0.0049

# ---------------------------------------------------------------- llama-perplexity base file

def read_base(path):
    """(n_ctx, n_vocab, n_chunk, tokens [n_chunk, n_ctx], rows) where rows(i) yields the chunk's scored rows' log-probs
    (positions first .. n_ctx-2, float64 [n_ctx-1-first, n_vocab]); first = n_ctx // 2 as llama-perplexity scores."""
    f = open(path, "rb")
    if f.read(8) != b"_logits_":
        raise SystemExit(f"{path}: not a llama-perplexity logits file")
    n_ctx, = struct.unpack("<i", f.read(4))
    n_vocab, n_chunk = struct.unpack("<ii", f.read(8))
    tokens = np.frombuffer(f.read(4 * n_ctx * n_chunk), dtype=np.int32).reshape(n_chunk, n_ctx).copy()
    nv = 2 * ((n_vocab + 1) // 2) + 4
    first = n_ctx // 2
    n_row = n_ctx - 1 - first
    off0 = f.tell()

    def rows(i):
        a = np.memmap(path, dtype=np.uint16, mode="r", offset=off0 + i * n_row * nv * 2, shape=(n_row, nv))
        hdr = np.ascontiguousarray(a[:, :4]).view(np.float32)   # [scale, min_log_prob] per row
        v = a[:, 4:4 + n_vocab].astype(np.float64)
        lp = hdr[:, 1:2].astype(np.float64) + hdr[:, 0:1].astype(np.float64) * v
        lp[v == 0] = -np.inf   # below the 16-nat window: llama-perplexity stores 0 (~1e-7 relative each); counted as no mass
        return lp
    return n_ctx, n_vocab, n_chunk, tokens, rows


def next_lp(lp, idx):
    """log-prob of the next token, clamped 16 nats under the row's maximum (llama-perplexity's window; every engine alike):
    perplexities here are of that clamped distribution, comparable between engines, not llama-perplexity's own PPL."""
    return np.maximum(lp[np.arange(len(idx)), idx], lp.max(1) - 16.0)


def renorm(lp):
    """log-probs renormalized in float64 (the uint16 rounding leaves sum(p) a hair off 1)."""
    m = lp.max(axis=1, keepdims=True)
    return lp - (m + np.log(np.exp(lp - m).sum(axis=1, keepdims=True)))


def pack(a):
    n_ctx, n_vocab, n_chunk, tokens, rows = read_base(a.base)
    first = n_ctx // 2
    K = a.k
    ids, lps, chunk, pos, lpn = [], [], [], [], []
    for c in range(n_chunk):
        lp = renorm(rows(c))
        top = np.argpartition(-lp, K, axis=1)[:, :K]
        tl = np.take_along_axis(lp, top, axis=1)
        o = np.argsort(-tl, axis=1)
        top, tl = np.take_along_axis(top, o, axis=1), np.take_along_axis(tl, o, axis=1)
        p = np.arange(first, n_ctx - 1)
        ids.append(top.astype(np.int32)); lps.append(tl.astype(np.float32))
        chunk.append(np.full(len(p), c, np.int32)); pos.append(p.astype(np.int32))
        lpn.append(next_lp(lp, tokens[c, p + 1]).astype(np.float32))
        print(f"pack: chunk {c + 1}/{n_chunk}", file=sys.stderr, flush=True)
    np.savez_compressed(a.out, n_ctx=n_ctx, first=first, n_vocab=n_vocab, tokens=tokens, ids=np.concatenate(ids),
                        lp=np.concatenate(lps), chunk=np.concatenate(chunk), pos=np.concatenate(pos), lp_next=np.concatenate(lpn))
    r = np.load(a.out)
    rest = 1 - np.exp(r["lp"].astype(np.float64)).sum(1)
    print(f"pack: {len(r['pos'])} positions, K {K}; mass outside the top K: mean {rest.mean():.2e}, p99 {np.quantile(rest, .99):.2e}, max {rest.max():.2e}")


def merge(a):
    parts = [dict(np.load(p)) for p in a.parts]
    out = {k: parts[0][k] for k in ("n_ctx", "first") if k in parts[0]}
    if "n_vocab" in parts[0]:
        out["n_vocab"] = parts[0]["n_vocab"]
    off = 0
    cat = {}
    for p in parts:
        nch = p["tokens"].shape[0] if "tokens" in p else int(p["chunk"].max()) + 1
        for k, v in p.items():
            if k in ("n_ctx", "first", "n_vocab"):
                continue
            cat.setdefault(k, []).append(v + off if k == "chunk" else v)
        off += nch
    out.update({k: np.concatenate(v) for k, v in cat.items()})
    np.savez_compressed(a.out, **out)
    print(f"merge: {len(a.parts)} parts, {off} chunks, {len(out['pos'])} positions")


# ---------------------------------------------------------------- candidates

def select(r, stride):
    """indices of the scored positions kept at a stride (every stride-th of each chunk, starting at its first)."""
    return np.nonzero((r["pos"] - int(r["first"])) % stride == 0)[0] if stride > 1 else np.arange(len(r["pos"]))


def loom_input(a):
    r = np.load(a.ref)
    sel = select(r, a.stride)
    tok = r["tokens"]
    K = r["ids"].shape[1]
    with open(a.out, "wb") as f:
        f.write(struct.pack("<5i", tok.shape[0], int(r["n_ctx"]), int(r["first"]), K, len(sel)))
        f.write(np.ascontiguousarray(tok, dtype=np.int32).tobytes())
        rec = np.concatenate([r["chunk"][sel, None], r["pos"][sel, None], r["ids"][sel]], axis=1).astype(np.int32)
        f.write(rec.tobytes())
    print(f"loom-input: {len(sel)} positions (stride {a.stride}), {tok.shape[0]} chunks")


def cand_loom(a):
    r = np.load(a.ref)
    h = np.fromfile(a.inp, dtype=np.int32, count=5)
    n_pos, K = int(h[4]), int(h[3])
    rec = np.fromfile(a.inp, dtype=np.int32, offset=4 * (5 + h[0] * h[1])).reshape(n_pos, K + 2)
    d = np.fromfile(a.dump, dtype=np.float32)
    if d.size != n_pos * (K + 4):
        raise SystemExit(f"{a.dump}: {d.size} floats, expected {n_pos} x {K + 4} (kl_dump did not finish)")
    d = d.reshape(n_pos, K + 4)
    key = {(int(c), int(p)): i for i, (c, p) in enumerate(zip(r["chunk"], r["pos"]))}
    idx = np.array([key[(int(c), int(p))] for c, p in rec[:, :2]])
    np.savez_compressed(a.out, chunk=r["chunk"][idx], pos=r["pos"][idx], lq=d[:, :K], lq_rest=d[:, K],
                        argmax=d[:, K + 1].view(np.int32), lq_next=np.maximum(d[:, K + 2], d[:, K + 3] - 16.0), lq_max=d[:, K + 3])
    print(f"cand-loom: {n_pos} positions")


def cand_llama(a):
    r = np.load(a.ref)
    n_ctx, n_vocab, n_chunk, tokens, rows = read_base(a.base)
    if not np.array_equal(tokens, r["tokens"]):
        raise SystemExit("cand-llama: the candidate's tokens differ from the reference's (another tokenizer or text?)")
    lq, lr, am, ln, lm = [], [], [], [], []
    for c in range(n_chunk):
        lp = renorm(rows(c))
        m = r["chunk"] == c
        ids = r["ids"][m]
        q = np.take_along_axis(lp, ids, axis=1)
        lq.append(q.astype(np.float32))
        rest = 1 - np.exp(q).sum(1)
        lr.append(np.log(np.maximum(rest, 1e-30)).astype(np.float32))
        am.append(lp.argmax(1).astype(np.int32)); lm.append(lp.max(1).astype(np.float32))
        p = r["pos"][m]
        ln.append(next_lp(lp, tokens[c, p + 1]).astype(np.float32))
    np.savez_compressed(a.out, chunk=r["chunk"], pos=r["pos"], lq=np.concatenate(lq), lq_rest=np.concatenate(lr),
                        argmax=np.concatenate(am), lq_next=np.concatenate(ln), lq_max=np.concatenate(lm))
    print(f"cand-llama: {len(r['pos'])} positions")


# ---------------------------------------------------------------- scores

def per_position(r, c):
    """(kl [n], top1 agree [n], ref nll [n], cand nll [n]) on the candidate's positions."""
    key = {(int(ch), int(p)): i for i, (ch, p) in enumerate(zip(r["chunk"], r["pos"]))}
    idx = np.array([key[(int(ch), int(p))] for ch, p in zip(c["chunk"], c["pos"])])
    lp = r["lp"][idx].astype(np.float64)
    lq = np.maximum(c["lq"].astype(np.float64), -69.0)    # a token the candidate cannot emit at all: capped at e^-69
    p = np.exp(lp)
    rest = np.clip(1 - p.sum(1), 0, None)
    lrest = np.log(np.maximum(rest, 1e-30))
    lqr = np.maximum(c["lq_rest"].astype(np.float64), -69.0)
    kl = np.where(p > 0, p * (np.where(p > 0, lp, 0.0) - lq), 0.0).sum(1) + np.where(rest > 1e-12, rest * (lrest - lqr), 0.0)
    agree = c["argmax"] == r["ids"][idx, 0]
    return kl, agree, -r["lp_next"][idx].astype(np.float64), -c["lq_next"].astype(np.float64), idx, rest


def boot(fn, groups, n=1000, seed=0):
    """(lo, hi) 95 % bootstrap interval of fn over chunks resampled with replacement (positions in one chunk are not independent)."""
    rng = np.random.default_rng(seed)
    u = np.unique(groups)
    members = [np.nonzero(groups == g)[0] for g in u]
    v = []
    for _ in range(n):
        pick = np.concatenate([members[i] for i in rng.integers(0, len(u), len(u))])
        v.append(fn(pick))
    return float(np.quantile(v, .025)), float(np.quantile(v, .975))


def score(a):
    r = np.load(a.ref)
    c = np.load(a.cand)
    kl, agree, nll_r, nll_c, idx, rest = per_position(r, c)
    ch = c["chunk"]
    p99 = lambda x: float(np.quantile(x, .99))
    s = {"label": a.label or a.cand, "positions": int(len(kl)), "chunks": int(len(np.unique(ch))),
         "kl_mean": float(kl.mean()), "kl_mean_ci": boot(lambda i: kl[i].mean(), ch),
         "kl_p99": p99(kl), "kl_p99_ci": boot(lambda i: p99(kl[i]), ch),
         "kl_p999": float(np.quantile(kl, .999)), "kl_max": float(kl.max()),
         "top1": float(agree.mean()), "ppl": float(math.exp(nll_c.mean())), "ppl_ref": float(math.exp(nll_r.mean())),
         "ref_rest_mass_mean": float(rest.mean())}
    if a.base:
        b = np.load(a.base)
        kb, ab, _, nb, _, _ = per_position(r, b)
        bk = {(int(x), int(y)): i for i, (x, y) in enumerate(zip(b["chunk"], b["pos"]))}
        j = np.array([bk.get((int(x), int(y)), -1) for x, y in zip(c["chunk"], c["pos"])])
        if (j < 0).any():
            raise SystemExit("score --base: the base lacks some of the candidate's positions")
        kb, ab, nb = kb[j], ab[j], nb[j]
        s["vs_base"] = {"label": a.base_label or a.base,
                        "d_kl_mean": float(kl.mean() - kb.mean()), "d_kl_mean_ci": boot(lambda i: kl[i].mean() - kb[i].mean(), ch),
                        "d_kl_p99": p99(kl) - p99(kb), "d_kl_p99_ci": boot(lambda i: p99(kl[i]) - p99(kb[i]), ch),
                        "d_top1": float(agree.mean() - ab.mean()), "d_ppl": float(math.exp(nll_c.mean()) - math.exp(nb.mean()))}
    line = (f"KL {s['label']}: mean {s['kl_mean']:.5f} [{s['kl_mean_ci'][0]:.5f}, {s['kl_mean_ci'][1]:.5f}] "
            f"p99 {s['kl_p99']:.4f} [{s['kl_p99_ci'][0]:.4f}, {s['kl_p99_ci'][1]:.4f}] top1 {100 * s['top1']:.2f} % "
            f"PPL {s['ppl']:.4f} (ref {s['ppl_ref']:.4f}) n={s['positions']}")
    if a.base:
        v = s["vs_base"]
        line += (f" | vs {v['label']}: dmean {v['d_kl_mean']:+.5f} [{v['d_kl_mean_ci'][0]:+.5f}, {v['d_kl_mean_ci'][1]:+.5f}] "
                 f"dp99 {v['d_kl_p99']:+.4f} [{v['d_kl_p99_ci'][0]:+.4f}, {v['d_kl_p99_ci'][1]:+.4f}]")
    print(line)
    if a.json:
        json.dump(s, open(a.json, "w"), indent=1)


def verdict(a):
    """The gate (loom-kb topic benchmark, "KL accuracy gate"): PASS when the candidate's mean and p99 KL exceed the base's (the current card) by no more than
    the measured noise (--tol-mean, --tol-p99: the calibration's rounding-only spread), on the same positions."""
    from pkg_identity import pkg_hash   # the build identity gates.sh uses
    r, c, b = np.load(a.ref), np.load(a.cand), np.load(a.base)
    kc, _, _, _, _, _ = per_position(r, c)
    kb, _, _, _, _, _ = per_position(r, b)
    bk = {(int(x), int(y)): i for i, (x, y) in enumerate(zip(b["chunk"], b["pos"]))}
    j = np.array([bk[(int(x), int(y))] for x, y in zip(c["chunk"], c["pos"])])
    kb = kb[j]
    dm, dp = float(kc.mean() - kb.mean()), float(np.quantile(kc, .99) - np.quantile(kb, .99))
    ok = dm <= a.tol_mean and dp <= a.tol_p99
    v = {"verdict": "PASS" if ok else "FAIL", "pkg_hash": pkg_hash(a.pkg) if a.pkg else None, "ctx": int(r["n_ctx"]),
         "base": a.base_label or a.base, "positions": int(len(kc)), "kl_mean": float(kc.mean()), "kl_p99": float(np.quantile(kc, .99)),
         "base_kl_mean": float(kb.mean()), "base_kl_p99": float(np.quantile(kb, .99)), "d_kl_mean": dm, "d_kl_p99": dp,
         "tol_mean": a.tol_mean, "tol_p99": a.tol_p99}
    json.dump(v, open(a.out, "w"), indent=1)
    print(f"KLGATE {v['verdict']} d_mean {dm:+.2e} (tol {a.tol_mean:.1e}) d_p99 {dp:+.2e} (tol {a.tol_p99:.1e}) vs {v['base']}")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("pack"); p.add_argument("base"); p.add_argument("out"); p.add_argument("--k", type=int, default=128)
    p = sp.add_parser("merge"); p.add_argument("out"); p.add_argument("parts", nargs="+")
    p = sp.add_parser("loom-input"); p.add_argument("ref"); p.add_argument("out"); p.add_argument("--stride", type=int, default=1)
    p = sp.add_parser("cand-loom"); p.add_argument("ref"); p.add_argument("inp"); p.add_argument("dump"); p.add_argument("out")
    p = sp.add_parser("cand-llama"); p.add_argument("ref"); p.add_argument("base"); p.add_argument("out")
    p = sp.add_parser("score"); p.add_argument("ref"); p.add_argument("cand"); p.add_argument("--base"); p.add_argument("--json")
    p.add_argument("--label"); p.add_argument("--base-label")
    p = sp.add_parser("verdict"); p.add_argument("ref"); p.add_argument("cand"); p.add_argument("--base", required=True)
    p.add_argument("--pkg"); p.add_argument("--out", required=True); p.add_argument("--base-label")
    p.add_argument("--tol-mean", type=float, default=TOL_MEAN); p.add_argument("--tol-p99", type=float, default=TOL_P99)
    a = ap.parse_args(argv)
    if a.cmd == "verdict":
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
        sys.exit(verdict(a))
    {"pack": pack, "merge": merge, "loom-input": loom_input, "cand-loom": cand_loom, "cand-llama": cand_llama, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
