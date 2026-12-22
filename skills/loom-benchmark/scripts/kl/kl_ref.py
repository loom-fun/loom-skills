#!/usr/bin/env python3
"""KL accuracy gate: the f32 reference, the candidates' distributions at the same positions, and the scores (loom-kb topic benchmark, "KL accuracy gate").

The reference is llama.cpp's CPU backend on the GGUF's weights dequantized to f32 (kl_f32.py), f32 KV cache, no flash
attention: the quantized model's own math without an engine's rounding. llama-perplexity --kl-divergence-base writes its
full log-softmax rows (uint16 in a 16-nat window under the max: ~2.4e-4 nat steps; lower values clamp, < 1e-7 of mass);
`pack` keeps the top K tokens of every scored position. A candidate is scored on those K ids plus the rest as one bucket:

    KL(P || Q) ~= sum_{i in topK(P)} p_i (log p_i - log q_i) + p_rest (log p_rest - log q_rest)

which can only under-count the full KL (grouping never raises a divergence); `score` reports the reference's mass outside
the K ids so the bucket's share is visible.

  kl_ref.py pack BASE.bin OUT.npz --kind K --gguf MODEL [--k 128]   llama-perplexity base file -> reference npz
  kl_ref.py merge OUT.npz SHARD.npz ...                      shards -> one reference / candidate (chunks renumbered in order)
  kl_ref.py loom-input REF.npz OUT.bin [--stride S]          kl_dump's input (S: every S-th scored position of each chunk)
  kl_ref.py cand-loom REF.npz IN.bin DUMP.bin OUT.npz        kl_dump's output -> candidate npz
  kl_ref.py cand-llama REF.npz BASE.bin OUT.npz              another llama-perplexity base file (same tokens) -> candidate npz
  kl_ref.py score REF.npz CAND.npz [--base CAND0.npz] [--json OUT.json] [--label L]
  kl_ref.py calibrate REF_DIR --llama L.npz ... [--llama-short S.npz ...] --llama-settings "A;B;..." --card-decode D.npz
                    --card-prefill P.npz [--card-short S.npz] ...   REF_DIR/reference.json: per path tolerances, llama.cpp's worst
                                                             setting, the baseline; the waiver's gap cap
  kl_ref.py verdict REF_DIR CAND_DECODE BASE_DECODE CAND_PREFILL BASE_PREFILL [--cand-short S --card-short S] --pkg PKG
                    --gguf-sha H --card-label L --out V.json
                                                             the gate: PASS / FAIL (exit 0 / 1)
"""
import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys

import numpy as np


PREFILL_STRIDE = 32   # the prefill path is scored at every 32nd position of each chunk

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


def gguf_bos(path):
    """(tokenizer.ggml.bos_token_id, tokenizer.ggml.add_bos_token) of a GGUF, None for a missing key."""
    from gguf import GGUFReader
    f = GGUFReader(path).fields
    bos, add = f.get("tokenizer.ggml.bos_token_id"), f.get("tokenizer.ggml.add_bos_token")
    return (int(bos.contents()) if bos is not None else None), (bool(add.contents()) if add is not None else None)


def added_bos(tokens, gguf):
    """The BOS llama-perplexity put in front of the text, or None: its file's first token is that BOS exactly when it added one (llama.cpp's
    default for a GGUF without add_bos_token depends on the tokenizer, so the file decides; a GGUF that says otherwise stops the pack)."""
    bos, add = gguf_bos(gguf)
    has = bos is not None and int(tokens[0, 0]) == bos
    if add is not None and add != has:
        raise SystemExit(f"pack: {gguf} has add_bos_token {add}, but the text's first token is {int(tokens[0, 0])} (BOS id {bos})")
    return bos if has else None


def eval_tokens(tokens, bos):
    """The tokens llama-perplexity evaluated: with a BOS (added_bos) it puts it at position 0 of every chunk, while its file keeps the text's own
    token there (only chunk 0 of a text starts with BOS). An engine fed the file's tokens would run the other chunks on another first token."""
    if bos is None:
        return tokens
    tokens = tokens.copy()
    tokens[:, 0] = bos
    return tokens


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
    bos = added_bos(tokens, a.gguf)
    tokens = eval_tokens(tokens, bos)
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
                        lp=np.concatenate(lps), chunk=np.concatenate(chunk), pos=np.concatenate(pos), lp_next=np.concatenate(lpn),
                        kind=np.array(a.kind), **({} if bos is None else {"bos": np.int32(bos)}))
    r = np.load(a.out)
    rest = 1 - np.exp(r["lp"].astype(np.float64)).sum(1)
    print(f"pack: {len(r['pos'])} positions, K {K}; mass outside the top K: mean {rest.mean():.2e}, p99 {np.quantile(rest, .99):.2e}, max {rest.max():.2e}")


def merge(a):
    if a.refs:   # candidates scored shard by shard: each part against its shard, the result stamped with the merged reference
        if len(a.refs) != len(a.parts):
            raise SystemExit("merge --refs: one reference shard per part, in the same order")
        for part, ref in zip(a.parts, a.refs):
            if str(np.load(part)["ref_id"]) != ref_id(np.load(ref)):
                raise SystemExit(f"merge: {part} was not scored against {ref}")
        out = merge_parts(a.parts, drop=("ref_id",))
        out["ref_id"] = np.array(ref_id(merge_parts(a.refs)))
    else:
        out = merge_parts(a.parts)
    np.savez_compressed(a.out, **out)
    print(f"merge: {len(a.parts)} parts, {len(np.unique(out['chunk']))} chunks, {len(out['pos'])} positions")


SCALARS = ("n_ctx", "first", "n_vocab", "kind", "bos", "ref_id")


def merge_parts(paths, drop=()):
    parts = [{k: v for k, v in np.load(p).items() if k not in drop} for p in paths]
    out = {}
    for k in SCALARS:   # equal in every part (a reference's context and kind; the reference a candidate was scored against)
        vals = {str(p[k]) if k in p else None for p in parts}
        if len(vals) != 1:
            raise SystemExit(f"merge: parts differ in {k}: {sorted(map(str, vals))}")
        if k in parts[0]:
            out[k] = parts[0][k]
    off = 0
    cat = {}
    for p in parts:
        nch = p["tokens"].shape[0] if "tokens" in p else int(p["chunk"].max()) + 1
        for k, v in p.items():
            if k in SCALARS:
                continue
            cat.setdefault(k, []).append(v + off if k == "chunk" else v)
        off += nch
    out.update({k: np.concatenate(v) for k, v in cat.items()})
    return out


def ref_id(r):
    """The identity of a reference's scored positions and token ids: a candidate carries it, so it is only ever scored
    against the reference whose ids it was dumped at. The BOS a reference puts at position 0 of its chunks counts too: scores made against
    a reference without it ran on other tokens."""
    h = hashlib.sha256()
    if "bos" in r:
        h.update(b"bos" + np.int32(r["bos"]).tobytes())
    for k in ("chunk", "pos", "ids"):
        h.update(np.ascontiguousarray(r[k], dtype=np.int32).tobytes())
    return h.hexdigest()[:16]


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
                        argmax=d[:, K + 1].view(np.int32), lq_next=np.maximum(d[:, K + 2], d[:, K + 3] - 16.0), lq_max=d[:, K + 3],
                        ref_id=np.array(ref_id(r)))
    print(f"cand-loom: {n_pos} positions")


def cand_llama(a):
    r = np.load(a.ref)
    n_ctx, n_vocab, n_chunk, tokens, rows = read_base(a.base)
    if not np.array_equal(tokens[:, 1:], r["tokens"][:, 1:]):   # position 0: the reference has the BOS llama-perplexity evaluates (eval_tokens)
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
                        argmax=np.concatenate(am), lq_next=np.concatenate(ln), lq_max=np.concatenate(lm), ref_id=np.array(ref_id(r)))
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


# ---------------------------------------------------------------- the gate

# The gated paths and metrics. decode: every scored position of the long reference (1,025-2,047 tokens of context), teacher-forced
# one token at a time; prefill: every PREFILL_STRIDE-th of them, each a fresh prefill; short: the short-prompt set (short/: 64 chat
# prompts of ~32-1,024 tokens, the first answer position and the next 3), each a fresh prefill. p99.9 only where there are
# thousands of positions.
GATED = {"decode": ("kl_mean", "kl_p99", "kl_p999"), "prefill": ("kl_mean", "kl_p99"), "short": ("kl_mean", "kl_p99")}
STRIDE = {"decode": 1, "prefill": PREFILL_STRIDE, "short": 1}
GAP_QUANTILE = 0.999   # the waiver's cap: the gap llama.cpp's own settings reach against f32 once in 1,000 positions


def metrics(kl):
    return {"kl_mean": float(kl.mean()), "kl_p99": float(np.quantile(kl, .99)), "kl_p999": float(np.quantile(kl, .999)),
            "kl_max": float(kl.max()), "positions": int(len(kl))}


def load_ref_dir(d):
    """A committed reference: its shards, checked against SHA256SUMS, merged in shard order."""
    sums = {}
    for line in open(os.path.join(d, "SHA256SUMS")):
        h, name = line.split()
        sums[name.lstrip("*")] = h
    shards = sorted((f for f in os.listdir(d) if f.startswith("ref_shard") and f.endswith(".npz")),
                    key=lambda f: int(re.sub(r"\D", "", f) or 0))
    if not shards:
        raise ValueError(f"{d}: no ref_shard*.npz")
    for f in shards:
        if sums.get(f) != hashlib.sha256(open(os.path.join(d, f), "rb").read()).hexdigest():
            raise ValueError(f"{d}/{f}: sha256 differs from SHA256SUMS (or not listed)")
    r = merge_parts([os.path.join(d, f) for f in shards])
    if str(r.get("kind", "")) != "f32-cpu":
        raise ValueError(f"{d}: reference kind {str(r.get('kind', 'unknown'))!r}, not f32-cpu (only the f32 CPU reference can decide)")
    return r


def path_refs(ref_dir):
    """{path: reference} of a card's KL directory: decode and prefill on its shards, short on short/ when present."""
    r = load_ref_dir(ref_dir)
    out = {"decode": r, "prefill": r}
    sd = os.path.join(ref_dir, "short")
    if os.path.exists(os.path.join(sd, "SHA256SUMS")):
        out["short"] = load_ref_dir(sd)
    return out


def check_candidate(r, c, stride, what):
    """Problems that make a candidate unusable: scored against another reference, not every position, not normalized."""
    p = []
    if str(c.get("ref_id", "")) != ref_id(r):
        p.append(f"{what}: scored against another reference (ref_id {str(c.get('ref_id', 'none'))})")
    sel = select(r, stride)
    want = set(zip(r["chunk"][sel].tolist(), r["pos"][sel].tolist()))
    got = list(zip(c["chunk"].tolist(), c["pos"].tolist()))
    if len(got) != len(want) or set(got) != want:
        p.append(f"{what}: {len(set(got) & want)} of the reference's {len(want)} positions (stride {stride})")
    s = np.exp(c["lq"].astype(np.float64)).sum(1) + np.exp(c["lq_rest"].astype(np.float64))
    if np.abs(s - 1).max() > 1e-3:
        p.append(f"{what}: distributions not normalized (sum off by up to {np.abs(s - 1).max():.1e})")
    return p


def aligned_kl(r, c, b):
    kc = per_position(r, c)[0]
    kb = per_position(r, b)[0]
    bk = {(int(x), int(y)): i for i, (x, y) in enumerate(zip(b["chunk"], b["pos"]))}
    return kc, kb[np.array([bk[(int(x), int(y))] for x, y in zip(c["chunk"], c["pos"])])]


def subset(r, c, stride):
    """The candidate restricted to the reference's positions at STRIDE (a full llama.cpp candidate scored on the prefill sample)."""
    sel = select(r, stride)
    want = set(zip(r["chunk"][sel].tolist(), r["pos"][sel].tolist()))
    m = np.array([(int(x), int(y)) in want for x, y in zip(c["chunk"], c["pos"])])
    return {k: (v[m] if getattr(v, "ndim", 0) >= 1 and len(v) == len(m) else v) for k, v in c.items()}


def flip_gaps(r, c):
    """Per position: how much less likely, under the reference, the candidate's top token is than the reference's (0 where they
    agree; an id outside the reference's top K counts as its K-th log-prob, a lower bound)."""
    key = {(int(ch), int(p)): i for i, (ch, p) in enumerate(zip(r["chunk"], r["pos"]))}
    idx = np.array([key[(int(ch), int(p))] for ch, p in zip(c["chunk"], c["pos"])])
    lp, ids = r["lp"][idx].astype(np.float64), r["ids"][idx]
    hit = ids == c["argmax"][:, None]
    pick = np.where(hit.any(1), lp[np.arange(len(idx)), hit.argmax(1)], lp.min(1))
    return lp.max(1) - pick


def calibrate(a):
    """reference.json for a card's KL directory, per path (decode, prefill, short): llama.cpp's scores in each legitimate setting
    on that path's own positions; the tolerance = their spread (max - min); llama.cpp's worst value of each metric (the anchor:
    no build may be less accurate than llama.cpp by more than the tolerance); the card's scores at calibration (the baseline).
    Plus the waiver's cap: the largest gap llama.cpp reaches against f32 at GAP_QUANTILE of the decode positions, worst setting."""
    refs = path_refs(a.ref_dir)
    settings = a.llama_settings.split(";")
    if len(settings) != len(a.llama):
        raise SystemExit("calibrate: one --llama-settings entry (';'-separated) per --llama file")
    if ("short" in refs) != bool(a.llama_short):
        raise SystemExit("calibrate: --llama-short (one file per setting) goes with a short/ reference, and only then")
    if a.llama_short and len(a.llama_short) != len(settings):
        raise SystemExit("calibrate: one --llama-short file per --llama-settings entry")
    cards = {"decode": a.card_decode, "prefill": a.card_prefill, "short": a.card_short}
    paths, gapq = {}, {}
    for path in [p for p in GATED if p in refs]:
        r, stride = refs[path], STRIDE[path]
        per = {}
        for name, f in zip(settings, a.llama_short if path == "short" else a.llama):
            c = dict(np.load(f))
            if path == "prefill":
                c = subset(r, c, stride)
            bad = check_candidate(r, c, stride, f"llama.cpp {name} ({path})")
            if bad:
                raise SystemExit("calibrate: " + "; ".join(bad))
            per[name] = metrics(per_position(r, c)[0])
            if path == "decode":
                gapq[name] = float(np.quantile(flip_gaps(r, c), GAP_QUANTILE))
        if not cards[path]:
            raise SystemExit(f"calibrate: --card-{path} is required")
        c = dict(np.load(cards[path]))
        bad = check_candidate(r, c, stride, f"card {path}")
        if bad:
            raise SystemExit("calibrate: " + "; ".join(bad))
        ms = GATED[path] + ("kl_max",)
        paths[path] = {"stride": stride, "positions": int(len(select(r, stride))), "ref_id": ref_id(r),
                       "tolerance": {m: max(v[m] for v in per.values()) - min(v[m] for v in per.values()) for m in GATED[path]},
                       "llama_worst": {m: max(v[m] for v in per.values()) for m in ms},
                       "llama": per, "baseline": metrics(per_position(r, c)[0])}
    r = refs["decode"]
    meta = {"kind": "f32-cpu", "ctx": int(r["n_ctx"]), "first": int(r["first"]), "positions": int(len(r["pos"])),
            "k": int(r["ids"].shape[1]), "ref_id": ref_id(r), "max_ref_mass": float(np.exp(r["lp"].astype(np.float64)).sum(1).max()),
            "gguf": a.gguf, "gguf_sha256": a.gguf_sha, "gguf_source": a.gguf_source, "llamacpp": a.llamacpp, "device": a.device,
            "llama_settings": settings, "baseline_label": a.card_label, "paths": paths,
            "waive_gap_max": max(gapq.values()), "waive_gap_from": gapq, "waive_gap_quantile": GAP_QUANTILE}
    json.dump(meta, open(os.path.join(a.ref_dir, "reference.json"), "w"), indent=1)
    for path, x in paths.items():
        print(f"calibrate {path}: " + ", ".join(f"{m} tolerance {x['tolerance'][m]:.4g} llama.cpp worst {x['llama_worst'][m]:.4g} "
                                               f"card {x['baseline'][m]:.4g}" for m in GATED[path]))
    print(f"calibrate: waiver cap {meta['waive_gap_max']:.3f} nats (llama.cpp's gap against f32 at p{100 * GAP_QUANTILE:g})")


def verdict(a):
    """The gate (loom-kb topic benchmark, "KL accuracy gate"). PASS when, on every path the reference has (decode, prefill and the
    short-prompt set), each gated metric of the candidate is no more than the path's tolerance above (1) the base build's (the live
    card, paired on the same positions), (2) the baseline recorded at calibration (so small moves cannot add up over promotions)
    and (3) llama.cpp's worst setting (Loom is never allowed to be less accurate than llama.cpp). Anything that makes the
    comparison unsound is a FAIL."""
    from pkg_identity import pkg_hash   # the build identity gates.sh uses
    v = {"verdict": "FAIL", "reasons": [], "over": [], "pkg_hash": pkg_hash(a.pkg), "card": a.card_label, "ref_dir": a.ref_dir}
    try:
        refs = path_refs(a.ref_dir)
        meta = json.load(open(os.path.join(a.ref_dir, "reference.json")))
    except (OSError, ValueError) as e:
        v["reasons"].append(f"no calibrated f32 reference: {e}")
        meta, refs = None, None
    if meta is not None:
        v.update(ref_kind=meta.get("kind"), ctx=meta["ctx"], first=meta["first"], waive_gap_max=meta.get("waive_gap_max"))
        paths = meta.get("paths") or {}
        if meta.get("kind") != "f32-cpu" or set(paths) != set(refs) or meta.get("waive_gap_max") is None:
            v["reasons"].append("reference.json is not calibrated for every path of the reference (kind f32-cpu, tolerances, waiver cap)")
        for path, r in refs.items():
            if paths.get(path, {}).get("ref_id") != ref_id(r):
                v["reasons"].append(f"reference.json was calibrated on other {path} positions")
            if np.exp(r["lp"].astype(np.float64)).sum(1).max() > 1 + 1e-3:
                v["reasons"].append(f"{path} reference distributions sum above 1")
        if a.gguf_sha != meta.get("gguf_sha256"):
            v["reasons"].append(f"the package's GGUF sha256 {a.gguf_sha[:12]} is not the reference's {str(meta.get('gguf_sha256'))[:12]}")
    files = {"decode": (a.cand_decode, a.card_decode), "prefill": (a.cand_prefill, a.card_prefill), "short": (a.cand_short, a.card_short)}
    if not v["reasons"]:
        v["positions"] = {}
        for path, r in refs.items():
            cf, bf = files[path]
            if not cf or not bf or cf == "-" or bf == "-":
                v["reasons"].append(f"{path}: no candidate or base scores")
                continue
            P, stride = meta["paths"][path], STRIDE[path]
            c, b = dict(np.load(cf)), dict(np.load(bf))
            bad = check_candidate(r, c, stride, f"candidate {path}") + check_candidate(r, b, stride, f"base {path}")
            if bad:
                v["reasons"] += bad
                continue
            kc, kb = aligned_kl(r, c, b)
            mc, mb = metrics(kc), metrics(kb)
            v[path] = {"candidate": mc, "base": mb, "llama_worst": P["llama_worst"], "tolerance": P["tolerance"]}
            v["positions"][path] = mc["positions"]
            for m in GATED[path]:
                t = P["tolerance"][m]
                for key, what, ref_v in (("base", "the base build's", mb[m]), ("baseline", "the baseline's", P["baseline"][m]),
                                         ("llama_worst", "llama.cpp's worst setting's", P["llama_worst"][m])):
                    if mc[m] - ref_v > t:
                        v["over"].append({"path": path, "metric": m, "value": mc[m], "anchor": key, "anchor_value": ref_v, "tolerance": t})
                        v["reasons"].append(f"{path} {m} {mc[m]:.4g} is {mc[m] - ref_v:+.3g} over {what} {ref_v:.4g} (tolerance {t:.3g})")
        v["verdict"] = "FAIL" if v["reasons"] else "PASS"
    json.dump(v, open(a.out, "w"), indent=1)
    d = v.get("decode", {})
    print(f"KLGATE {v['verdict']}" + (f" decode mean {d['candidate']['kl_mean']:.5f} (base {d['base']['kl_mean']:.5f}, "
                                      f"llama.cpp worst {d['llama_worst']['kl_mean']:.5f})" if d else "")
          + ("; " + "; ".join(v["reasons"]) if v["reasons"] else ""))
    return 0 if v["verdict"] == "PASS" else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("pack"); p.add_argument("base"); p.add_argument("out"); p.add_argument("--k", type=int, default=128)
    p.add_argument("--kind", required=True, choices=("f32-cpu", "llama-gpu"))
    p.add_argument("--gguf", required=True, help="the model: its BOS goes to position 0 of every chunk when its tokenizer adds one, as llama-perplexity evaluates it")
    p = sp.add_parser("merge"); p.add_argument("out"); p.add_argument("parts", nargs="+"); p.add_argument("--refs", nargs="+")
    p = sp.add_parser("loom-input"); p.add_argument("ref"); p.add_argument("out"); p.add_argument("--stride", type=int, default=1)
    p = sp.add_parser("cand-loom"); p.add_argument("ref"); p.add_argument("inp"); p.add_argument("dump"); p.add_argument("out")
    p = sp.add_parser("cand-llama"); p.add_argument("ref"); p.add_argument("base"); p.add_argument("out")
    p = sp.add_parser("score"); p.add_argument("ref"); p.add_argument("cand"); p.add_argument("--base"); p.add_argument("--json")
    p.add_argument("--label"); p.add_argument("--base-label")
    p = sp.add_parser("calibrate"); p.add_argument("ref_dir"); p.add_argument("--llama", nargs="+", required=True)
    p.add_argument("--llama-short", nargs="+"); p.add_argument("--card-short")
    p.add_argument("--llama-settings", required=True); p.add_argument("--card-decode", required=True); p.add_argument("--card-prefill", required=True)
    p.add_argument("--card-label", required=True); p.add_argument("--gguf", required=True); p.add_argument("--gguf-sha", required=True)
    p.add_argument("--gguf-source", required=True); p.add_argument("--llamacpp", required=True)
    p.add_argument("--device", required=True, help="the GPU llama.cpp's settings were measured on (card_lib.GPUS key, e.g. strix-halo)")
    p = sp.add_parser("verdict"); p.add_argument("ref_dir"); p.add_argument("cand_decode"); p.add_argument("card_decode")
    p.add_argument("cand_prefill"); p.add_argument("card_prefill"); p.add_argument("--cand-short"); p.add_argument("--card-short")
    p.add_argument("--pkg", required=True)
    p.add_argument("--gguf-sha", required=True); p.add_argument("--card-label", required=True); p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "verdict":
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
        sys.exit(verdict(a))
    {"calibrate": calibrate, "pack": pack, "merge": merge, "loom-input": loom_input, "cand-loom": cand_loom, "cand-llama": cand_llama, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
