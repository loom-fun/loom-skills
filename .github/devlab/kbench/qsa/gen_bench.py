#!/usr/bin/env python3
"""Generate the qsa kbench suite: the QSA sparse-attention kernels of starter/gen_qsa.py (indexer 4 x 128, blocks of 4, top 512
blocks + tail; 16 query heads, 2 KV heads, head_dim 256, hidden 2048) against a float64 numpy reference of llama.cpp's qwen4exp
math, and timed against the dense attention at 8k and 32k.

usage: gen_bench.py ROOT OUTDIR VARIANT   VARIANT: strix (gfx11 header, dense prefill = gen_flash2s.py's gfx11 kernel) or r9700
(gfx12 header, its gfx12 twin). Writes bench_{dec,pf}{8k,32k}.loom and test.loom.

test.loom (loom-test, every case must pass):
  plan     qsa_plan on a mixed pass (rows, short and long runs, dense and sparse positions, a dead token): qsa_info and counts exact
  proj     qsa_index_k (random x / BF16 weights, a dead token) into the indexer cache; qsa_index_q of a listed subset
  pool     qsa_index_pool at positions near 200000 (RoPE precision), random raw keys and norm weights
  chain    a three-pass sequence over one paged row: positions 0..2047 (cache only), 2048..2599 (a prefill run: whole path) and
           2600..2603 (a decode run: split-K path; scores on the (token, chunk) grid); pass b's aligned 16-token groups
           take the union / WMMA tile path, its last 8 tokens the whole path; the selections exact (scores well separated by construction, a stretch of
           exactly-zero ties broken by the lowest block index), outputs and the indexer cache close
test_mrope.loom (loom-test): the M-RoPE kernels (cfg mrope: IMRoPE sections [11, 11, 10, 0], image input)
  mr_chain two passes over one row: a media epoch (input records carry (t, h, w): text, a 4 x 5 image, text, a 1 x 5 image
           whose last token opens a block) through qsa_index_k's tiled path, then a text epoch (span offset table) through its
           GEMV path; qsa_index_pool closes blocks that mix text and image and one opened in the earlier pass (the first
           member's (t, h, w) stored in its row); qsa_qprep of listed tokens of both passes
bench_<shape>.loom (loom-benchmark; kernels renamed k_*): per context 8k / 32k, a 4-token decode step and a 1024-token prefill
chunk at the context's end, dense (published g_attention_split + combine / gen_flash2s.py whole-tile flash) vs QSA (every per-layer QSA kernel)."""
import importlib.util
import json
import math
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.abspath(os.path.join(HERE, "../../../.."))
STARTER = os.path.join(ROOT, "skills", "loom-port-llm", "starter")
spec = importlib.util.spec_from_file_location("gen_qsa", os.path.join(STARTER, "gen_qsa.py"))
gq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gq)

CFG = {"hidden": 2048, "heads": 16, "kv_heads": 2, "head_dim": 256, "rope_dims": 64, "rope_theta": 1.0e7, "rms_eps": 1e-6,
       "layers": 40, "attn_gate": True,
       "arch_meta": {"attention.indexer.head_count": 4, "attention.indexer.key_length": 128, "attention.indexer.top_k": 2048,
                     "attention.compress_ratios": [4 if (i + 1) % 4 == 0 else 0 for i in range(40)]}}
GEO = gq.Geo(CFG)
H, QH, KVH, D, IH, ID, KP, TOPB, NSEL = GEO.H, GEO.QH, GEO.KVH, GEO.D, GEO.IH, GEO.ID, GEO.KP, GEO.TOPB, GEO.NSEL
QD = QH * D
HALF = GEO.POS_BYTES // 2          # f16 per arena position
IPLANE, IHALF = 2, 1               # tests: layer 0 (K plane 0, V plane 1), indexer plane 2, second half
IOFF = IHALF * GEO.IROW // 2       # f16 offset of the indexer row within a position (raw, then pooled at + ID)
HEADS = {"strix": "amdgpu.target<gfx11-generic> @w32 {subgroup_size = 32}\n\n",
         "r9700": "amdgpu.target<gfx12-generic> @rdna4 {subgroup_size = 32}\n\n"}
OUT = None
TWIN = {"strix": ("rdna3", "qsa_attend_tiles", "qsa_select_tiles_kt"), "r9700": ("rdna4", "qsa_attend_tiles_rdna4", "qsa_select_tiles_kt_rdna4")}
US = gq.ustride(GEO)


def save(name, a):
    np.save(os.path.join(OUT, name + ".npy"), np.ascontiguousarray(a))


def tt(shape, dt):
    return "tensor<" + "x".join(str(s) for s in shape) + "x" + dt + ">"


def bf16_bits(a):
    """f32 -> BF16 (round to nearest even) as int16 bits, and the BF16 values as f64."""
    u = np.asarray(a, np.float32).view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return r.view(np.int16), (r.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


# ---------------------------------------------------------------------------------------------------------------------
# reference (llama.cpp qwen4exp: build_qsa_sel / set_input_kpool / lightning indexer / build_attn_qsa)

INV = np.array(GEO.inv_freq(), np.float32)


def rope(v, pos):
    """NeoX RoPE of v [.., ID] at integer position POS (dims 0..RD-1 in pairs (i, i + RD/2)), angle in f32 as llama.cpp."""
    ang = (np.float32(pos) * INV).astype(np.float64)
    c, s = np.cos(ang), np.sin(ang)
    h = GEO.RD // 2
    o = v.astype(np.float64).copy()
    a, b = v[..., :h].astype(np.float64), v[..., h:2 * h].astype(np.float64)
    o[..., :h] = a * c - b * s
    o[..., h:2 * h] = b * c + a * s
    return o


def rms(v, w):
    v = v.astype(np.float64)
    return v / np.sqrt((v * v).mean(-1, keepdims=True) + GEO.EPS) * w


def pooled_key(raw, first, kn, ropef=None):
    """raw [KP, ID] f16 -> the block's pooled key (f16). ROPEF: another rotation (mrope_rope with the first member's (t, h, w))."""
    m = raw[0].astype(np.float32)
    for i in range(1, KP):
        m = m + raw[i].astype(np.float32)
    m = m * np.float32(1.0 / KP)
    return (ropef or rope)(rms(m, kn), first).astype(np.float16)


def mrope_rope(v, thw, sections=(11, 11, 10, 0)):
    """IMRoPE (llama.cpp ggml rope_multi, imrope) of v [.., ID] at (t, h, w): pair i rotates at h if i % 3 == 1 and i < 3 s1, at w
    if i % 3 == 2 and i < 3 s2, else at t; NeoX pairs (i, i + RD/2), angle in f32."""
    t, h, w = thw
    i = np.arange(GEO.RD // 2)
    sec = i % sum(sections)
    pos = np.where((sec % 3 == 1) & (sec < 3 * sections[1]), h, np.where((sec % 3 == 2) & (sec < 3 * sections[2]), w, t))
    ang = (pos.astype(np.float32) * INV).astype(np.float64)
    c, s = np.cos(ang), np.sin(ang)
    hh = GEO.RD // 2
    o = v.astype(np.float64).copy()
    a, b = v[..., :hh].astype(np.float64), v[..., hh:2 * hh].astype(np.float64)
    o[..., :hh] = a * c - b * s
    o[..., hh:2 * hh] = b * c + a * s
    return o


def select(q, pooled, nv):
    """q [IH, ID] f64 (normed, roped), pooled [nb, ID] f16 -> ascending selected block indices (all when nv <= TOPB)."""
    kb = pooled[:nv].astype(np.float64)
    sc = (np.maximum(q @ kb.T, 0.0) / math.sqrt(ID)).sum(0)
    if nv <= TOPB:
        return np.arange(nv), sc
    order = sorted(range(nv), key=lambda b: (-sc[b], b))
    return np.sort(np.array(order[:TOPB])), sc


def attend(q, kk, vv, pos, sel, gate):
    """q [QH, D] f32, kk / vv [positions, KVH, D] f16 -> gated output [QH, D] over the selected blocks and the tail."""
    nv = (pos + 1) // KP
    keys = np.concatenate([np.arange(b * KP, b * KP + KP) for b in sel] + [np.arange(nv * KP, pos + 1)])
    o = np.zeros((QH, D))
    for h in range(QH):
        kv = h // (QH // KVH)
        sc = kk[keys, kv].astype(np.float64) @ q[h].astype(np.float64) * GEO.SCALE
        p = np.exp(sc - sc.max())
        o[h] = (p @ vv[keys, kv].astype(np.float64)) / p.sum()
    return o / (1 + np.exp(-gate.astype(np.float64)))


# ---------------------------------------------------------------------------------------------------------------------
# paged arena (one or more rows)

class Arena:
    def __init__(self, ctx, rows, rng, pool=None, kv=True):
        self.ctx, self.blocks = ctx, -(-ctx // 16)
        self.pool = pool or 16 * self.blocks * rows
        npg = self.pool // 16
        self.a = np.zeros((3, self.pool, HALF), np.float16)
        perm = rng.permutation(npg)
        self.map = np.zeros((rows, self.blocks), np.int32)
        for r in range(rows):
            n = min(self.blocks, npg // rows)
            self.map[r, :n] = perm[r * n:(r + 1) * n]
        self.orig = np.zeros(10 * rows + rows * self.blocks, np.int32)
        for r in range(rows):
            self.orig[10 * r + 8] = 4 * (10 * rows + r * self.blocks)
        self.orig[10 * rows:] = self.map.reshape(-1)
        if kv:
            self.a[:2] = rng.uniform(-1, 1, (2, self.pool, HALF)).astype(np.float16)

    def slot(self, row, pos):
        return self.map[row, pos // 16] * 16 + pos % 16

    def kv(self, row, n):
        """K, V of positions 0..n-1 of ROW as [n, KVH, D]."""
        s = np.array([self.slot(row, p) for p in range(n)])
        return self.a[0, s, :KVH * D].reshape(n, KVH, D), self.a[1, s, :KVH * D].reshape(n, KVH, D)

    def irow(self, row, pos):
        return self.a[IPLANE, self.slot(row, pos), IOFF:IOFF + 2 * ID]


def info_of(spans, dead=()):
    rows = []
    for r, p0, n in spans:
        rows += [[r, p0 + i, 1, 0] for i in range(n)]
    info = np.array(rows, np.int32)
    for d in dead:
        info[d, 2] = 0
    return info


def tiled_of(info):
    """Tokens of qsa_plan's 16-token tiles (aligned groups of one row at consecutive sparse positions)."""
    sparse = (info[:, 2] != 0) & (info[:, 1] >= NSEL)
    tiled = np.zeros(len(info), bool)
    for k in range(len(info) // 16):
        g = info[16 * k:16 * k + 16]
        if sparse[16 * k:16 * k + 16].all() and (g[:, 0] == g[0, 0]).all() and (g[:, 1] == g[0, 1] + np.arange(16)).all():
            tiled[16 * k:16 * k + 16] = True
    return tiled


def plan_ref(info):
    """(qsa_info, counts) of qsa_plan."""
    q = info.copy()
    sparse = (info[:, 2] != 0) & (info[:, 1] >= NSEL)
    q[sparse, 2] = 0
    tiled = tiled_of(info)
    n_whole = n_split = 0
    for t in np.nonzero(sparse)[0]:
        n = 0
        for d, rng_ in ((-1, range(1, 9)), (1, range(1, 9))):
            for k in rng_:
                u = t + d * k
                if not (0 <= u < len(info)) or info[u, 0] != info[t, 0] or info[u, 1] != info[t, 1] + d * k or info[u, 2] == 0:
                    break
                n += 1
        if not tiled[t]:
            n_whole += n >= 8
            n_split += n < 8
    ns = int(sparse.sum())
    return q, np.array([ns, n_split, n_whole, int(tiled.sum()) // 16], np.int32), sparse


# ---------------------------------------------------------------------------------------------------------------------
# launches

class Case:
    """Text of one check.case with typed tensor names."""

    def __init__(self, name):
        self.name, self.lines, self.types = name, [], {}

    def lit(self, n, v, ty="index"):
        self.lines.append(f"  %{n} = check.literal value({v}) : {ty}")
        self.types[n] = ty

    def npy(self, n, path, ty):
        self.lines.append(f'  %{n} = check.file.read.npy path("{path}.npy") : {ty}')
        self.types[n] = ty

    def fill(self, n, v, ty):
        self.lines.append(f"  %{n} = check.generate.fill value({v}) : {ty}")
        self.types[n] = ty

    def launch(self, k, grid, args):
        tys = ", ".join(self.types[a] for a in args)
        self.lines.append(f"  kernel.launch @{k}[%{grid}]({', '.join('%' + a for a in args)}) : [index]({tys})")

    def equal(self, a, path):
        self.npy(a + "_e", path, self.types[a])
        self.lines.append(f"  check.expect.equal actual(%{a}) expected(%{a}_e) : {self.types[a]}")

    def close(self, a, path, atol, rtol):
        self.npy(a + "_e", path, self.types[a])
        ty = self.types[a]
        self.lines.append(f"  check.expect.approximate actual(%{a}) expected(%{a}_e) atol({atol:.1e}) rtol({rtol:.1e}) nan(different) : {ty}, {ty}")

    def text(self, bench=False):
        t = f"check.case public @{self.name} {{\n" + "\n".join(self.lines) + "\n  check.return\n}\n"
        return t + (f"check.benchmark<@{self.name}> @{self.name}_bm\n" if bench else "")


def setup_pass(c, p, t, info, x=None):
    """Literals and buffers of one pass P (T tokens; INFO / X: npy names)."""
    c.lit(f"{p}t", t)
    c.npy(f"{p}info", info, tt((t, 4), "i32"))
    c.fill(f"{p}qinfo", 0, tt((t, 4), "i32"))
    c.fill(f"{p}lists", -1, tt((3, t), "i32"))
    c.fill(f"{p}counts", 0, tt((4,), "i32"))
    c.fill(f"{p}tiles", 0, tt((t,), "i32"))
    if x is not None:
        c.npy(f"{p}x", x, tt((t, H), "f32"))


def common_lits(c, ctx, pool):
    c.lit("ctx", ctx)
    c.lit("pool", pool)
    c.lit("iplane", IPLANE)
    c.lit("ihalf", IHALF)
    c.lit("layer", 0)


def qsa_pass(c, p, t, counts, twin, q=None, gate=None, info=None):
    """Every per-layer QSA kernel of pass P (counts: numpy [all, split, whole, tiles]) as gen_qsa's program launches them;
    TWIN: the runner's (rdna3|rdna4, qsa_attend_tiles kernel, qsa_select_tiles kernel)."""
    T = f"{p}t"
    c.launch("qsa_plan", T, [T, f"{p}info", f"{p}qinfo", f"{p}lists", f"{p}counts", f"{p}tiles"])
    c.launch("qsa_index_k", T, [T, "ctx", "pool", "iplane", "ihalf", f"{p}x", "wk", f"{p}info", "orig", "arena"])
    c.launch("qsa_index_pool", T, [T, "ctx", "pool", "iplane", "ihalf", "kn", f"{p}info", "orig", "arena"])
    if counts[0] == 0:
        return
    c.lit(f"{p}n0", int(counts[0]))
    c.fill(f"{p}qraw", 0.0, tt((t, IH * ID), "f32"))
    c.fill(f"{p}sel", -1, tt((t, TOPB), "i32"))
    c.launch("qsa_index_q_kt", f"{p}n0", [T, f"{p}counts", f"{p}lists", f"{p}x", "wq", f"{p}qraw"])
    c.launch("qsa_qprep_kt", f"{p}n0", [T, f"{p}counts", f"{p}lists", f"{p}info", "qn", f"{p}qraw"])
    sc_args = [T, "ctx", "pool", "iplane", "ihalf", f"{p}counts", f"{p}lists", f"{p}qraw", f"{p}info", "orig", "arena", "scores"]
    c.launch("qsa_score_chunk", "ctx", sc_args)
    c.launch("qsa_topk_kt", f"{p}n0", sc_args + [f"{p}sel"])
    if counts[3]:
        c.lit(f"{p}n3", int(counts[3]))
        c.launch(twin[2], f"{p}n3", [T, "ctx", "pool", "iplane", "ihalf", f"{p}counts", f"{p}tiles", f"{p}qraw", f"{p}info", "orig",
                                     "arena", f"{p}sel"])
    c.npy(f"{p}q", q or f"{p}_q", tt((t, QD), "f32"))
    c.npy(f"{p}gate", gate or f"{p}_gate", tt((t, QD), "f32"))
    c.fill(f"{p}o", 0.0, tt((t, QD), "f32"))
    if counts[1]:
        c.lit(f"{p}n1", int(counts[1]))
        c.fill(f"{p}pacc", 0.0, tt((t, QH, gq.SPLITS, 32, GEO.DL), "f32"))
        c.fill(f"{p}pml", 0.0, tt((t, QH, gq.SPLITS, 2), "f32"))
        c.launch("qsa_attend_split_kt", f"{p}n1", [T, "ctx", "pool", "layer", f"{p}counts", f"{p}lists", f"{p}sel", f"{p}q",
                                                    f"{p}info", "orig", "arena", f"{p}pacc", f"{p}pml"])
        c.launch("qsa_attend_combine_kt", f"{p}n1", [T, f"{p}counts", f"{p}lists", f"{p}pacc", f"{p}pml", f"{p}gate", f"{p}o"])
    if counts[2]:
        c.lit(f"{p}n2", int(counts[2]))
        c.launch("qsa_attend_whole_kt", f"{p}n2", [T, "ctx", "pool", "layer", f"{p}counts", f"{p}lists", f"{p}sel", f"{p}q",
                                                    f"{p}info", "orig", "arena", f"{p}gate", f"{p}o"])
    if counts[3]:
        c.lit(f"{p}sliding", 0, "i32")
        c.fill(f"{p}ulist", 0, tt((t // gq.PACK, US), "i32"))
        c.launch("qsa_union_kt", f"{p}n3", [T, "ctx", f"{p}counts", f"{p}tiles", f"{p}info", f"{p}sel", "scores", f"{p}ulist"])
        c.launch(twin[1], T, [T, "layer", f"{p}sliding", "ctx", "pool", f"{p}q", f"{p}gate", f"{p}info", f"{p}tiles", f"{p}ulist",
                           "orig", "arena", f"{p}o"])


def weights(c, wk_name="wk", wq_name="wq", kn="kn", qn="qn"):
    c.npy("wk", wk_name, tt((ID, H), "i16"))
    c.npy("wq", wq_name, tt((IH * ID, H), "i16"))
    c.npy("kn", kn, tt((ID,), "f32"))
    c.npy("qn", qn, tt((ID,), "f32"))


# ---------------------------------------------------------------------------------------------------------------------
# tests

def t_plan(rng):
    spans = [(0, 2040, 20), (1, 3000, 4), (2, 5000, 1), (3, 100, 4), (4, 4000, 3), (5, 2049, 8), (6, 2051, 9), (7, 3000, 40),
             (8, 2040, 32)]
    info = info_of(spans, dead=[38])
    qinfo, counts, _ = plan_ref(info)
    save("pl_info", info); save("pl_qinfo", qinfo); save("pl_counts", counts)
    c = Case("t_plan")
    t = len(info)
    setup_pass(c, "a", t, "pl_info")
    c.launch("qsa_plan", "at", ["at", "ainfo", "aqinfo", "alists", "acounts", "atiles"])
    c.equal("aqinfo", "pl_qinfo")
    c.equal("acounts", "pl_counts")
    assert counts[1] and counts[2] and counts[3] == 1, counts
    return c


def t_proj(rng, dec=False):
    """index_k of 37 tokens (two rows, one dead) and index_q of 5 listed tokens (the GEMV path); DEC: index_k of 6
    tokens and index_q of all 6 (GEMV paths; t_chain covers the tiled ones); random x and weights."""
    ctx = 64
    pf = "pd_" if dec else "pj_"
    ar = Arena(ctx, 2, rng)
    info = info_of([(0, 44, 4), (1, 9, 2)], dead=[1]) if dec else info_of([(0, 3, 20), (1, 40, 17)], dead=[7])
    t = len(info)
    x = rng.standard_normal((t, H)).astype(np.float32)
    wk_b, wk = bf16_bits(rng.standard_normal((ID, H)) * 0.05)
    wq_b, wq = bf16_bits(rng.standard_normal((IH * ID, H)) * 0.05)
    save(f"{pf}x", x); save(f"{pf}wk", wk_b); save(f"{pf}wq", wq_b); save(f"{pf}info", info); save(f"{pf}orig", ar.orig)
    save(f"{pf}arena", ar.a.reshape(-1))
    k = x.astype(np.float64) @ wk.T
    for i, (r, p, live, _) in enumerate(info):
        if live:
            ar.a[IPLANE, ar.slot(r, p), IOFF:IOFF + ID] = k[i].astype(np.float16)
    save(f"{pf}arena_e", ar.a.reshape(-1))
    nq = t if dec else 5
    lst = np.full((3, t), -1, np.int32)
    lst[0, :nq] = [4, 0, 5, 2, 1, 3] if dec else [33, 2, 17, 5, 30]
    cnt = np.array([nq, 0, 0, 0], np.int32)
    save(f"{pf}lists", lst); save(f"{pf}counts", cnt)
    qr = np.zeros((t, IH * ID), np.float32)
    qv = x.astype(np.float64) @ wq.T
    qr[lst[0, :nq]] = qv[lst[0, :nq]]
    save(f"{pf}qraw_e", qr)
    c = Case("t_projd" if dec else "t_proj")
    c.lit("t", t); c.lit("ctx", ctx); c.lit("pool", ar.pool); c.lit("iplane", IPLANE); c.lit("ihalf", IHALF); c.lit("n", nq)
    c.npy("x", f"{pf}x", tt((t, H), "f32"))
    c.npy("wk", f"{pf}wk", tt((ID, H), "i16"))
    c.npy("wq", f"{pf}wq", tt((IH * ID, H), "i16"))
    c.npy("info", f"{pf}info", tt((t, 4), "i32"))
    c.npy("orig", f"{pf}orig", tt(ar.orig.shape, "i32"))
    c.npy("arena", f"{pf}arena", tt((ar.a.size,), "f16"))
    c.npy("lists", f"{pf}lists", tt((3, t), "i32"))
    c.npy("counts", f"{pf}counts", tt((4,), "i32"))
    c.fill("qraw", 0.0, tt((t, IH * ID), "f32"))
    c.launch("qsa_index_k", "t", ["t", "ctx", "pool", "iplane", "ihalf", "x", "wk", "info", "orig", "arena"])
    c.launch("qsa_index_q_kt", "n", ["t", "counts", "lists", "x", "wq", "qraw"])
    c.close("arena", f"{pf}arena_e", 2e-3, 2e-3)
    c.close("qraw", f"{pf}qraw_e", 1e-3, 1e-3)
    return c


def t_pool(rng):
    """index_pool over positions 200000..200063 (4 pages mapped to a 64-position pool), random raw keys and k_norm."""
    p0, t = 200000, 64
    ctx = p0 + t
    ar = Arena(ctx, 1, rng, pool=64, kv=False)
    ar.map[0, :] = 0
    ar.map[0, p0 // 16:p0 // 16 + 4] = rng.permutation(4)
    ar.orig[10:] = ar.map.reshape(-1)
    info = info_of([(0, p0, t)], dead=[11])        # the dead token's block (8..11) is not pooled
    kn = rng.uniform(0.5, 1.5, ID).astype(np.float32)
    for p in range(p0, ctx):
        ar.a[IPLANE, ar.slot(0, p), IOFF:IOFF + ID] = rng.standard_normal(ID).astype(np.float16)
    save("po_info", info); save("po_orig", ar.orig); save("po_kn", kn); save("po_arena", ar.a.reshape(-1))
    for i, (r, p, live, _) in enumerate(info):
        if live and p % KP == KP - 1:
            raw = np.stack([ar.irow(0, q)[:ID] for q in range(p - KP + 1, p + 1)])
            ar.a[IPLANE, ar.slot(0, p), IOFF + ID:IOFF + 2 * ID] = pooled_key(raw, p - KP + 1, kn)
    save("po_arena_e", ar.a.reshape(-1))
    c = Case("t_pool")
    c.lit("t", t); c.lit("ctx", ctx); c.lit("pool", ar.pool); c.lit("iplane", IPLANE); c.lit("ihalf", IHALF)
    c.npy("kn", "po_kn", tt((ID,), "f32"))
    c.npy("info", "po_info", tt((t, 4), "i32"))
    c.npy("orig", "po_orig", tt(ar.orig.shape, "i32"))
    c.npy("arena", "po_arena", tt((ar.a.size,), "f16"))
    c.launch("qsa_index_pool", "t", ["t", "ctx", "pool", "iplane", "ihalf", "kn", "info", "orig", "arena"])
    c.close("arena", "po_arena_e", 4e-3, 2e-3)
    return c


def t_chain(rng, twin):
    """Three passes over one row (see the module doc). Indexer inputs are structured so that every score is exact up to f32
    rounding and the scores of distinct blocks differ by >= 0.07: Wk copies x[:, 0:ID] (raw key = those values, f16-exact),
    Wq copies x[:, 256:256 + ID] into every head; block b's raw key (all members alike): dims 0..63 small noise (RoPE'd),
    dims 64..127 = (c_b + s_b, c_b - s_b, ...) with c_b^2 + s_b^2 = 1, the query's (1, 1, ...): the score is ~45.25 max(c_b, 0).
    560 levels c_b in [0.05, 0.95] and 91 negative ones (score exactly 0), shuffled over the 651 blocks: tokens up to ~2400 see
    fewer than 512 positive blocks (zero ties: lowest index), later ones more."""
    ends = [2048, 2600, 2604]
    ctx = 2608
    nb = ctx // KP
    ar = Arena(ctx, 1, rng)
    lv = np.concatenate([np.linspace(0.05, 0.95, 560), -np.linspace(0.1, 0.9, nb - 560)])
    cb = rng.permutation(lv)
    wk_b, _ = bf16_bits(np.eye(ID, H))
    wqm = np.zeros((IH * ID, H))
    for h in range(IH):
        wqm[h * ID:(h + 1) * ID, 256:256 + ID] = np.eye(ID)
    wq_b, _ = bf16_bits(wqm)
    ones = np.ones(ID, np.float32)
    save("ch_wk", wk_b); save("ch_wq", wq_b); save("ch_ones", ones)
    x_all = np.zeros((ends[-1], H), np.float32)
    raw = np.zeros((nb, ID), np.float16)
    alt = np.where(np.arange(64) % 2 == 0, 1.0, -1.0)
    for b in range(nb):
        s = math.sqrt(1 - cb[b] ** 2)
        v = np.concatenate([rng.standard_normal(64) * 0.01, cb[b] + alt * s])
        raw[b] = v.astype(np.float16)
    for p in range(ends[-1]):
        x_all[p, :ID] = raw[p // KP]
        x_all[p, 256:256 + 64] = (rng.standard_normal(64) * 0.01).astype(np.float32)
        x_all[p, 256 + 64:256 + ID] = 1.0
    # reference cache and per-token selections / outputs
    pooled = np.zeros((nb, ID), np.float16)
    for b in range(nb):
        pooled[b] = pooled_key(np.stack([raw[b]] * KP), b * KP, ones)
    for p in range(ends[-1]):
        ar_row = ar.irow(0, p)
        ar_row[:ID] = raw[p // KP]
        if p % KP == KP - 1:
            ar_row[ID:] = pooled[p // KP]
    arena_e = ar.a.copy()
    ar.a[IPLANE] = 0
    kk, vv = ar.kv(0, ends[-1])
    save("ch_orig", ar.orig); save("ch_arena", ar.a.reshape(-1)); save("ch_arena_e", arena_e.reshape(-1))
    c = Case("t_chain")
    common_lits(c, ctx, ar.pool)
    c.npy("orig", "ch_orig", tt(ar.orig.shape, "i32"))
    c.npy("arena", "ch_arena", tt((ar.a.size,), "f16"))
    c.fill("scores", 0, tt((gq.GSEL, ctx // KP + 1), "i32"))
    weights(c, "ch_wk", "ch_wq", "ch_ones", "ch_ones")
    ties = 0
    for i, (p, (a, b)) in enumerate(zip("abc", zip([0] + ends[:-1], ends))):
        t = b - a
        info = info_of([(0, a, t)])
        _, counts, sparse = plan_ref(info)
        save(f"{p}_info", info); save(f"{p}_x", x_all[a:b])
        setup_pass(c, p, t, f"{p}_info", x=f"{p}_x")
        qsa_pass(c, p, t, counts, twin)
        tiled = tiled_of(info)
        if not counts[0]:
            continue
        q = rng.uniform(-1, 1, (t, QH, D)).astype(np.float32) * 4
        gate = rng.standard_normal((t, QH, D)).astype(np.float32)
        save(f"{p}_q", q.reshape(t, QD)); save(f"{p}_gate", gate.reshape(t, QD))
        sel = np.full((t, TOPB), -1, np.int32)
        o = np.zeros((t, QH, D))
        for j in np.nonzero(sparse)[0]:
            pos = a + j
            qi = x_all[pos, 256:256 + ID].astype(np.float64)
            qv = rope(rms(qi, ones), pos)
            if tiled[j]:   # qsa_select_tiles scores the F16 of the F32 query (WMMA)
                qv = qv.astype(np.float32).astype(np.float16).astype(np.float64)
            s, sc = select(np.stack([qv] * IH), pooled, (pos + 1) // KP)
            ties += int((sc[s] == 0).any())
            sel[j] = s
            o[j] = attend(q[j], kk, vv, pos, s, gate[j])
        save(f"{p}_sel_e", sel); save(f"{p}_o_e", o.reshape(t, QD).astype(np.float32))
        c.equal(f"{p}sel", f"{p}_sel_e")
        c.close(f"{p}o", f"{p}_o_e", 4e-3, 4e-3)   # the tile path's WMMA: F16 Q and P
        c.equal(f"{p}counts", f"{p}_counts_e"); save(f"{p}_counts_e", counts)
    c.close("arena", "ch_arena_e", 2e-3, 2e-3)
    assert ties > 50, ties
    return c


GEO_MR = gq.Geo(dict(CFG, mrope={"sections": [11, 11, 10, 0], "interleaved": True}))


def t_mr_chain(rng):
    """M-RoPE (see the module doc): KV positions 1000..1036 in a media epoch (source positions from 50000), 1037..1044 in a
    text epoch. Wk copies x[:, 0:ID] (f16-exact raw keys), so the pooled keys depend only on the pooling and the rotation."""
    ctx = 1056
    ar = Arena(ctx, 1, rng)
    p0, s0 = 1000, 50000
    thw, src = [], s0
    for n in (10,):   # text
        thw += [(src + j,) * 3 for j in range(n)]; src += n
    thw += [(src, src + j // 5, src + j % 5) for j in range(20)]; src += 5     # a 4 x 5 image: max(rows, cols) positions
    thw += [(src + j,) * 3 for j in range(2)]; src += 2
    thw += [(src, src, src + j) for j in range(5)]; src += 5                   # a 1 x 5 image, its last token opens a block
    na = len(thw)                                                              # 37: qsa_index_k's tiled path
    nb = 8                                                                     # the GEMV path
    delta = src - (p0 + na)
    thw += [(src + j,) * 3 for j in range(nb)]
    thw = np.array(thw, np.int32)
    n_all = na + nb
    wk_b, _ = bf16_bits(np.eye(ID, H))
    kn = rng.uniform(0.5, 1.5, ID).astype(np.float32)
    qn = rng.uniform(0.5, 1.5, ID).astype(np.float32)
    x = np.zeros((n_all, H), np.float32)
    x[:, :ID] = rng.standard_normal((n_all, ID)).astype(np.float16).astype(np.float32)
    x[:, ID:] = rng.standard_normal((n_all, H - ID)).astype(np.float32)
    save("mr_wk", wk_b); save("mr_kn", kn); save("mr_qn", qn); save("mr_orig", ar.orig); save("mr_arena", ar.a.reshape(-1))
    for i in range(n_all):   # expected cache: raw keys, the first members' (t, h, w), the closed blocks' pooled keys
        p = p0 + i
        ar.irow(0, p)[:ID] = x[i, :ID].astype(np.float16)
        if p % KP == 0:
            ar.irow(0, p)[ID:ID + 6] = thw[i].view(np.float16)
    for i in range(n_all):
        p = p0 + i
        if p % KP == KP - 1:
            f = i - (KP - 1)
            raw = np.stack([x[j, :ID].astype(np.float16) for j in range(f, i + 1)])
            ar.irow(0, p)[ID:] = pooled_key(raw, tuple(thw[f]), kn, mrope_rope)
    save("mr_arena_e", ar.a.reshape(-1))
    c = Case("t_mr_chain")
    c.lit("ctx", ctx); c.lit("pool", ar.pool); c.lit("iplane", IPLANE); c.lit("ihalf", IHALF)
    c.npy("wk", "mr_wk", tt((ID, H), "i16"))
    c.npy("kn", "mr_kn", tt((ID,), "f32"))
    c.npy("qn", "mr_qn", tt((ID,), "f32"))
    c.npy("orig", "mr_orig", tt(ar.orig.shape, "i32"))
    c.npy("arena", "mr_arena", tt((ar.a.size,), "f16"))
    for p, (a, b), mixed, listed in (("a", (0, na), True, [3, 8, 12, 25, 30, 34, 36]), ("b", (na, n_all), False, list(range(nb)))):
        t = b - a
        info = info_of([(0, p0 + a, t)])
        meta = np.zeros(16, np.int32)
        meta[0], meta[2], meta[13] = 1, int(mixed), delta   # one span; media flag; the span's source - KV offset (after a 36-byte plan)
        ids = np.zeros((t, 8), np.int32)
        if mixed:
            ids[:, 4:7] = thw[a:b]
        lst = np.full((3, t), -1, np.int32)
        lst[0, :len(listed)] = listed
        cnt = np.array([len(listed), 0, 0, 0], np.int32)
        qraw = np.zeros((t, IH * ID), np.float32)
        qv = rng.standard_normal((len(listed), IH, ID)).astype(np.float32)
        qraw[listed] = qv.reshape(len(listed), -1)
        qe = qraw.copy()
        for k, j in enumerate(listed):
            qe[j] = mrope_rope(rms(qv[k], qn), tuple(thw[a + j])).reshape(-1)
        for n, v in (("info", info), ("x", x[a:b]), ("meta", meta), ("ids", ids.reshape(-1)), ("lists", lst), ("counts", cnt),
                     ("qraw", qraw), ("qraw_e", qe)):
            save(f"mr{p}_{n}", v)
        c.lit(f"{p}t", t); c.lit(f"{p}n", len(listed))
        c.npy(f"{p}info", f"mr{p}_info", tt((t, 4), "i32"))
        c.npy(f"{p}x", f"mr{p}_x", tt((t, H), "f32"))
        c.npy(f"{p}meta", f"mr{p}_meta", tt((16,), "i32"))
        c.npy(f"{p}ids", f"mr{p}_ids", tt((t * 8,), "i32"))
        c.npy(f"{p}lists", f"mr{p}_lists", tt((3, t), "i32"))
        c.npy(f"{p}counts", f"mr{p}_counts", tt((4,), "i32"))
        c.npy(f"{p}qraw", f"mr{p}_qraw", tt((t, IH * ID), "f32"))
        mr = [f"{p}meta", f"{p}ids"]
        c.launch("qsa_index_k", f"{p}t", [f"{p}t", "ctx", "pool", "iplane", "ihalf", f"{p}x", "wk", f"{p}info", "orig", "arena"] + mr)
        c.launch("qsa_index_pool", f"{p}t", [f"{p}t", "ctx", "pool", "iplane", "ihalf", "kn", f"{p}info", "orig", "arena"] + mr)
        c.launch("qsa_qprep_kt", f"{p}n", [f"{p}t", f"{p}counts", f"{p}lists", f"{p}info", "qn", f"{p}qraw"] + mr)
        c.close(f"{p}qraw", f"mr{p}_qraw_e", 2e-3, 2e-3)
    c.close("arena", "mr_arena_e", 4e-3, 2e-3)
    return c


# ---------------------------------------------------------------------------------------------------------------------
# benchmarks

def flash_kernel(variant, name):
    cfgp = os.path.join(OUT, ".flash_cfg.json")
    json.dump({k: CFG[k] for k in ("hidden", "heads", "kv_heads", "head_dim", "layers", "attn_gate")}, open(cfgp, "w"))
    outp = os.path.join(OUT, f".fl_{name}.loom")
    env = dict(os.environ, LLM_CONFIG=cfgp, FLASH2_OUT=outp)
    if variant == "r9700":
        env.update(FLASH2_ARCH="rdna4", FLASH2_TRIM="1")
    else:
        env.update(LOOM_RDNA4="0")
    subprocess.run([sys.executable, os.path.join(STARTER, "gen_flash2s.py")], check=True, env=env)
    t = open(outp).read()
    os.remove(outp); os.remove(cfgp)
    if variant == "r9700":
        t = t[:t.index('kernel.def target(@rdna4) export("g_attention_flash2_partial_rdna4")')]
        t = t.replace('export("g_attention_flash2_rdna4") @g_attention_flash2_rdna4(', f'export("{name}") @{name}(')
    else:
        t = t[:t.index('kernel.def export("g_attention_flash2_partial")')]
        t = t.replace('export("g_attention_flash2") @g_attention_flash2(', f'export("{name}") @{name}(')
    t = t.replace("kernel.def target(@rdna4) ", "kernel.def ")
    return t.replace("@g_kv_offset(", f"@{name}_kvo(").replace("func.def inline @g_kv_offset(", f"func.def inline @{name}_kvo(") \
        if "func.def inline @g_kv_offset(" in t else gq.kv_offset_func(GEO, name + "_kvo") + t.replace("@g_kv_offset(", f"@{name}_kvo(")


def bench_inputs(tag, ctx, t, rng):
    """One row of CTX positions (identity page map), random K / V / indexer rows (raw + pooled), the pass at the context's end."""
    blocks = ctx // 16
    a = rng.uniform(-1, 1, (3, ctx, HALF)).astype(np.float16)
    orig = np.zeros(10 + blocks, np.int32); orig[8] = 40; orig[10:] = np.arange(blocks)
    info = info_of([(0, ctx - t, t)])
    tiles = np.zeros(t, np.int32); tiles[0] = t // 16; tiles[1:1 + t // 16] = 16 * np.arange(t // 16)
    save(f"b{tag}_arena", a.reshape(-1)); save(f"b{tag}_orig", orig); save(f"b{tag}_info", info); save(f"b{tag}_tiles", tiles)
    save(f"b{tag}_q", rng.uniform(-1, 1, (t, QD)).astype(np.float32))
    save(f"b{tag}_x", rng.standard_normal((t, H)).astype(np.float32))
    return info


KERNELS = ["qsa_plan", "qsa_index_k", "qsa_index_pool", "qsa_index_q_kt", "qsa_qprep_kt", "qsa_score_chunk", "qsa_topk_kt",
           "qsa_union_kt", "qsa_attend_tiles", "qsa_attend_tiles_rdna4", "qsa_select_tiles_kt", "qsa_select_tiles_kt_rdna4", "qsa_attend_split_kt", "qsa_attend_combine_kt",
           "qsa_attend_whole_kt", "d_attention_split", "d_attention_combine"]


def prefixed(text):
    """Every timed kernel renamed k_<name> (devlab_kbench.sh's summary times the kernels named k_*)."""
    for n in KERNELS:
        text = text.replace(f'export("{n}") @{n}(', f'export("k_{n}") @k_{n}(').replace(f"kernel.launch @{n}[", f"kernel.launch @k_{n}[")
    return text


def bench(variant, ctag, ctx, kind, t, rng):
    """bench_<kind><ctag>.loom: the dense case and the QSA case of one shape (separate files: per-kernel rows per shape)."""
    out = [gq.kernels(GEO, tests=True, archs=(TWIN[variant][0],)), open(os.path.join(HERE, "dense_dec.loom")).read()]
    tag = f"{kind}{ctag}"
    info = bench_inputs(tag, ctx, t, rng)
    _, counts, _ = plan_ref(info)
    ar_ty = tt((3 * ctx * HALF,), "f16")
    c = Case(f"{tag}_dense")
    c.lit("t", t); c.lit("layer", 0); c.lit("sliding", 0, "i32"); c.lit("ctx", ctx); c.lit("pool", ctx)
    c.npy("q", f"b{tag}_q", tt((t, QD), "f32"))
    c.fill("g", 4.0, tt((t, QD), "f32"))
    c.npy("info", f"b{tag}_info", tt((t, 4), "i32"))
    c.npy("orig", f"b{tag}_orig", tt((10 + ctx // 16,), "i32"))
    c.npy("arena", f"b{tag}_arena", ar_ty)
    c.fill("o", 0.0, tt((t, QD), "f32"))
    if kind == "dec":
        c.fill("pacc", 0.0, tt((t, QH, 64, 32, GEO.DL), "f32"))
        c.fill("pml", 0.0, tt((t, QH, 64, 2), "f32"))
        c.launch("d_attention_split", "t", ["t", "layer", "sliding", "ctx", "pool", "q", "info", "orig", "arena", "pacc", "pml"])
        c.launch("d_attention_combine", "t", ["t", "sliding", "info", "pacc", "pml", "g", "o"])
    else:
        name = f"k_fa{ctag}"
        out.append(flash_kernel(variant, name))
        c.npy("tiles", f"b{tag}_tiles", tt((t,), "i32"))
        c.launch(name, "t", ["t", "layer", "sliding", "ctx", "pool", "q", "g", "info", "tiles", "orig", "arena", "o"])
    out.append(c.text(bench=True))
    # every per-layer QSA kernel (the plan is per pass: included). qsa: random indexer weights (16 consecutive tokens select
    # unrelated blocks: the tile union is the worst case); qsa_coh (prefill): zero query weights (every token selects the
    # same 512 blocks: the best case). Real selections of neighbouring tokens lie between.
    for name, wq in (("qsa", "bw_wq"),) + ((("qsa_coh", "bw_wq0"),) if kind == "pf" else ()):
        c = Case(f"{tag}_{name}")
        common_lits(c, ctx, ctx)
        c.npy("orig", f"b{tag}_orig", tt((10 + ctx // 16,), "i32"))
        c.npy("arena", f"b{tag}_arena", ar_ty)
        c.fill("scores", 0, tt((gq.GSEL, ctx // KP + 1), "i32"))
        weights(c, "bw_wk", wq, "bw_kn", "bw_kn")
        setup_pass(c, "a", t, f"b{tag}_info", x=f"b{tag}_x")
        qsa_pass(c, "a", t, counts, TWIN[variant], q=f"b{tag}_q", gate=f"b{tag}_q")
        out.append(c.text(bench=True))
    return prefixed("\n".join(out))


SHAPES = [("8k", 8192, "dec", 4), ("32k", 32768, "dec", 4), ("8k", 8192, "pf", 1024), ("32k", 32768, "pf", 1024)]


if __name__ == "__main__" and len(sys.argv) > 2:
    OUT = sys.argv[2]
    os.makedirs(OUT, exist_ok=True)
    for v in sys.argv[3:] or ["strix"]:
        rng = np.random.default_rng(1)
        wk_b, _ = bf16_bits(rng.standard_normal((ID, H)) * 0.05)
        wq_b, _ = bf16_bits(rng.standard_normal((IH * ID, H)) * 0.05)
        save("bw_wk", wk_b); save("bw_wq", wq_b); save("bw_kn", np.ones(ID, np.float32)); save("bw_wq0", np.zeros_like(wq_b))
        for ctag, ctx, kind, t in SHAPES:
            open(os.path.join(OUT, f"bench_{kind}{ctag}.loom"), "w").write(HEADS[v] + bench(v, ctag, ctx, kind, t, rng))
        rng = np.random.default_rng(7)
        cases = [t_plan(rng), t_proj(rng), t_proj(np.random.default_rng(11), True), t_pool(rng), t_chain(rng, TWIN[v])]
        open(os.path.join(OUT, "test.loom"), "w").write(HEADS[v] + gq.kernels(GEO, tests=True, archs=(TWIN[v][0],)) + "\n" +
                                                       "\n".join(x.text() for x in cases))
        open(os.path.join(OUT, "test_mrope.loom"), "w").write(HEADS[v] + gq.kernels(GEO_MR, tests=True, archs=(TWIN[v][0],)) + "\n" +
                                                             t_mr_chain(np.random.default_rng(13)).text())
