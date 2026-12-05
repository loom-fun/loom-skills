"""Kernel-test cases for gen_qsa.py's opt-in QSA kernels (make_kernel_tests.py), each added only when the package under test
has the kernels:

- qsa_cache_compact (choice qsa.cache.compact): qsa_index_k + qsa_index_pool on the compact cache layout, over two passes whose
  second closes a block the first opened (its closing raw key from that pass's closing-key scratch), against numpy: the raw keys
  of every block's first KP - 1 members, the opener's (t, h, w), the pooled key (mean, RMSNorm, RoPE at the first position) in
  each closed block's group of a target-arena compact plane at a permuted page map; nothing written anywhere else (a padding
  token included).
- qsa_select_split (choice qsa.select.split, gfx12): qsa_score_tiles_split_rdna4 + qsa_select_scored_tiles_rdna4 in cohorts of
  SPLIT_COHORT tiles, as index_launches emits them, select exactly the blocks qsa_select_tiles_rdna4 selects (same queries,
  pooled keys and tiles; ascending, earliest ties)."""
import os

import numpy as np

import gen_qsa
import ktest_variants


def _thw_args(geo, t, sfx):
    """M-RoPE kernels' metadata (one ordinary span, offset 0: rotary position = KV position) and input records."""
    if not geo.MROPE:
        return "", "", ""
    return (f'  %meta{sfx} = check.file.read.npy path("qk_meta.npy") : tensor<16xi32>\n'
            f"  %ids{sfx} = check.generate.fill value(0) : tensor<{t * 8}xi32>\n",
            f", %meta{sfx}, %ids{sfx}", f", tensor<16xi32>, tensor<{t * 8}xi32>")


def compact_case(cfg, out, ks):
    geo = gen_qsa.Geo(cfg)
    ID, KP, H = geo.ID, geo.KP, geo.H
    rng = np.random.default_rng(11)
    ctx = pool = 256
    pages = rng.permutation(pool // 16).astype(np.int32)
    orig = np.zeros(10 + ctx // 16, np.int32)
    orig[8] = 40                      # row 0's record: word 4 (i64) = byte offset of its page map
    orig[10:] = pages
    iplane, ihalf = geo.KV_PLANES + 1, 1          # the target arena's compact plane of QSA layer 3
    layer = (iplane - geo.KV_PLANES) * 2 + ihalf
    base = geo.KV_PLANES * pool * geo.POS_BYTES + layer * pool * geo.QPOS
    nbytes = base + pool * geo.QPOS
    # small integers: the projection is exact in f32 and its F16 rounding is numpy's
    w = rng.integers(-2, 3, (ID, H)).astype(np.float32)
    wb = (w.view(np.uint32) >> 16).astype(np.uint16).view(np.int8).reshape(-1)
    kn = rng.uniform(0.5, 1.5, ID).astype(np.float32)
    passes = [list(range(100, 137)) + [None], list(range(137, 143))]   # None: a padding token (live 0, position 0)
    xs, infos = [], []
    for ps in passes:
        xs.append(rng.integers(-2, 3, (len(ps), H)).astype(np.float32))
        infos.append(np.array([[0, p or 0, int(p is not None), 0] for p in ps], np.int32))
    exp = np.zeros(nbytes, np.uint8)
    raw = {}
    for ps, x in zip(passes, xs):
        r = (x.astype(np.float64) @ w.T.astype(np.float64)).astype(np.float16)
        for i, p in enumerate(ps):
            if p is not None:
                raw[p] = r[i]
    def group(p):
        slot = int(pages[p // 16]) * 16 + p % 16
        return base + slot // KP * geo.GROUP
    inv = np.array(geo.inv_freq(), np.float32)
    for p, r in raw.items():
        g, ph = group(p), p % KP
        if ph < KP - 1:
            exp[g + ph * 2 * ID:g + (ph + 1) * 2 * ID] = r.view(np.uint8)
        if ph == 0 and geo.MROPE:
            exp[g + KP * 2 * ID:g + KP * 2 * ID + 12] = np.array([p, p, p], np.int32).view(np.uint8)
        if ph == KP - 1:
            first = p - (KP - 1)
            m = sum(raw[first + j].astype(np.float32) for j in range(KP)) * np.float32(1.0 / KP)
            n = m.astype(np.float64) / np.sqrt((m.astype(np.float64) ** 2).mean() + geo.EPS) * kn
            ang = (np.float32(first) * inv).astype(np.float64)
            h = geo.RD // 2
            o = n.copy()
            o[:h] = n[:h] * np.cos(ang) - n[h:2 * h] * np.sin(ang)
            o[h:2 * h] = n[h:2 * h] * np.cos(ang) + n[:h] * np.sin(ang)
            pk = g + (KP - 1) * 2 * ID
            exp[pk:pk + 2 * ID] = o.astype(np.float16).view(np.uint8)
    na = nbytes // 2
    sv = lambda n, a: np.save(os.path.join(out, n + ks + ".npy"), a)
    sv("qk_orig", orig); sv("qk_w", wb); sv("qk_kn", kn); sv("qk_exp", exp.view(np.float16))
    if geo.MROPE:
        sv("qk_meta", np.array([1] + [0] * 15, np.int32))
    body = []
    for j, (x, info) in enumerate(zip(xs, infos)):
        t = len(x)
        sv(f"qk_x{j}", x); sv(f"qk_info{j}", info)
        decl, args, types = _thw_args(geo, t, str(j))
        decl = decl.replace('"qk_meta.npy"', f'"qk_meta{ks}.npy"')
        body.append(f"""  %t{j} = check.literal value({t}) : index
  %x{j} = check.file.read.npy path("qk_x{j}{ks}.npy") : tensor<{t}x{H}xf32>
  %info{j} = check.file.read.npy path("qk_info{j}{ks}.npy") : tensor<{t}x4xi32>
  %keys{j} = check.generate.fill value(0.0) : tensor<{t * ID}xf16>
{decl}  kernel.launch @qsa_index_k[%t{j}](%t{j}, %ctx, %pool, %iplane, %ihalf, %x{j}, %w, %info{j}, %orig, %arena{args}, %keys{j}) : [index](index, index, index, index, index, tensor<{t}x{H}xf32>, tensor<{ID * H * 2}xi8>, tensor<{t}x4xi32>, tensor<{orig.size}xi32>, tensor<{na}xf16>{types}, tensor<{t * ID}xf16>)
  kernel.launch @qsa_index_pool[%t{j}](%t{j}, %ctx, %pool, %iplane, %ihalf, %kn, %info{j}, %orig, %arena{args}, %keys{j}) : [index](index, index, index, index, index, tensor<{ID}xf32>, tensor<{t}x4xi32>, tensor<{orig.size}xi32>, tensor<{na}xf16>{types}, tensor<{t * ID}xf16>)
""")
    return f"""check.case public @qsa_cache_compact {{
  %ctx = check.literal value({ctx}) : index
  %pool = check.literal value({pool}) : index
  %iplane = check.literal value({iplane}) : index
  %ihalf = check.literal value({ihalf}) : index
  %w = check.file.read.npy path("qk_w{ks}.npy") : tensor<{ID * H * 2}xi8>
  %kn = check.file.read.npy path("qk_kn{ks}.npy") : tensor<{ID}xf32>
  %orig = check.file.read.npy path("qk_orig{ks}.npy") : tensor<{orig.size}xi32>
  %arena = check.generate.fill value(0.0) : tensor<{na}xf16>
  %expect = check.file.read.npy path("qk_exp{ks}.npy") : tensor<{na}xf16>
{"".join(body)}  check.expect.close actual(%arena) expected(%expect) atol(2.0e-3) rtol(2.0e-3) nan(different) : tensor<{na}xf16>
  check.return
}}
"""


def split_case(cfg, out, ks, lib):
    geo = gen_qsa.Geo(cfg)
    kt = ktest_variants.listed_copy(lib, "qsa_select_tiles_rdna4")
    if not kt:
        return []
    KP, TOPB, NQ = geo.KP, geo.TOPB, geo.IH * geo.ID
    rng = np.random.default_rng(12)
    ctx = pool = 8192
    ntile = gen_qsa.SPLIT_COHORT + 2        # two cohorts: a full one and a partial one
    t = 16 * ntile
    p0 = 5000                               # past NSEL: every token selects TOPB of its visible blocks
    pages = rng.permutation(pool // 16).astype(np.int32)
    orig = np.zeros(10 + ctx // 16, np.int32)
    orig[8] = 40
    orig[10:] = pages
    compact = "@qsa_cache_group" in lib
    # the drafter arena's first compact plane (compact cache), else the first indexer plane: random F16 keys, the rest zero
    iplane = geo.DRAFT_KV_PLANES if compact else 0
    lo = iplane * pool * geo.POS_BYTES     # qsa_cache_base of the drafter's plane, or qsa_kv_offset of plane 0
    hi = lo + pool * (geo.QPOS if compact else geo.POS_BYTES)
    arena = np.zeros(hi // 2, np.float16)
    arena[lo // 2:] = rng.standard_normal((hi - lo) // 2).astype(np.float16)
    info = np.array([[0, p0 + i, 1, 0] for i in range(t)], np.int32)
    tiles = np.zeros(t, np.int32)
    tiles[0] = ntile
    tiles[1:ntile + 1] = 16 * np.arange(ntile)
    counts = np.array([0, 0, 0, ntile], np.int32)
    qraw = rng.standard_normal((t, NQ)).astype(np.float32)
    sv = lambda n, a: np.save(os.path.join(out, n + ks + ".npy"), a)
    for n, a in [("qs_orig", orig), ("qs_arena", arena), ("qs_info", info), ("qs_tiles", tiles), ("qs_counts", counts), ("qs_q", qraw)]:
        sv(n, a)
    rows = 16 * gen_qsa.SPLIT_COHORT * (ctx // KP)
    common = (f"tensor<4xi32>, tensor<{t}xi32>, tensor<{t}x{NQ}xf32>, tensor<{t}x4xi32>, tensor<{orig.size}xi32>, "
              f"tensor<{arena.size}xf16>")
    launches = []
    for b in range(0, ntile, gen_qsa.SPLIT_COHORT):
        n = min(gen_qsa.SPLIT_COHORT, ntile - b)
        launches.append(f"""  %b{b} = check.literal value({b}) : index
  %n{b} = check.literal value({n}) : index
  kernel.launch @qsa_score_tiles_split_rdna4[%n{b}, %ctx](%t, %ctx, %pool, %iplane, %ihalf, %counts, %tiles, %q, %info, %orig, %arena, %scores, %b{b}, %n{b}) : [index, index](index, index, index, index, index, {common}, tensor<{rows}xi32>, index, index)
  kernel.launch @qsa_select_scored_tiles_rdna4[%n{b}](%t, %ctx, %counts, %tiles, %info, %scores, %sel_split, %b{b}) : [index](index, index, tensor<4xi32>, tensor<{t}xi32>, tensor<{t}x4xi32>, tensor<{rows}xi32>, tensor<{t}x{TOPB}xi32>, index)
""")
    return [kt, f"""check.case public @qsa_select_split {{
  %t = check.literal value({t}) : index
  %nt = check.literal value({ntile}) : index
  %ctx = check.literal value({ctx}) : index
  %pool = check.literal value({pool}) : index
  %iplane = check.literal value({iplane}) : index
  %ihalf = check.literal value(0) : index
  %counts = check.file.read.npy path("qs_counts{ks}.npy") : tensor<4xi32>
  %tiles = check.file.read.npy path("qs_tiles{ks}.npy") : tensor<{t}xi32>
  %q = check.file.read.npy path("qs_q{ks}.npy") : tensor<{t}x{NQ}xf32>
  %info = check.file.read.npy path("qs_info{ks}.npy") : tensor<{t}x4xi32>
  %orig = check.file.read.npy path("qs_orig{ks}.npy") : tensor<{orig.size}xi32>
  %arena = check.file.read.npy path("qs_arena{ks}.npy") : tensor<{arena.size}xf16>
  %scores = check.generate.fill value(0) : tensor<{rows}xi32>
  %sel = check.generate.fill value(-1) : tensor<{t}x{TOPB}xi32>
  %sel_split = check.generate.fill value(-1) : tensor<{t}x{TOPB}xi32>
  kernel.launch @kt_qsa_select_tiles_rdna4[%nt](%t, %ctx, %pool, %iplane, %ihalf, %counts, %tiles, %q, %info, %orig, %arena, %sel) : [index](index, index, index, index, index, {common}, tensor<{t}x{TOPB}xi32>)
{"".join(launches)}  check.expect.equal actual(%sel_split) expected(%sel) : tensor<{t}x{TOPB}xi32>
  check.return
}}
"""]


def kernel_cases(cfg, cases, out, ks="", lib=None):
    """The cases above for the kernels LIB (the package's llm.loom text) has."""
    lib = lib or ""
    if 'export("qsa_index_k")' in lib and "@qsa_cache_group" in lib:
        cases = cases + [compact_case(cfg, out, ks)]
    if 'export("qsa_score_tiles_split_rdna4")' in lib:
        cases = cases + split_case(cfg, out, ks, lib)
    return cases
