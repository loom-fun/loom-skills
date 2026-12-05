"""Kernel-test cases for the %huge HC prefill mixer chain of choice prefill.hc.rebuild (hc_llm.py, make_kernel_tests.py), added
only when the package under test has its kernels:

    g_hc_pp_post_inv_live_x16 -> g_hcks_<fmt>_m256_ks4_xr -> g_hc_act_ks_f16_lv -> g_hcmx_<fmt>_m256_xr

on real mixer weights (the first layer's FFN down/inject/up, quantized to the package's hc.weights format) at serving shapes:
a 256-row tile with 1 / 63 / 64 / 65 live rows (the rest dead), 512 rows with a dead gap and a partial live tile, and 4096
rows of three spans at scattered positions with a dead gap and a dead last tile. Each case checks the combined f16 residual
(padded rows), the per-stream inject partials, the mixed row (f32 and its f16 operand) and its row scales against a float64
reference of llama.cpp's math on the same quantized weights.

hc_xr_ab_<t>: the old chain (g_hc_pp_post_h16_live_kt_x16 as a kt_ copy -> g_hcks_*_kt -> act -> g_hcmx_*_kt ->
g_row_scale_f16_live_lv) against the new one on the same input: inject partials bit-equal, the mixed row within the GEMM
tolerance, row scales bit-equal. hc_xr_t512_partial_negcontrol: the new chain fed the
unpadded residual (a row-stride error) must fail.

prefill.hc.fold_combine: hc_cmb_<t> runs the folded one-workgroup-per-token kernel against g_moe_combine_sorted16_lv + the
per-stream pre kernel on the same routing (unrouted slots, dead rows): the residual bit-equal, 1/rms and inject partials within
1e-5 (batched reductions sum in another order); hc_cmb_t512_partial_negcontrol drops the combine on the reference side and must
fail."""
import os
import re

import numpy as np

import gen_hc
import gen_hc_gemm
import hc_llm


def _q8_0(m):
    b = m.reshape(m.shape[0], -1, 32).astype(np.float32)
    d = np.abs(b).max(-1) / 127
    idv = np.where(d > 0, 1 / np.where(d > 0, d, 1), 0)
    v = b * idv[..., None]
    q = np.clip(np.trunc(v + np.copysign(0.5, v)), -127, 127).astype(np.int8)
    blk = np.zeros(b.shape[:2] + (34,), np.uint8)
    blk[..., :2] = d.astype(np.float16)[..., None].view(np.uint8)
    blk[..., 2:] = q.view(np.uint8)
    return blk.reshape(-1).view(np.int8)


def _q4_0(m):
    b = m.reshape(m.shape[0], -1, 32).astype(np.float32)
    i = np.abs(b).argmax(-1)
    mx = np.take_along_axis(b, i[..., None], -1)[..., 0]
    d = mx / -8
    idv = np.where(d != 0, 1 / np.where(d != 0, d, 1), 0)
    q = np.minimum(15, np.trunc(b * idv[..., None] + 8.5)).astype(np.uint8)
    blk = np.zeros(b.shape[:2] + (18,), np.uint8)
    blk[..., :2] = d.astype(np.float16)[..., None].view(np.uint8)
    blk[..., 2:] = q[..., :16] | (q[..., 16:] << 4)
    return blk.reshape(-1).view(np.int8)


def _ty(shape, t):
    return "tensor<" + "x".join(map(str, shape)) + f"x{t}>"


def _info(t, live, spans=None):
    """[t]x4 i32 token records: row (-1 dead), position, live, span."""
    info = np.zeros((t, 4), np.int32)
    info[:, 0] = np.arange(t)
    info[:, 1] = np.arange(t) if spans is None else spans[1]
    info[:, 2] = live
    info[:, 3] = 0 if spans is None else spans[0]
    info[live == 0, 0] = -1
    return info


def _shapes():
    """(tag, t, live mask, spans or None)."""
    out = []
    for n in (1, 63, 64, 65):
        lv = np.zeros(256, np.int32); lv[:n] = 1
        out.append((f"t256_live{n}", 256, lv, None))
    lv = np.zeros(512, np.int32); lv[:300] = 1; lv[100:109] = 0
    out.append(("t512_partial", 512, lv, None))
    t = 4096
    lv = np.ones(t, np.int32); lv[1500:1509] = 0; lv[t - 256:] = 0
    span = np.zeros(t, np.int32); span[1300:2900] = 1; span[2900:] = 2
    pos = np.arange(t, dtype=np.int32); pos[1300:2900] = 77 + np.arange(1600); pos[2900:] = 40000 + np.arange(t - 2900)
    out.append(("t4096_spans", t, lv, (span, pos)))
    return out


def kernel_cases(cfg, cases, out, T, ks="", lib=None):
    hc = hc_llm.HC(cfg)
    fmt, geo = hc.fmt, hc.ggeo
    pad = geo.get("x16_pad", 0)
    if not lib or ks or not hc.rebuild or f'export("g_hcmx_{fmt}_m256_xr")' not in lib:
        return cases
    H, HC, R, eps = hc.H, hc.HC, hc.R, cfg["rms_eps"]
    W, XS = H * HC, H * HC + pad
    L = next(i for i in range(cfg["layers"]) if f"blk.{i}.hc_ffn_up.weight" in T)
    def f32(name):   # BF16 / F32 GGUF tensor -> f32 [rows, cols] (1-D for vectors)
        t = T[name]; a = np.asarray(t.data)
        if t.tensor_type.name == "BF16":   # raw bytes
            a = (a.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(a.shape[0], -1)
        return a.astype(np.float32).reshape(a.shape[0], -1) if a.ndim == 2 else a.astype(np.float32).reshape(-1)
    di = f32(f"blk.{L}.hc_ffn_down_inject.weight") if f"blk.{L}.hc_ffn_down_inject.weight" in T else None
    if di is None or di.shape[0] < R + HC:
        return cases
    up, gam = f32(f"blk.{L}.hc_ffn_up.weight"), f32(f"blk.{L}.hc_ffn_norm.weight")
    qz = _q8_0 if fmt == "q8_0" else _q4_0
    wd, wu, iw = qz(di[:R]), qz(up), di[R:R + HC].reshape(-1).copy()
    deq = gen_hc_gemm.dequant_q8_0 if fmt == "q8_0" else gen_hc_gemm.dequant_q4_0
    Wd, Wu = deq(wd, R, W).astype(np.float64), deq(wu, W, R).astype(np.float64)
    pre = "hcxr_"
    for n, a in (("wd", wd), ("wu", wu), ("iw", iw), ("gam", gam)):
        np.save(os.path.join(out, f"{pre}{n}.npy"), a)
    WB = len(wd)
    # the old chain: its pre kernel as a kt_ copy (unpadded residual; the package no longer emits it), its _kt GEMMs from the
    # package (they stay for the other mixers). Only the one copy: more kernels in the combined module overflow its value ids.
    old = {"pp": "g_hc_pp_post_h16_live_kt_x16", "ks": f"g_hcks_{fmt}_m256_ks{gen_hc_gemm.KS}_kt", "mx": f"g_hcmx_{fmt}_m256_kt"}
    pp_old = "kt_" + old["pp"]
    cases.append(gen_hc.emit(old["pp"], dict(hc.geo, x16_pad=0)).replace(f"@{old['pp']}(", f"@{pp_old}(")
                 .replace(f'export("{old["pp"]}")', f'export("{pp_old}")'))
    new_ks, new_mx = f"g_hcks_{fmt}_m256_ks{gen_hc_gemm.KS}_xr", f"g_hcmx_{fmt}_m256_xr"
    ppk = "g_hc_pp_post_inv_live_x16"
    # prefill.hc.fold_combine: the combine-folding pre kernel
    cmb = gen_hc.tok_name(True, True) if f'export("{gen_hc.tok_name(True, True)}")' in lib and 'export("g_moe_combine_sorted16_lv")' in lib else None
    for tag, t, live, spans in _shapes():
        rng = np.random.default_rng(t + int(live.sum()))
        info = _info(t, live, spans)
        x = (rng.standard_normal((t, W)) * rng.uniform(0.2, 6, (t, 1))).astype(np.float16)
        y = (rng.standard_normal((t, H)) * 0.7).astype(np.float32)
        pin = rng.standard_normal((t, HC, HC)).astype(np.float32)
        xp = np.zeros((t, XS), np.float16); xp[:, :W] = x
        gv = 2 / (1 + np.exp(-(pin.astype(np.float64).sum(1) / HC)))
        xc = (x.astype(np.float32).reshape(t, HC, H) + y[:, None, :] * gv[:, :, None].astype(np.float32)).astype(np.float32)
        dead = live == 0
        x16n = np.zeros((t, XS), np.float16); x16n[:, :W] = xc.reshape(t, W).astype(np.float16)   # every row combined (dead too)
        xs = xc.astype(np.float64)
        hn = (xs / np.sqrt((xs ** 2).mean(-1, keepdims=True) + eps)).reshape(t, W) * gam
        lo = hn @ Wd.T / HC
        gate = (lo / (1 + np.exp(-lo))) @ Wu.T
        hmix = ((1 / (1 + np.exp(-gate))) * hn).reshape(t, HC, H).sum(1) / HC
        live_t = np.array([not dead[i:i + 256].all() for i in range(0, t, 256)]).repeat(256)
        href = np.where((live_t & ~dead)[:, None], hmix, 0).astype(np.float32)
        injr = np.einsum("tsk,jsk->tsj", hn.reshape(t, HC, H), iw.astype(np.float64).reshape(HC, HC, H)).astype(np.float32)
        shr = np.repeat((~dead).astype(np.float32)[:, None], 2, 1)
        for n, a in (("x", x), ("xp", xp), ("y", y), ("pin", pin), ("info", info), ("x16n", x16n), ("href", href),
                     ("h16r", href.astype(np.float16)), ("injr", injr), ("shr", shr)):
            np.save(os.path.join(out, f"{pre}{n}_{tag}.npy"), a)
        tx, txp, th, tp, ti = _ty((t, W), "f16"), _ty((t, XS), "f16"), _ty((t, H), "f32"), _ty((t, HC, HC), "f32"), _ty((t, 4), "i32")
        t2, tr, tw, tg, tiw = _ty((t, 2), "f32"), _ty((t, R), "f16"), _ty((WB,), "i8"), _ty((W,), "f32"), _ty((HC * W,), "f32")
        th16, tir, tdp = _ty((t, H), "f16"), _ty((t, HC), "f32"), _ty((t, 4 * R), "f32")
        rd = lambda v, n, typ: f'  %{v} = check.file.read.npy path("{pre}{n}_{tag}.npy") : {typ}\n'
        rw = lambda v, n, typ: f'  %{v} = check.file.read.npy path("{pre}{n}.npy") : {typ}\n'
        z = lambda v, typ: f"  %{v} = check.generate.fill value(0.0) : {typ}\n"
        decl = (f"  %t = check.literal value({t}) : index\n  %nW = check.literal value({W}) : index\n"
                f"  %nR = check.literal value({R}) : index\n  %nH = check.literal value({H}) : index\n"
                + rd("y", "y", th) + rd("pin", "pin", tp) + rd("info", "info", ti) + rw("gam", "gam", tg) + rw("iw", "iw", tiw)
                + rw("wd", "wd", tw) + rw("wu", "wu", tw))
        def new(xin="xp"):
            return (rd("xn", xin, txp) + z("irn", tir) + z("ijn", tp) + z("hdpn", tdp) + z("shdn", t2) + z("hd16n", tr) + z("hn", th)
                    + z("h16n", th16) + z("shn", t2)
                    + f"  kernel.launch @{ppk}[%t](%t, %y, %pin, %xn, %gam, %iw, %irn, %ijn, %info) : [index](index, {th}, {tp}, {txp}, {tg}, {tiw}, {tir}, {tp}, {ti})\n"
                    f"  kernel.launch @{new_ks}[%t, %nR](%t, %nW, %nR, %xn, %irn, %gam, %wd, %hdpn) : [index, index](index, index, index, {txp}, {tir}, {tg}, {tw}, {tdp})\n"
                    f"  kernel.launch @g_hc_act_ks_f16_lv[%t](%t, %hdpn, %shdn, %hd16n, %info) : [index](index, {tdp}, {t2}, {tr}, {ti})\n"
                    f"  kernel.launch @{new_mx}[%t, %nW](%t, %nR, %nW, %hd16n, %shdn, %wu, %xn, %irn, %gam, %hn, %h16n, %shn) : [index, index](index, index, index, {tr}, {t2}, {tw}, {txp}, {tir}, {tg}, {th}, {th16}, {t2})\n")
        E = lambda a, b, typ, at, rt: f"  check.expect.close actual(%{a}) expected(%{b}) atol({at}) rtol({rt}) nan(different) : {typ}\n"
        refs = rd("x16n", "x16n", txp) + rd("href", "href", th) + rd("h16r", "h16r", th16) + rd("injr", "injr", tp) + rd("shr", "shr", t2)
        cases.append(f"check.case public @hc_xr_{tag} {{\n{decl}{new()}{refs}"
                     + E("xn", "x16n", txp, "1.0e-3", "2.0e-3") + E("ijn", "injr", tp, "1.0e-4", "1.0e-4")
                     + E("hn", "href", th, "2.0e-3", "1.0e-2") + E("h16n", "h16r", th16, "2.0e-3", "1.0e-2")
                     + E("shn", "shr", t2, "0.0", "0.0") + "  check.return\n}\n")
        if tag in ("t256_live65", "t4096_spans"):
            oldc = (rd("xo", "x", tx) + z("hn16", tx) + z("shno", t2) + z("ijo", tp) + z("hdpo", tdp) + z("shdo", t2) + z("hd16o", tr)
                    + z("ho", th) + z("h16o", th16) + z("sho", t2)
                    + f"  kernel.launch @{pp_old}[%t](%t, %y, %pin, %xo, %gam, %iw, %hn16, %ijo, %shno, %info) : [index](index, {th}, {tp}, {tx}, {tg}, {tiw}, {tx}, {tp}, {t2}, {ti})\n"
                    f"  kernel.launch @{old['ks']}[%t, %nR](%t, %nW, %nR, %hn16, %shno, %wd, %hdpo) : [index, index](index, index, index, {tx}, {t2}, {tw}, {tdp})\n"
                    f"  kernel.launch @g_hc_act_ks_f16_lv[%t](%t, %hdpo, %shdo, %hd16o, %info) : [index](index, {tdp}, {t2}, {tr}, {ti})\n"
                    f"  kernel.launch @{old['mx']}[%t, %nW](%t, %nR, %nW, %hd16o, %shdo, %wu, %hn16, %ho) : [index, index](index, index, index, {tr}, {t2}, {tw}, {tx}, {th})\n"
                    f"  kernel.launch @g_row_scale_f16_live_lv[%t](%t, %info, %nH, %ho, %sho, %h16o) : [index](index, {ti}, index, {th}, {t2}, {th16})\n")
            cases.append(f"check.case public @hc_xr_ab_{tag} {{\n  // ktest: gfx11-only\n{decl}{new()}{oldc}"
                         + E("ijn", "ijo", tp, "0.0", "0.0") + E("hn", "ho", th, "2.0e-3", "1.0e-2")
                         + E("h16n", "h16o", th16, "2.0e-3", "1.0e-2") + E("shn", "sho", t2, "0.0", "0.0") + "  check.return\n}\n")
        if cmb and tag in ("t256_live65", "t512_partial"):   # the folded MoE combine vs g_moe_combine_sorted16_lv + the pre kernel
            KU = int(re.search(r'kernel\.def export\("g_moe_combine_sorted16_lv"\).*?%pos_view = buffer\.view %pos\[%zero\] : buffer -> view<\[%tokens\]x(\d+)xi32>', lib, re.S).group(1))
            rows = t * KU + 128
            ys = (rng.standard_normal((rows, H)) * 0.3).astype(np.float16)
            pos = rng.permutation(rows)[:t * KU].reshape(t, KU).astype(np.int32)
            pos[rng.random((t, KU)) < 0.03] = -1   # unrouted slots
            wts = rng.uniform(0, 0.3, (t, KU)).astype(np.float32)
            sg = rng.uniform(0, 1, t).astype(np.float32)
            for n, a in (("ys", ys), ("pos", pos), ("wts", wts), ("sg", sg)):
                np.save(os.path.join(out, f"{pre}{n}_{tag}.npy"), a)
            tys, tk, tkf, tsg = _ty((rows, H), "f16"), _ty((t, KU), "i32"), _ty((t, KU), "f32"), _ty((t,), "f32")
            cin = (f"  %rows = check.literal value({rows}) : index\n" + rd("yse", "ys", tys) + rd("pos", "pos", tk) + rd("wts", "wts", tkf)
                   + rd("sg", "sg", tsg))
            def side(sfx, fold, comb=True):
                b = (rd(f"x{sfx}", "xp", txp) + rd(f"y{sfx}", "y", th) + z(f"ir{sfx}", tir) + z(f"ij{sfx}", tp))
                if fold:
                    return b + (f"  kernel.launch @{cmb}[%t](%t, %rows, %yse, %pos, %wts, %sg, %y{sfx}, %pin, %x{sfx}, %gam, %iw, %ir{sfx}, %ij{sfx}, %info) : "
                                f"[index](index, index, {tys}, {tk}, {tkf}, {tsg}, {th}, {tp}, {txp}, {tg}, {tiw}, {tir}, {tp}, {ti})\n")
                return b + ((f"  kernel.launch @g_moe_combine_sorted16_lv[%t](%t, %rows, %yse, %pos, %wts, %sg, %y{sfx}, %info) : "
                             f"[index](index, index, {tys}, {tk}, {tkf}, {tsg}, {th}, {ti})\n") if comb else "") + (
                    f"  kernel.launch @{ppk}[%t](%t, %y{sfx}, %pin, %x{sfx}, %gam, %iw, %ir{sfx}, %ij{sfx}, %info) : [index](index, {th}, {tp}, {txp}, {tg}, {tiw}, {tir}, {tp}, {ti})\n")
            ck = E("xc", "xs", txp, "0.0", "0.0") + E("irc", "irs", tir, "1.0e-5", "1.0e-5") + E("ijc", "ijs", tp, "1.0e-5", "1.0e-5")
            cases.append(f"check.case public @hc_cmb_{tag} {{\n{decl}{cin}{side('c', True)}{side('s', False)}{ck}  check.return\n}}\n")
            if tag == "t512_partial":   # without the combine on the reference side the checks must fail
                cases.append(f"check.case public @hc_cmb_{tag}_negcontrol {{\n{decl}{cin}{side('c', True)}{side('s', False, False)}{ck}  check.return\n}}\n")
        if tag == "t512_partial":   # the unpadded residual in the padded kernels: a row-stride error the checks must see
            np.save(os.path.join(out, f"{pre}xu_{tag}.npy"), np.concatenate([x.reshape(-1), np.zeros(t * pad, np.float16)]).reshape(t, XS))
            cases.append(f"check.case public @hc_xr_{tag}_negcontrol {{\n{decl}{new('xu')}" + rd("href", "href", th)
                         + E("hn", "href", th, "2.0e-3", "1.0e-2") + "  check.return\n}\n")
    return cases
