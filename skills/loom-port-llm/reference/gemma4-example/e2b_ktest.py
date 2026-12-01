"""Kernel unit test cases for e2b_opt and gen_assist fused head kernels (100% ktest coverage)."""
import os
import re
import numpy as np


def cases(llm_text, cfg, save, rng, KS, cover_sources, q8_ref):
    if not llm_text:
        return []
    out = []
    H = cfg["hidden"]
    L = cfg["layers"]
    PLE = cfg.get("ple")
    eps = float(cfg.get("post_norm_eps", cfg.get("rms_eps", 1e-6)))

    # 1. g_post_add and g_post_add_lv
    if 'export("g_post_add")' in llm_text:
        y = rng.standard_normal((3, H)).astype(np.float32)
        x = rng.standard_normal((3, H)).astype(np.float32)
        wp = (1.0 + 0.2 * rng.standard_normal(H)).astype(np.float32)
        rms = np.sqrt(np.mean(y.astype(np.float64) ** 2, axis=1, keepdims=True) + eps)
        xe = (x.astype(np.float64) + (y.astype(np.float64) / rms) * wp.astype(np.float64)).astype(np.float32)
        save("e2b_pa_y", y); save("e2b_pa_x", x); save("e2b_pa_wp", wp); save("e2b_pa_xe", xe)
        out.append(f"""check.case public @e2b_post_add {{
  %t = check.literal value(3) : index
  %y = check.file.read.npy path("e2b_pa_y{KS}.npy") : tensor<3x{H}xf32>
  %x = check.file.read.npy path("e2b_pa_x{KS}.npy") : tensor<3x{H}xf32>
  %wp = check.file.read.npy path("e2b_pa_wp{KS}.npy") : tensor<{H}xf32>
  %ex = check.file.read.npy path("e2b_pa_xe{KS}.npy") : tensor<3x{H}xf32>
  kernel.launch @g_post_add[%t](%t, %y, %wp, %x) : [index](index, tensor<3x{H}xf32>, tensor<{H}xf32>, tensor<3x{H}xf32>)
  check.expect.close actual(%x) expected(%ex) atol(1.0e-3) rtol(1.0e-3) nan(different) : tensor<3x{H}xf32>
  check.return
}}
""")
    if 'export("g_post_add_lv")' in llm_text:
        info = np.array([[0, 0, 1, 0], [0, 1, 0, 0], [0, 2, 1, 0]], dtype=np.int32)
        xe_lv = xe.copy(); xe_lv[1] = x[1]
        save("e2b_pa_info", info); save("e2b_pa_xe_lv", xe_lv)
        out.append(f"""check.case public @e2b_post_add_lv {{
  %t = check.literal value(3) : index
  %y = check.file.read.npy path("e2b_pa_y{KS}.npy") : tensor<3x{H}xf32>
  %x = check.file.read.npy path("e2b_pa_x{KS}.npy") : tensor<3x{H}xf32>
  %wp = check.file.read.npy path("e2b_pa_wp{KS}.npy") : tensor<{H}xf32>
  %info = check.file.read.npy path("e2b_pa_info{KS}.npy") : tensor<3x4xi32>
  %ex = check.file.read.npy path("e2b_pa_xe_lv{KS}.npy") : tensor<3x{H}xf32>
  kernel.launch @g_post_add_lv[%t](%t, %y, %wp, %x, %info) : [index](index, tensor<3x{H}xf32>, tensor<{H}xf32>, tensor<3x{H}xf32>, tensor<3x4xi32>)
  check.expect.close actual(%x) expected(%ex) atol(1.0e-3) rtol(1.0e-3) nan(different) : tensor<3x{H}xf32>
  check.return
}}
""")

    # 2. g_shared_gather and g_shared_scatter
    if 'export("g_shared_gather")' in llm_text and PLE:
        P = PLE["dim"]
        PW = L * P
        T_tok, TS = 8, 3
        meta = np.zeros(4 + TS * 9, dtype=np.int32)
        meta[0] = 2  # 2 active spans, 3rd inactive
        # span 0: cursor=0, len=5 -> last=4; span 1: cursor=5, len=3 -> last=7
        meta[4 + 0 * 9 + 0] = 5; meta[4 + 0 * 9 + 4] = 0
        meta[4 + 1 * 9 + 0] = 3; meta[4 + 1 * 9 + 4] = 5
        info = np.arange(T_tok * 4, dtype=np.int32).reshape(T_tok, 4) + 1
        x = rng.standard_normal((T_tok, H)).astype(np.float32)
        h = rng.standard_normal((T_tok, H)).astype(np.float32)
        ple = rng.standard_normal((T_tok, PW)).astype(np.float32)
        e_info = np.zeros((TS, 4), dtype=np.int32); e_info[0] = info[4]; e_info[1] = info[7]
        e_x = np.zeros((TS, H), dtype=np.float32); e_x[0] = x[4]; e_x[1] = x[7]
        e_h = np.zeros((TS, H), dtype=np.float32); e_h[0] = h[4]; e_h[1] = h[7]
        e_ple = np.zeros((TS, PW), dtype=np.float32); e_ple[0] = ple[4]; e_ple[1] = ple[7]
        hs_in = rng.standard_normal((TS, H)).astype(np.float32)
        e_h_sc = h.copy(); e_h_sc[4] = hs_in[0]; e_h_sc[7] = hs_in[1]
        for nm, arr in [
            ("e2b_sg_meta", meta), ("e2b_sg_info", info), ("e2b_sg_x", x), ("e2b_sg_h", h), ("e2b_sg_ple", ple),
            ("e2b_sg_einfo", e_info), ("e2b_sg_ex", e_x), ("e2b_sg_eh", e_h), ("e2b_sg_eple", e_ple),
            ("e2b_sg_hsin", hs_in), ("e2b_sg_ehsc", e_h_sc),
        ]:
            save(nm, arr)
        out.append(f"""check.case public @e2b_shared_gather_scatter {{
  %ts = check.literal value({TS}) : index
  %tok = check.literal value({T_tok}) : index
  %meta = check.file.read.npy path("e2b_sg_meta{KS}.npy") : tensor<{len(meta)}xi32>
  %info = check.file.read.npy path("e2b_sg_info{KS}.npy") : tensor<{T_tok}x4xi32>
  %x = check.file.read.npy path("e2b_sg_x{KS}.npy") : tensor<{T_tok}x{H}xf32>
  %h = check.file.read.npy path("e2b_sg_h{KS}.npy") : tensor<{T_tok}x{H}xf32>
  %ple = check.file.read.npy path("e2b_sg_ple{KS}.npy") : tensor<{T_tok}x{PW}xf32>
  %is = check.generate.fill value(99) : tensor<{TS}x4xi32>
  %xs = check.generate.fill value(99.0) : tensor<{TS}x{H}xf32>
  %hs = check.generate.fill value(99.0) : tensor<{TS}x{H}xf32>
  %ps = check.generate.fill value(99.0) : tensor<{TS}x{PW}xf32>
  %eis = check.file.read.npy path("e2b_sg_einfo{KS}.npy") : tensor<{TS}x4xi32>
  %exs = check.file.read.npy path("e2b_sg_ex{KS}.npy") : tensor<{TS}x{H}xf32>
  %ehs = check.file.read.npy path("e2b_sg_eh{KS}.npy") : tensor<{TS}x{H}xf32>
  %eps = check.file.read.npy path("e2b_sg_eple{KS}.npy") : tensor<{TS}x{PW}xf32>
  kernel.launch @g_shared_gather[%ts](%ts, %tok, %meta, %info, %x, %h, %ple, %is, %xs, %hs, %ps) : [index](index, index, tensor<{len(meta)}xi32>, tensor<{T_tok}x4xi32>, tensor<{T_tok}x{H}xf32>, tensor<{T_tok}x{H}xf32>, tensor<{T_tok}x{PW}xf32>, tensor<{TS}x4xi32>, tensor<{TS}x{H}xf32>, tensor<{TS}x{H}xf32>, tensor<{TS}x{PW}xf32>)
  check.expect.equal actual(%is) expected(%eis) : tensor<{TS}x4xi32>
  check.expect.close actual(%xs) expected(%exs) atol(0.0) rtol(0.0) nan(different) : tensor<{TS}x{H}xf32>
  check.expect.close actual(%hs) expected(%ehs) atol(0.0) rtol(0.0) nan(different) : tensor<{TS}x{H}xf32>
  check.expect.close actual(%ps) expected(%eps) atol(0.0) rtol(0.0) nan(different) : tensor<{TS}x{PW}xf32>
  %hsin = check.file.read.npy path("e2b_sg_hsin{KS}.npy") : tensor<{TS}x{H}xf32>
  %ehsc = check.file.read.npy path("e2b_sg_ehsc{KS}.npy") : tensor<{T_tok}x{H}xf32>
  kernel.launch @g_shared_scatter[%ts](%ts, %tok, %meta, %hsin, %h) : [index](index, index, tensor<{len(meta)}xi32>, tensor<{TS}x{H}xf32>, tensor<{T_tok}x{H}xf32>)
  check.expect.close actual(%h) expected(%ehsc) atol(0.0) rtol(0.0) nan(different) : tensor<{T_tok}x{H}xf32>
  check.return
}}
""")

    # 3. g_as_head_mv_q8 + g_as_head_select
    if 'export("g_as_head_mv_q8")' in llm_text and 'export("g_as_head_select")' in llm_text:
        m_ch = re.search(r'export\("g_as_head_mv_q8"\)[\s\S]*?%chunks = index\.constant (\d+) : index', llm_text)
        CH = int(m_ch.group(1))
        V = CH * 128
        # Find assistant token_embd.weight in cover_sources()
        srcs = cover_sources()
        as_src = next((s for s, _ in srcs[1:] if "token_embd.weight" in s["T"]), None)
        if as_src is not None:
            w_raw = as_src["raw"]("token_embd.weight")
            w_deq = as_src["deq"]("token_embd.weight")  # [V, 256]
            E = w_deq.shape[1]
            T_tok = 2
            x = rng.standard_normal((T_tok, E)).astype(np.float32)
            xa = q8_ref(x).astype(np.float64)
            logits = xa @ w_deq.astype(np.float64).T
            exp_ids = np.argmax(logits, axis=1).astype(np.int32)
            save("e2b_ash_x", x); save("e2b_ash_w", w_raw); save("e2b_ash_e", exp_ids)
            out.append(f"""check.case public @e2b_as_head_argmax {{
  %t = check.literal value({T_tok}) : index
  %k = check.literal value({E}) : index
  %x = check.file.read.npy path("e2b_ash_x{KS}.npy") : tensor<{T_tok}x{E}xf32>
  %w = check.file.read.npy path("e2b_ash_w{KS}.npy") : tensor<{len(w_raw)}xi8>
  %xq = check.generate.fill value(0) : tensor<{T_tok}x{2 * E}xi8>
  %partials = check.generate.fill value(0.0) : tensor<{T_tok}x{CH}x2xf32>
  %out = check.generate.fill value(-1) : tensor<{T_tok}xi32>
  %exp = check.file.read.npy path("e2b_ash_e{KS}.npy") : tensor<{T_tok}xi32>
  kernel.launch @g_quant_q8[%t, %k](%t, %k, %x, %xq) : [index, index](index, index, tensor<{T_tok}x{E}xf32>, tensor<{T_tok}x{2 * E}xi8>)
  kernel.launch @g_as_head_mv_q8[%t](%t, %xq, %w, %partials) : [index](index, tensor<{T_tok}x{2 * E}xi8>, tensor<{len(w_raw)}xi8>, tensor<{T_tok}x{CH}x2xf32>)
  kernel.launch @g_as_head_select[%t](%t, %partials, %out) : [index](index, tensor<{T_tok}x{CH}x2xf32>, tensor<{T_tok}xi32>)
  check.expect.equal actual(%out) expected(%exp) : tensor<{T_tok}xi32>
  check.return
}}
""")
    out += gd_short_cases(llm_text, save, KS)
    return out


# ======================================================================================================================
# 4. GD_SHORT / GD_SHORT_FUSE decode attention (serving-shaped: 4 rows, 3-token verify spans, a dead row in the
#    middle, more configured tokens than live ones, shuffled KV pages, visible 1 / 17 / 255 / 511 / 512 / 513 / 2046-2048,
#    tokens on both sides of the short-path threshold in one launch; the output starts at 99 so dead rows must be zeroed)
# ======================================================================================================================
GS_CTX = 2064   # context arg: 129 KV pages per row


def _gs_world():
    rng = np.random.default_rng(4501)   # this section's own stream
    R, blocks = 4, (GS_CTX + 15) // 16
    pages = R * blocks
    pool = pages * 16
    perm = rng.permutation(pages)
    orig = np.zeros(R * 10 + R * blocks, np.int32)
    for r in range(R):
        orig[r * 10 + 8] = (R * 10 + r * blocks) * 4   # record[4] (i64, little-endian low word): byte origin of the row's map
        orig[R * 10 + r * blocks: R * 10 + (r + 1) * blocks] = perm[r * blocks:(r + 1) * blocks]
    # arena: plane 0 = K, plane 1 = V (layer 0), 512 f16 per position slot. Unwritten slots hold finite noise.
    arena = (rng.standard_normal((2, pool, 512)) * 4.0).astype(np.float16)
    kv = rng.standard_normal((2, R, blocks * 16, 512)).astype(np.float16)
    for r in range(R):
        for pos in range(blocks * 16):
            slot = perm[r * blocks + pos // 16] * 16 + pos % 16
            arena[:, slot] = kv[:, r, pos]
    return rng, R, pool, orig, arena.reshape(-1), kv


def _gs_ref(kv, info, q, D, sliding):
    t = info.shape[0]
    o = np.zeros((t, 8, D))
    for i in range(t):
        r, pos, live = info[i, :3]
        if not live:
            continue
        lo = pos - 511 if (sliding and pos >= 512) else 0
        K = kv[0, r, lo:pos + 1, :D].astype(np.float64)
        V = kv[1, r, lo:pos + 1, :D].astype(np.float64)
        for h in range(8):
            sc = K @ q[i, h].astype(np.float64)
            pr = np.exp(sc - sc.max())
            o[i, h] = (pr / pr.sum()) @ V
    return o.reshape(t, 8 * D).astype(np.float32)


def gd_short_cases(llm_text, save, KS):
    if "// GD_SHORT (e2b_opt.py)" not in llm_text:
        return []
    rng, R, pool, orig, arena, kv = _gs_world()
    save("gs_orig", orig); save("gs_arena", arena)
    # (row, pos, live): verify spans (row 0 long, row 1 across 511/512/513), single tokens, a dead row with a garbage
    # position in the middle, and two configured-but-dead tokens at the end
    serve = [(0, 2045, 1), (0, 2046, 1), (0, 2047, 1), (1, 510, 1), (1, 511, 1), (1, 512, 1), (2, 0, 1), (3, 7, 0),
             (2, 16, 1), (3, 254, 1), (0, 0, 0), (0, 0, 0)]
    c4 = [(0, 1500, 1), (1, 3, 1), (2, 511, 1), (3, 200, 1)]
    out, neg = [], None
    for tag, toks in (("serve", serve), ("c4", c4)):
        info = np.zeros((len(toks), 4), np.int32)
        for i, (r, pos, live) in enumerate(toks):
            info[i] = (r, pos if live else 123456789, live, r)
        save(f"gs_info_{tag}", info)
        t = len(toks)
        for D, sliding in ((256, 1), (512, 0), (256, 0), (512, 1)):
            if f'export("gd{D}_attention_split")' not in llm_text:
                continue
            m = re.search(rf'export\("gd{D}_attention_split"\)[\s\S]*?%gs_sc = scalar\.constant (\S+) : f32', llm_text)
            if not m:
                continue
            scale = float(m.group(1))
            q = (rng.standard_normal((t, 8, D)) * (1.9 / np.sqrt(D))).astype(np.float32)
            e = _gs_ref(kv, info, q * np.float32(scale), D, sliding)
            nm = f"gs_{tag}_d{D}_s{sliding}"
            save(nm + "_q", q.reshape(t, -1)); save(nm + "_e", e)
            pa, pm = t * 8 * 64 * D, t * 8 * 64 * 2
            ins = f"""  %t = check.literal value({t}) : index
  %layer = check.literal value(0) : index
  %sliding = check.literal value({sliding}) : i32
  %ctx = check.literal value({GS_CTX}) : index
  %pool = check.literal value({pool}) : index
  %q = check.file.read.npy path("{nm}_q{KS}.npy") : tensor<{t}x{8 * D}xf32>
  %info = check.file.read.npy path("gs_info_{tag}{KS}.npy") : tensor<{t}x4xi32>
  %orig = check.file.read.npy path("gs_orig{KS}.npy") : tensor<{orig.size}xi32>
  %arena = check.file.read.npy path("gs_arena{KS}.npy") : tensor<{arena.size}xf16>
  %e = check.file.read.npy path("{nm}_e{KS}.npy") : tensor<{t}x{8 * D}xf32>
  %pacc = check.generate.fill value(7.0) : tensor<{pa}xf32>
  %pml = check.generate.fill value(7.0) : tensor<{pm}xf32>
  %o = check.generate.fill value(99.0) : tensor<{t}x{8 * D}xf32>
"""
            split = (f"  kernel.launch @gd{D}_attention_split[%t](%t, %layer, %sliding, %ctx, %pool, %q, %info, %orig, %arena, %pacc, %pml) : "
                     f"[index](index, index, i32, index, index, tensor<{t}x{8 * D}xf32>, tensor<{t}x4xi32>, tensor<{orig.size}xi32>, "
                     f"tensor<{arena.size}xf16>, tensor<{pa}xf32>, tensor<{pm}xf32>)\n"
                     f"  kernel.launch @gd{D}_attention_combine[%t](%t, %sliding, %info, %pacc, %pml, %q, %o) : [index](index, i32, "
                     f"tensor<{t}x4xi32>, tensor<{pa}xf32>, tensor<{pm}xf32>, tensor<{t}x{8 * D}xf32>, tensor<{t}x{8 * D}xf32>)\n")
            chk = f"  check.expect.approximate actual(%o) expected(%e) atol(3.0e-3) rtol(3.0e-3) nan(different) : tensor<{t}x{8 * D}xf32>, tensor<{t}x{8 * D}xf32>\n"
            out.append(f"check.case public @e2b_{nm} {{\n{ins}{split}{chk}  check.return\n}}\n")
            if neg is None and D == 256:   # negative control: the same launch, compared with its 99-fill (must FAIL)
                fill = f"  %f = check.generate.fill value(99.0) : tensor<{t}x{8 * D}xf32>\n"
                nchk = chk.replace("expected(%e)", "expected(%f)").replace("atol(3.0e-3) rtol(3.0e-3)", "atol(0.0) rtol(0.0)")
                neg = f"check.case public @e2b_gs_negative_control {{\n{ins}{fill}{split}{nchk}  check.return\n}}\n"
            if D == 256 and 'export("gd256_attention_fused")' in llm_text:
                fused = "".join(
                    f"  kernel.launch @gd256_attention_fused[%t](%t, %layer, %sliding, %ctx, %pool, %q, %info, %orig, %arena, %pacc, %pml, {o}, %ctr) : "
                    f"[index](index, index, i32, index, index, tensor<{t}x{8 * D}xf32>, tensor<{t}x4xi32>, tensor<{orig.size}xi32>, "
                    f"tensor<{arena.size}xf16>, tensor<{pa}xf32>, tensor<{pm}xf32>, tensor<{t}x{8 * D}xf32>, tensor<{t}xi32>)\n"
                    for o in ("%o", "%o2"))   # twice: the second launch needs the counters the first one reset
                fchk = chk + chk.replace("actual(%o)", "actual(%o2)")
                out.append(f"check.case public @e2b_{nm}_fused {{\n{ins}  %o2 = check.generate.fill value(99.0) : tensor<{t}x{8 * D}xf32>\n"
                           f"  %ctr = check.generate.fill value(77) : tensor<{t}xi32>\n"
                           f"  kernel.launch @gd_ctr_zero[%t](%t, %ctr) : [index](index, tensor<{t}xi32>)\n{fused}{fchk}  check.return\n}}\n")
    if neg is not None:   # run apart: loom-test <llm.loom + this file> --device=amdgpu --xfail=@e2b_gs_negative_control=EXPECT/003
        import __main__
        d = getattr(__main__, "out", None)
        if isinstance(d, str) and os.path.isdir(d):
            open(os.path.join(d, "gs_negative.loom-test"), "w").write(neg)
    return out
