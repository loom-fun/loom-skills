"""Kernel unit test cases for e2b_opt and gen_assist fused head kernels (100% ktest coverage)."""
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

    # 4. PLE f32 matvecs (g_mv_f32_k256 / k1536, r1 and t4): token counts 1..5 (partial / multiple token groups),
    # accumulate on/off, vs NumPy float64 (tolerance of the generic f32 matvec cases: atol 2e-3, rtol 2e-3).
    # E2B_KTEST_NEG=1 adds a negative control per kernel whose expected output is perturbed (must FAIL).
    import os
    for K, n, kb in ((256, H, "k256"), (1536, PLE["dim"] if PLE else 0, "k1536")):
        if not n:
            continue
        w = (rng.standard_normal((n, K)) / np.sqrt(K)).astype(np.float32)
        save(f"e2b_mvf32_{kb}_w", w)
        for tg, kern in ((1, f"g_mv_f32_{kb}_r1"), (2, f"g_mv_f32_{kb}_t4_r1"), (3, f"g_mv_f32_{kb}_t4_r1"),
                         (4, f"g_mv_f32_{kb}_t4_r1"), (5, f"g_mv_f32_{kb}_t4_r1")):
            if f'export("{kern}")' not in llm_text:
                continue
            for acc in (0, 1):
                xs = rng.standard_normal((tg, K)).astype(np.float32)
                y0 = rng.standard_normal((tg, n)).astype(np.float32) if acc else np.zeros((tg, n), np.float32)
                ye = (xs.astype(np.float64) @ w.T.astype(np.float64) + y0).astype(np.float32)
                tag = f"e2b_mvf32_{kb}_t{tg}_a{acc}"
                save(f"{tag}_x", xs); save(f"{tag}_y0", y0); save(f"{tag}_e", ye)
                negs = [("", ye, False)]
                if os.environ.get("E2B_KTEST_NEG") == "1" and acc == 0:
                    bad = ye.copy(); bad[-1, -1] += 0.5
                    save(f"{tag}_bad", bad); negs.append(("_negctl", bad, True))
                for suffix, _, neg in negs:
                    efile = f"{tag}_bad" if neg else f"{tag}_e"
                    out.append(f"""check.case public @{tag}{suffix} {{
  %n = check.literal value({n}) : index
  %t = check.literal value({tg}) : index
  %acc = check.literal value({acc}) : i32
  %w = check.file.read.npy path("e2b_mvf32_{kb}_w{KS}.npy") : tensor<{n}x{K}xf32>
  %x = check.file.read.npy path("{tag}_x{KS}.npy") : tensor<{tg}x{K}xf32>
  %y = check.file.read.npy path("{tag}_y0{KS}.npy") : tensor<{tg}x{n}xf32>
  %e = check.file.read.npy path("{efile}{KS}.npy") : tensor<{tg}x{n}xf32>
  kernel.launch @{kern}[%n, %t](%n, %t, %acc, %x, %w, %y) : [index, index](index, index, i32, tensor<{tg}x{K}xf32>, tensor<{n}x{K}xf32>, tensor<{tg}x{n}xf32>)
  check.expect.close actual(%y) expected(%e) atol(2.0e-3) rtol(2.0e-3) nan(different) : tensor<{tg}x{n}xf32>
  check.return
}}
""")

    # 5. ASSIST_HEAD_Q4=1: g_prep_q8_0_q4_0 converts the assistant's Q8_0 head at load, g_as_head_mv_q4 + g_as_head_select read the copy.
    # x is a scaled large-norm row of the head itself, so the argmax is that row with a margin (a code at a rounding boundary moves a logit
    # by ~d x |x|, never the winner); the generator checks the case separates a nibble-order error (negative control).
    if 'export("g_as_head_mv_q4")' in llm_text and 'export("g_prep_q8_0_q4_0")' in llm_text:
        m_ch = re.search(r'export\("g_as_head_mv_q4"\)[\s\S]*?%chunks = index\.constant (\d+) : index', llm_text)
        CH = int(m_ch.group(1))
        srcs = cover_sources()
        as_src = next((s for s, _ in srcs[1:] if "token_embd.weight" in s["T"]), None)
        if as_src is not None:
            w_raw = as_src["raw"]("token_embd.weight")
            w_deq = as_src["deq"]("token_embd.weight").astype(np.float32)  # [V, 256]
            V, E = w_deq.shape
            nb = V * E // 32
            T_tok = 2
            blk = w_deq.reshape(-1, 32)
            m = blk[np.arange(nb), np.abs(blk).argmax(1)]
            d4 = m / np.float32(-8)
            id4 = np.divide(np.float32(1), d4, out=np.zeros_like(d4), where=d4 != 0)
            c4 = np.minimum(np.float32(15), np.floor(blk * id4[:, None] + np.float32(8.5)))
            d16 = d4.astype(np.float16).astype(np.float32)[:, None]
            W4 = ((c4 - 8) * d16).reshape(V, E)
            Wswap = (((np.roll(c4.reshape(-1, 2, 16), 1, axis=1).reshape(-1, 32)) - 8) * d16).reshape(V, E)   # negative control: low/high nibbles swapped
            rows = np.argsort(-np.linalg.norm(w_deq, axis=1))[:T_tok].astype(np.int32)   # the largest-norm rows: no other row's logit beats x . x
            x = (2.0 * w_deq[rows]).astype(np.float32)
            xa = q8_ref(x).astype(np.float64)
            ids = np.argmax(xa @ W4.astype(np.float64).T, axis=1).astype(np.int32)
            bad = np.argmax(xa @ Wswap.astype(np.float64).T, axis=1).astype(np.int32)
            assert (ids == rows).all() and not (bad == rows).any(), (ids, bad, rows)
            save("e2b_ash4_x", x); save("e2b_ash4_w", w_raw); save("e2b_ash4_e", ids)
            out.append(f"""check.case public @e2b_as_head_argmax_q4 {{
  %t = check.literal value({T_tok}) : index
  %k = check.literal value({E}) : index
  %b = check.literal value({nb}) : index
  %o = check.literal value(0) : i64
  %x = check.file.read.npy path("e2b_ash4_x{KS}.npy") : tensor<{T_tok}x{E}xf32>
  %w = check.file.read.npy path("e2b_ash4_w{KS}.npy") : tensor<{len(w_raw)}xi8>
  %w4 = check.generate.fill value(0) : tensor<{nb * 18}xi8>
  %xq = check.generate.fill value(0) : tensor<{T_tok}x{2 * E}xi8>
  %partials = check.generate.fill value(0.0) : tensor<{T_tok}x{CH}x2xf32>
  %out = check.generate.fill value(-1) : tensor<{T_tok}xi32>
  %exp = check.file.read.npy path("e2b_ash4_e{KS}.npy") : tensor<{T_tok}xi32>
  kernel.launch @g_prep_q8_0_q4_0[%b](%b, %o, %w4, %w) : [index](index, i64, tensor<{nb * 18}xi8>, tensor<{len(w_raw)}xi8>)
  kernel.launch @g_quant_q8[%t, %k](%t, %k, %x, %xq) : [index, index](index, index, tensor<{T_tok}x{E}xf32>, tensor<{T_tok}x{2 * E}xi8>)
  kernel.launch @g_as_head_mv_q4[%t](%t, %xq, %w4, %partials) : [index](index, tensor<{T_tok}x{2 * E}xi8>, tensor<{nb * 18}xi8>, tensor<{T_tok}x{CH}x2xf32>)
  kernel.launch @g_as_head_select[%t](%t, %partials, %out) : [index](index, tensor<{T_tok}x{CH}x2xf32>, tensor<{T_tok}xi32>)
  check.expect.equal actual(%out) expected(%exp) : tensor<{T_tok}xi32>
  check.return
}}
""")
    return out
