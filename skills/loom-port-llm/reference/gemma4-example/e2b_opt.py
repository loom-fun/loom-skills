"""Gemma-4-E2B opt-in performance passes (all default OFF; legacy programs byte-identical when unset).

Env switches:
  QUANT_Q8_FAST=1       wave-coalesced 100%-bit-exact g_quant_q8 + prune dead g_quant_q8 launches (70 PLE calls/step)
  POST_ADD_DEAD_NORM=1  post-FFN g_post_add[_lv] when PLE overwrites %h right after (saves 35 dead RMSNorms/step)
  MV_F32_PACK=1         coalesced full-wave F32 matvecs for K=256 (4 rows/wave) and K=1536 (1 row/wave)
  MV_F32_PACK_T=1       fully unrolled K-loop (all weight loads in flight) for the multi-token _t4 f32 matvecs (bit-exact); _U1=1 same for single-token
  PRUNE_SHARED_GATHER=1 gather <=16 span-tail rows at kv_shared_from in @llm_advance prefill, run shared layers on them
  GD512_MT=1            multi-token span-sharing in gd512_attention_split for pos >= 4096 (bit-exact, 2..4 tokens)
"""
import os
import re


def _on(name):
    return os.environ.get(name, "0").strip().lower() not in ("", "0", "false", "no", "off")


# ======================================================================================================================
# 1. Wave-coalesced bit-exact g_quant_q8 + dead g_quant_q8 launch elimination
# ======================================================================================================================
FAST_QUANT_Q8 = r"""// Planar Q8 activations (wave-per-group, 100% coalesced, bit-exact with scalar g_quant_q8):
// 4 waves (128 threads) per workgroup; each wave quantizes one 32-element group (1 float per lane).
kernel.def export("g_quant_q8") @g_quant_q8(%rows: index, %width: index) {
  %c1 = index.constant 1 : index
  %c3 = index.constant 3 : index
  %c4 = index.constant 4 : index
  %c32 = index.constant 32 : index
  %c128 = index.constant 128 : index
  %groups = index.div %width, %c32 : index
  %gp = index.add %groups, %c3 : index
  %wgs = index.div %gp, %c4 : index
  kernel.launch.config workgroups(%wgs, %rows, %c1) workgroup_size(%c128, %c1, %c1) : index
} launch(%rows_arg: index, %width_arg: index, %x: buffer, %xq: buffer) {
  %rows = index.assume %rows_arg [range(%rows_arg, 1, 8192)] : index
  %width = index.assume %width_arg [range(%width_arg, 32, 262144), multiple_of(%width_arg, 32)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c4 = index.constant 4 : index
  %c32 = index.constant 32 : index
  %zero_f = scalar.constant 0.0 : f32
  %c127 = scalar.constant 127.0 : f32
  %groups = index.div %width, %c32 : index
  %wg = kernel.workgroup.id<x> : index
  %row_id = kernel.workgroup.id<y> : index
  %row = index.assume %row_id [lt(%row_id, %rows)] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, 3)] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %gbase = index.mul %wg, %c4 : index
  %gi = index.add %gbase, %wave : index
  %ok = index.cmp ult, %gi, %groups : index
  scf.if %ok {
    %g = index.assume %gi [lt(%gi, %groups)] : index
    %x_view = buffer.view %x[%zero] : buffer -> view<[%rows]x[%groups]x32xf32>
    %q_view = buffer.view %xq[%zero] : buffer -> view<[%rows]x[%groups]x32xi8>
    %m_bytes = index.cast %width : index to offset
    %m_off = index.scale %rows, %m_bytes : index, offset -> offset
    %m_view = buffer.view %xq[%m_off] : buffer -> view<[%rows]x[%groups]x2xf32>
    %v = view.load %x_view[%row, %g, %lane] : view<[%rows]x[%groups]x32xf32> -> f32
    %a = scalar.absf %v : f32
    %amax0 = kernel.subgroup.reduce<maxnumf> %a : f32
    %amax = scalar.maxnumf %amax0, %zero_f : f32
    %d = scalar.divf %amax, %c127 : f32
    %nz = scalar.cmpf one, %amax, %zero_f : f32
    %sc = scalar.divf %v, %d : f32
    %rd = scalar.roundf %sc : f32
    %rs = scf.select %nz, %rd, %zero_f : f32
    %qi = scalar.fptosi %rs : f32 to i32
    %q = scalar.trunci %qi : i32 to i8
    view.store %q, %q_view[%row, %g, %lane] : i8, view<[%rows]x[%groups]x32xi8>
    %qsi = kernel.subgroup.reduce<addi> %qi : i32
    %lead = index.cmp eq, %lane, %c0 : index
    scf.if %lead {
      %qsf = scalar.sitofp %qsi : i32 to f32
      %dh = scalar.fptrunc %d : f32 to f16
      %da = scalar.extf %dh : f16 to f32
      %meta = vector.from_elements %da, %qsf : vector<2xf32>
      vector.store %meta, %m_view[%row, %g, %c0] : vector<2xf32>, view<[%rows]x[%groups]x2xf32>
    }
  }
  kernel.return
}
"""


def _prune_dead_quant_in_cmd(body):
    """Drop `else { kernel.launch @g_quant_q8(... -> %buf) }` when %buf is never read before being overwritten or cmd end."""
    pat = re.compile(
        r"(\} else \{\n\s*kernel\.launch @g_quant_q8\[[^\]]*\]\([^,]+, [^,]+, [^,]+, (%\w+)\) : \[index, index\]\(index, index, buffer, buffer\)\n\s*\})"
    )
    out = []
    pos = 0
    dropped = 0
    for m in pat.finditer(body):
        buf = m.group(2)
        after = body[m.end():]
        # Scan until the next g_quant_q8 writing the SAME buf, or next layer marker, or command.return
        stop = len(after)
        for s_pat in (
            rf"kernel\.launch @g_quant_q8\[[^\]]*\]\([^)]*, {re.escape(buf)}\)",
            r"// ---- layer \d+",
            r"\bcommand\.return\b",
        ):
            sm = re.search(s_pat, after)
            if sm and sm.start() < stop:
                stop = sm.start()
        window = after[:stop]
        if not re.search(rf"{re.escape(buf)}\b", window):
            out.append(body[pos:m.start()])
            out.append("}")
            pos = m.end()
            dropped += 1
    out.append(body[pos:])
    return "".join(out), dropped


def fast_quant_q8(text):
    if not _on("QUANT_Q8_FAST"):
        return text
    # Replace @g_quant_q8 definition
    a = text.find('kernel.def export("g_quant_q8")')
    if a >= 0:
        b = text.index("  kernel.return\n}\n", a) + len("  kernel.return\n}\n")
        text = text[:a] + FAST_QUANT_Q8 + text[b:]
    # Prune dead g_quant_q8 launches inside command.def blocks
    parts = re.split(r"(?m)^(?=command\.def )", text)
    total = 0
    for i in range(1, len(parts)):
        parts[i], n = _prune_dead_quant_in_cmd(parts[i])
        total += n
    print(f"e2b_opt fast_quant_q8: replaced g_quant_q8, pruned {total} dead launches")
    return "".join(parts)


# ======================================================================================================================
# 2. Eliminate dead second RMSNorm in post-FFN g_post_add_norm (when PLE immediately overwrites %h)
# ======================================================================================================================
def _post_add_kernels(H, eps, post_eps):
    base = f"""
// x = x + rmsnorm(y) * post_w (no dead second norm: PLE overwrites %h right after).
kernel.def export("g_post_add") @g_post_add(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %y: buffer, %pw: buffer, %x: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [range(%token_id, 0, 2147483646), lt(%token_id, %tokens)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c256i = index.constant 256 : index
  %width = index.constant {H} : index
  %zero_f = scalar.constant 0.0 : f32
  %y_view = buffer.view %y[%zero] : buffer -> view<[%tokens]x{H}xf32>
  %pw_view = buffer.view %pw[%zero] : buffer -> view<{H}xf32>
  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{H}xf32>
  %py_sq = scf.for %c0v = [%lane to %width step %c256i](%acc = %zero_f : f32) -> (f32) {{
    %c = index.assume %c0v [range(%c0v, 0, {H - 1})] : index
    %yv = view.load %y_view[%token, %c] : view<[%tokens]x{H}xf32> -> f32
    %next = scalar.fmaf %yv, %yv, %acc : f32
    scf.yield %next : f32
  }}
  %py_sum = kernel.workgroup.reduce<addf> %py_sq : f32
  %count = scalar.constant {float(H)!r} : f32
  %py_mean = scalar.divf %py_sum, %count : f32
  %peps = scalar.constant {post_eps!r} : f32
  %py_st = scalar.addf %py_mean, %peps : f32
  %py_inv = scalar.rsqrtf %py_st : f32
  scf.for %c0v = [%lane to %width step %c256i] {{
    %c = index.assume %c0v [range(%c0v, 0, {H - 1})] : index
    %yv = view.load %y_view[%token, %c] : view<[%tokens]x{H}xf32> -> f32
    %pwv = view.load %pw_view[%c] : view<{H}xf32> -> f32
    %xv = view.load %x_view[%token, %c] : view<[%tokens]x{H}xf32> -> f32
    %yn = scalar.mulf %yv, %py_inv : f32
    %ys = scalar.mulf %yn, %pwv : f32
    %res = scalar.addf %xv, %ys : f32
    view.store %res, %x_view[%token, %c] : f32, view<[%tokens]x{H}xf32>
  }}
  kernel.return
}}
"""
    lv = base.replace('export("g_post_add") @g_post_add(', 'export("g_post_add_lv") @g_post_add_lv(')
    lv = lv.replace("%x: buffer) {", "%x: buffer, %info: buffer) {", 1)
    lv = lv.replace(
        "  %y_view = buffer.view %y[%zero]",
        "  %lv_c0 = scalar.constant 0 : i32\n  %lv_iv = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>\n"
        "  %lv_l = view.load %lv_iv[%token, 2] : view<[%tokens]x4xi32> -> i32\n"
        "  %lv_ok = scalar.cmpi ne, %lv_l, %lv_c0 : i32\n  scf.if %lv_ok {\n  %y_view = buffer.view %y[%zero]",
        1,
    )
    lv = lv.replace("  kernel.return\n}", "  }\n  kernel.return\n}", 1)
    return base + lv


def remove_dead_post_ffn_norm(text, cfg):
    if not _on("POST_ADD_DEAD_NORM") or not cfg.get("ple") or not cfg.get("post_norms"):
        return text
    H = cfg["hidden"]
    eps = cfg.get("rms_eps", 1e-6)
    post_eps = cfg.get("post_norm_eps", eps)
    # Match post-FFN g_post_add_norm[_lv] right before PLE's inp_gate row_scale (never touches post-attn norm!)
    # Pattern:
    #   kernel.launch @g_post_add_norm_lv[%t](%t, %y, %post_ffn_N, %x, %next_norm_N, %h, %info) : ...
    #   kernel.launch @g_post_add_norm[%t](%t, %y, %post_ffn_N, %x, %next_norm_N, %h) : ...
    n_lv = 0
    n_plain = 0

    def sub_lv(m):
        nonlocal n_lv
        n_lv += 1
        return f"kernel.launch @g_post_add_lv[%t](%t, %y, {m.group(1)}, %x, {m.group(2)}) : [index](index, buffer, view<{H}xf32>, buffer, buffer)"

    def sub_plain(m):
        nonlocal n_plain
        n_plain += 1
        return f"kernel.launch @g_post_add[%t](%t, %y, {m.group(1)}, %x) : [index](index, buffer, view<{H}xf32>, buffer)"

    text = re.sub(
        rf"kernel\.launch @g_post_add_norm_lv\[%t\]\(%t, %y, (%post_ffn_\d+), %x, %next_norm_\d+, %h, (%\w+)\) : \[index\]\(index, buffer, view<{H}xf32>, buffer, view<{H}xf32>, buffer, buffer\)",
        sub_lv,
        text,
    )
    text = re.sub(
        rf"kernel\.launch @g_post_add_norm\[%t\]\(%t, %y, (%post_ffn_\d+), %x, %next_norm_\d+, %h\) : \[index\]\(index, buffer, view<{H}xf32>, buffer, view<{H}xf32>, buffer\)",
        sub_plain,
        text,
    )
    if n_lv or n_plain:
        ins = text.index("command.def ")
        ins = text.rfind("\n", 0, ins) + 1
        text = text[:ins] + _post_add_kernels(H, eps, post_eps) + "\n" + text[ins:]
    print(f"e2b_opt remove_dead_post_ffn_norm: replaced {n_lv} lv + {n_plain} plain launches")
    return text


# ======================================================================================================================
# 3. Coalesced full-wave F32 matvecs for K=256 (4 rows/wave) and K=1536 (1 row/wave)
# ======================================================================================================================
def _unrolled_mv_loop(TG, nb, w_idx, x_idx, wv_view, xv_view):
    """Fully unrolled K-loop: every weight and activation load is issued before the first FMA so the wave keeps all
    nb weight loads in flight (the scf.for form serializes one DRAM round trip per iteration). Same per-lane FMA
    order as the loop -> bit-exact. Defines %af0..%af{TG-1}."""
    L = []
    for b in range(nb):
        L.append(f"  %cb{b} = index.constant {b} : index")
    for b in range(nb):
        L.append(f"  %wv{b} = vector.load %wv_all[{w_idx(b)}] : {wv_view} -> vector<4xf32>")
    for b in range(nb):
        for j in range(TG):
            L.append(f"  %x{j}_{b} = vector.load %xv[{x_idx(b, j)}] : {xv_view} -> vector<4xf32>")
    for j in range(TG):
        L.append(f"  %a{j}_0 = vector.splat %zero_f : vector<4xf32>")
    for b in range(nb):
        for j in range(TG):
            dst = f"%af{j}" if b == nb - 1 else f"%a{j}_{b + 1}"
            L.append(f"  {dst} = vector.fmaf %wv{b}, %x{j}_{b}, %a{j}_{b} : vector<4xf32>")
    return "\n".join(L)


def _mv_f32_k256_packed(TG, unroll=False):
    name = f"g_mv_f32_k256{'_t' + str(TG) if TG > 1 else ''}_r1"
    # 1 wave (32 lanes) = 4 rows x 8 lanes/row. Each lane loads vector<4xf32> at b*32 + grp*4 (b=0..7) -> 100% coalesced!
    x_loads = []
    accs_init = []
    accs_types = []
    fma_body = []
    reduces = []
    for j in range(TG):
        accs_init.append(f"%a{j} = %z4 : vector<4xf32>")
        accs_types.append("vector<4xf32>")
        fma_body.append(f"    %x{j} = vector.load %xv[%tok{j}, %b, %grp, %c0] : view<[%tokens]x8x8x4xf32> -> vector<4xf32>")
        fma_body.append(f"    %na{j} = vector.fmaf %wv, %x{j}, %a{j} : vector<4xf32>")
        reduces.append(f"""  %s{j}_0 = vector.reduce<addf> %af{j}, %zero_f : vector<4xf32>, f32
  %s{j}_4, %u{j}_4 = kernel.subgroup.shuffle<xor> %s{j}_0, %c4_i32, %c32_i32 : f32, i32, i32
  %s{j}_a = scalar.addf %s{j}_0, %s{j}_4 : f32
  %s{j}_2, %u{j}_2 = kernel.subgroup.shuffle<xor> %s{j}_a, %c2_i32, %c32_i32 : f32, i32, i32
  %s{j}_b = scalar.addf %s{j}_a, %s{j}_2 : f32
  %s{j}_1, %u{j}_1 = kernel.subgroup.shuffle<xor> %s{j}_b, %c1_i32, %c32_i32 : f32, i32, i32
  %val{j} = scalar.addf %s{j}_b, %s{j}_1 : f32
  %st{j} = scalar.andi %is_g0, %in{j} : i1
  scf.if %st{j} {{
    func.call @g_store_row(%y, %tokens, %n, %tok{j}, %row, %val{j}, %accumulate) : (buffer, index, index, index, index, f32, i32) -> ()
  }}""")
    tok_setup = []
    for j in range(TG):
        tok_setup.append(f"""  %cj_{j} = index.constant {j} : index
  %tr{j} = index.add %tbase, %cj_{j} : index
  %in{j} = index.cmp ult, %tr{j}, %tokens : index
  %tc{j} = scf.select %in{j}, %tr{j}, %c0 : index
  %tok{j} = index.assume %tc{j} [lt(%tc{j}, %tokens)] : index""")
    res_names = ", ".join(f"%af{j}" for j in range(TG))
    yield_names = ", ".join(f"%na{j}" for j in range(TG))
    if unroll:
        loop = _unrolled_mv_loop(TG, 8, lambda b: f"%row, %cb{b}, %grp, %c0", lambda b, j: f"%tok{j}, %cb{b}, %grp, %c0",
                                 "view<[%n]x8x8x4xf32>", "view<[%tokens]x8x8x4xf32>")
    else:
        loop = f"""  {res_names} = scf.for %b = [%c0 to %c8 step %c1]({", ".join(accs_init)}) -> ({", ".join(accs_types)}) {{
    %wv = vector.load %wv_all[%row, %b, %grp, %c0] : view<[%n]x8x8x4xf32> -> vector<4xf32>
{chr(10).join(fma_body)}
    scf.yield {yield_names} : {", ".join(accs_types)}
  }}"""
    return f"""// Coalesced 4-rows-per-wave F32 matvec (K=256, TG={TG}): 100% lane utilization, 128B coalesced loads, zero barriers.
kernel.def export("{name}") @{name}(%n: index, %tokens: index) {{
  %c1 = index.constant 1 : index
  %c4 = index.constant 4 : index
  %c32 = index.constant 32 : index
  %cTG = index.constant {TG} : index
  %cTGm1 = index.constant {TG - 1} : index
  %n_wg = index.div %n, %c4 : index
  %tp = index.add %tokens, %cTGm1 : index
  %t_wg = index.div %tp, %cTG : index
  kernel.launch.config workgroups(%n_wg, %t_wg, %c1) workgroup_size(%c32, %c1, %c1) : index
}} launch(%n_arg: index, %tokens_arg: index, %accumulate: i32, %x: buffer, %w: buffer, %y: buffer) {{
  %n = index.assume %n_arg [range(%n_arg, 4, 262144), multiple_of(%n_arg, 4)] : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %wg = kernel.workgroup.id<x> : index
  %tg = kernel.workgroup.id<y> : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c4 = index.constant 4 : index
  %c8 = index.constant 8 : index
  %cTG = index.constant {TG} : index
  %sub_row = index.div %lane, %c8 : index
  %grp_raw = index.rem %lane, %c8 : index
  %grp = index.assume %grp_raw [range(%grp_raw, 0, 7)] : index
  %row0 = index.mul %wg, %c4 : index
  %row_raw = index.add %row0, %sub_row : index
  %row = index.assume %row_raw [lt(%row_raw, %n)] : index
  %tbase = index.mul %tg, %cTG : index
{chr(10).join(tok_setup)}
  %xv = buffer.view %x[%zero] : buffer -> view<[%tokens]x8x8x4xf32>
  %wv_all = buffer.view %w[%zero] : buffer -> view<[%n]x8x8x4xf32>
  %zero_f = scalar.constant 0.0 : f32
  %z4 = vector.splat %zero_f : vector<4xf32>
{loop}
  %c4_i32 = scalar.constant 4 : i32
  %c2_i32 = scalar.constant 2 : i32
  %c1_i32 = scalar.constant 1 : i32
  %c32_i32 = scalar.constant 32 : i32
  %is_g0 = index.cmp eq, %grp, %c0 : index
{chr(10).join(reduces)}
  kernel.return
}}
"""


def _mv_f32_k1536_packed(TG, unroll=False):
    name = f"g_mv_f32_k1536{'_t' + str(TG) if TG > 1 else ''}_r1"
    # 1 wave (32 lanes) = 1 row. K=1536 = 12 chunks of 128 floats (32 lanes x vector<4xf32>) -> 100% coalesced!
    accs_init = []
    accs_types = []
    fma_body = []
    reduces = []
    for j in range(TG):
        accs_init.append(f"%a{j} = %z4 : vector<4xf32>")
        accs_types.append("vector<4xf32>")
        fma_body.append(f"    %x{j} = vector.load %xv[%tok{j}, %b, %lane, %c0] : view<[%tokens]x12x32x4xf32> -> vector<4xf32>")
        fma_body.append(f"    %na{j} = vector.fmaf %wv, %x{j}, %a{j} : vector<4xf32>")
        reduces.append(f"""  %s{j}_0 = vector.reduce<addf> %af{j}, %zero_f : vector<4xf32>, f32
  %val{j} = kernel.subgroup.reduce<addf> %s{j}_0 : f32
  %st{j} = scalar.andi %is_l0, %in{j} : i1
  scf.if %st{j} {{
    func.call @g_store_row(%y, %tokens, %n, %tok{j}, %row, %val{j}, %accumulate) : (buffer, index, index, index, index, f32, i32) -> ()
  }}""")
    tok_setup = []
    for j in range(TG):
        tok_setup.append(f"""  %cj_{j} = index.constant {j} : index
  %tr{j} = index.add %tbase, %cj_{j} : index
  %in{j} = index.cmp ult, %tr{j}, %tokens : index
  %tc{j} = scf.select %in{j}, %tr{j}, %c0 : index
  %tok{j} = index.assume %tc{j} [lt(%tc{j}, %tokens)] : index""")
    res_names = ", ".join(f"%af{j}" for j in range(TG))
    yield_names = ", ".join(f"%na{j}" for j in range(TG))
    if unroll:
        loop = _unrolled_mv_loop(TG, 12, lambda b: f"%row, %cb{b}, %lane, %c0", lambda b, j: f"%tok{j}, %cb{b}, %lane, %c0",
                                 "view<[%n]x12x32x4xf32>", "view<[%tokens]x12x32x4xf32>")
    else:
        loop = f"""  {res_names} = scf.for %b = [%c0 to %c12 step %c1]({", ".join(accs_init)}) -> ({", ".join(accs_types)}) {{
    %wv = vector.load %wv_all[%row, %b, %lane, %c0] : view<[%n]x12x32x4xf32> -> vector<4xf32>
{chr(10).join(fma_body)}
    scf.yield {yield_names} : {", ".join(accs_types)}
  }}"""
    return f"""// Coalesced 1-row-per-wave F32 matvec (K=1536, TG={TG}): 100% lane utilization, 512B coalesced loads, zero barriers.
kernel.def export("{name}") @{name}(%n: index, %tokens: index) {{
  %c1 = index.constant 1 : index
  %c32 = index.constant 32 : index
  %cTG = index.constant {TG} : index
  %cTGm1 = index.constant {TG - 1} : index
  %tp = index.add %tokens, %cTGm1 : index
  %t_wg = index.div %tp, %cTG : index
  kernel.launch.config workgroups(%n, %t_wg, %c1) workgroup_size(%c32, %c1, %c1) : index
}} launch(%n_arg: index, %tokens_arg: index, %accumulate: i32, %x: buffer, %w: buffer, %y: buffer) {{
  %n = index.assume %n_arg [range(%n_arg, 1, 262144)] : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %row_id = kernel.workgroup.id<x> : index
  %row = index.assume %row_id [lt(%row_id, %n)] : index
  %tg = kernel.workgroup.id<y> : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c12 = index.constant 12 : index
  %cTG = index.constant {TG} : index
  %tbase = index.mul %tg, %cTG : index
{chr(10).join(tok_setup)}
  %xv = buffer.view %x[%zero] : buffer -> view<[%tokens]x12x32x4xf32>
  %wv_all = buffer.view %w[%zero] : buffer -> view<[%n]x12x32x4xf32>
  %zero_f = scalar.constant 0.0 : f32
  %z4 = vector.splat %zero_f : vector<4xf32>
{loop}
  %is_l0 = index.cmp eq, %lane, %c0 : index
{chr(10).join(reduces)}
  kernel.return
}}
"""


def pack_f32_mv(text):
    # MV_F32_PACK_T=1: fully unrolled (all loads in flight) multi-token t4 kernels (bit-exact with MV_F32_PACK).
    # MV_F32_PACK_U1=1: same unrolling for the single-token r1 kernels.
    pack, ut, u1 = _on("MV_F32_PACK"), _on("MV_F32_PACK_T"), _on("MV_F32_PACK_U1")
    if not (pack or ut or u1):
        return text
    replaced = []
    for name, gen, enabled in (
        ("g_mv_f32_k256_r1", lambda: _mv_f32_k256_packed(1, u1), pack or u1),
        ("g_mv_f32_k256_t4_r1", lambda: _mv_f32_k256_packed(4, ut), pack or ut),
        ("g_mv_f32_k1536_r1", lambda: _mv_f32_k1536_packed(1, u1), pack or u1),
        ("g_mv_f32_k1536_t4_r1", lambda: _mv_f32_k1536_packed(4, ut), pack or ut),
    ):
        a = text.find(f'kernel.def export("{name}")')
        if enabled and a >= 0:
            b = text.index("  kernel.return\n}\n", a) + len("  kernel.return\n}\n")
            text = text[:a] + gen() + text[b:]
            replaced.append(name)
    print(f"e2b_opt pack_f32_mv: replaced {replaced}")
    return text


# ======================================================================================================================
# 4. Gathered-tail shared-KV layers in @llm_advance (PRUNE_SHARED_GATHER=1)
# ======================================================================================================================
def _shared_gather_kernels(H, L, P):
    PLE_W = L * P
    return f"""
// Gather each active span's tail token (cursor + length - 1) for KV-shared layers in prefill (@llm_advance).
kernel.def export("g_shared_gather") @g_shared_gather(%ts: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%ts, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%ts_arg: index, %tokens_arg: index, %metadata: buffer, %info: buffer, %x: buffer, %h: buffer, %ple: buffer, %info_s: buffer, %x_s: buffer, %h_s: buffer, %ple_s: buffer) {{
  %ts = index.assume %ts_arg [range(%ts_arg, 1, 16)] : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %s_id = kernel.workgroup.id<x> : index
  %s = index.assume %s_id [lt(%s_id, %ts)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c16_o = index.constant 16 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c4 = index.constant 4 : index
  %c256i = index.constant 256 : index
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %zero_f = scalar.constant 0.0 : f32
  %hdr = buffer.view %metadata[%zero] : buffer -> view<4xi32>
  %cnt32 = view.load %hdr[0] : view<4xi32> -> i32
  %cnt_b = scalar.assume %cnt32 [range(%cnt32, 0, 8192)] : i32
  %cnt = index.cast %cnt_b : i32 to index
  %in_cnt = index.cmp ult, %s, %cnt : index
  %recs = buffer.view %metadata[%c16_o] : buffer -> view<[%ts]x9xi32>
  %len32 = scf.if %in_cnt -> (i32) {{
    %lv = view.load %recs[%s, 0] : view<[%ts]x9xi32> -> i32
    scf.yield %lv : i32
  }} else {{
    scf.yield %c0_i32 : i32
  }}
  %cur32 = scf.if %in_cnt -> (i32) {{
    %cv = view.load %recs[%s, 4] : view<[%ts]x9xi32> -> i32
    scf.yield %cv : i32
  }} else {{
    scf.yield %c0_i32 : i32
  }}
  %nonempty = scalar.cmpi sgt, %len32, %c0_i32 : i32
  %end32 = scalar.addi %cur32, %len32 : i32
  %last32 = scalar.subi %end32, %c1_i32 : i32
  %last_b = scalar.assume %last32 [range(%last32, -1, 8191)] : i32
  %last_ok = scalar.cmpi sge, %last32, %c0_i32 : i32
  %last_pos = scalar.maxsi %last_b, %c0_i32 : i32
  %last_i = index.cast %last_pos : i32 to index
  %in_tok = index.cmp ult, %last_i, %tokens : index
  %a0 = scalar.andi %in_cnt, %nonempty : i1
  %a1 = scalar.andi %a0, %last_ok : i1
  %active = scalar.andi %a1, %in_tok : i1
  %last_sel = scf.select %active, %last_i, %c0 : index
  %last = index.assume %last_sel [lt(%last_sel, %tokens)] : index
  %iv = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %ivs = buffer.view %info_s[%zero] : buffer -> view<[%ts]x4xi32>
  %is_i = index.cmp ult, %lane, %c4 : index
  scf.if %is_i {{
    %col = index.assume %lane [range(%lane, 0, 3)] : index
    %v = scf.if %active -> (i32) {{
      %lv = view.load %iv[%last, %col] : view<[%tokens]x4xi32> -> i32
      scf.yield %lv : i32
    }} else {{
      scf.yield %c0_i32 : i32
    }}
    view.store %v, %ivs[%s, %col] : i32, view<[%ts]x4xi32>
  }}
  %nH = index.constant {H} : index
  %xv = buffer.view %x[%zero] : buffer -> view<[%tokens]x{H}xf32>
  %xvs = buffer.view %x_s[%zero] : buffer -> view<[%ts]x{H}xf32>
  %hv = buffer.view %h[%zero] : buffer -> view<[%tokens]x{H}xf32>
  %hvs = buffer.view %h_s[%zero] : buffer -> view<[%ts]x{H}xf32>
  scf.for %c0v = [%lane to %nH step %c256i] {{
    %c = index.assume %c0v [range(%c0v, 0, {H - 1})] : index
    %dx = scf.if %active -> (f32) {{
      %vx = view.load %xv[%last, %c] : view<[%tokens]x{H}xf32> -> f32
      scf.yield %vx : f32
    }} else {{
      scf.yield %zero_f : f32
    }}
    %dh = scf.if %active -> (f32) {{
      %vh = view.load %hv[%last, %c] : view<[%tokens]x{H}xf32> -> f32
      scf.yield %vh : f32
    }} else {{
      scf.yield %zero_f : f32
    }}
    view.store %dx, %xvs[%s, %c] : f32, view<[%ts]x{H}xf32>
    view.store %dh, %hvs[%s, %c] : f32, view<[%ts]x{H}xf32>
  }}
  %nPLE = index.constant {PLE_W} : index
  %pv = buffer.view %ple[%zero] : buffer -> view<[%tokens]x{PLE_W}xf32>
  %pvs = buffer.view %ple_s[%zero] : buffer -> view<[%ts]x{PLE_W}xf32>
  scf.for %c0v = [%lane to %nPLE step %c256i] {{
    %c = index.assume %c0v [range(%c0v, 0, {PLE_W - 1})] : index
    %dp = scf.if %active -> (f32) {{
      %vp = view.load %pv[%last, %c] : view<[%tokens]x{PLE_W}xf32> -> f32
      scf.yield %vp : f32
    }} else {{
      scf.yield %zero_f : f32
    }}
    view.store %dp, %pvs[%s, %c] : f32, view<[%ts]x{PLE_W}xf32>
  }}
  kernel.return
}}

// Scatter each active span's final normalized hidden state back to %h[cursor + length - 1].
kernel.def export("g_shared_scatter") @g_shared_scatter(%ts: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%ts, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%ts_arg: index, %tokens_arg: index, %metadata: buffer, %h_s: buffer, %h: buffer) {{
  %ts = index.assume %ts_arg [range(%ts_arg, 1, 16)] : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %s_id = kernel.workgroup.id<x> : index
  %s = index.assume %s_id [lt(%s_id, %ts)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c16_o = index.constant 16 : offset
  %c0 = index.constant 0 : index
  %c256i = index.constant 256 : index
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %hdr = buffer.view %metadata[%zero] : buffer -> view<4xi32>
  %cnt32 = view.load %hdr[0] : view<4xi32> -> i32
  %cnt_b = scalar.assume %cnt32 [range(%cnt32, 0, 8192)] : i32
  %cnt = index.cast %cnt_b : i32 to index
  %in_cnt = index.cmp ult, %s, %cnt : index
  %recs = buffer.view %metadata[%c16_o] : buffer -> view<[%ts]x9xi32>
  %len32 = scf.if %in_cnt -> (i32) {{
    %lv = view.load %recs[%s, 0] : view<[%ts]x9xi32> -> i32
    scf.yield %lv : i32
  }} else {{
    scf.yield %c0_i32 : i32
  }}
  %cur32 = scf.if %in_cnt -> (i32) {{
    %cv = view.load %recs[%s, 4] : view<[%ts]x9xi32> -> i32
    scf.yield %cv : i32
  }} else {{
    scf.yield %c0_i32 : i32
  }}
  %nonempty = scalar.cmpi sgt, %len32, %c0_i32 : i32
  %end32 = scalar.addi %cur32, %len32 : i32
  %last32 = scalar.subi %end32, %c1_i32 : i32
  %last_b = scalar.assume %last32 [range(%last32, -1, 8191)] : i32
  %last_ok = scalar.cmpi sge, %last32, %c0_i32 : i32
  %last_pos = scalar.maxsi %last_b, %c0_i32 : i32
  %last_i = index.cast %last_pos : i32 to index
  %in_tok = index.cmp ult, %last_i, %tokens : index
  %a0 = scalar.andi %in_cnt, %nonempty : i1
  %a1 = scalar.andi %a0, %last_ok : i1
  %active = scalar.andi %a1, %in_tok : i1
  scf.if %active {{
    %last = index.assume %last_i [lt(%last_i, %tokens)] : index
    %nH = index.constant {H} : index
    %hvs = buffer.view %h_s[%zero] : buffer -> view<[%ts]x{H}xf32>
    %hv = buffer.view %h[%zero] : buffer -> view<[%tokens]x{H}xf32>
    scf.for %c0v = [%lane to %nH step %c256i] {{
      %c = index.assume %c0v [range(%c0v, 0, {H - 1})] : index
      %dh = view.load %hvs[%s, %c] : view<[%ts]x{H}xf32> -> f32
      view.store %dh, %hv[%last, %c] : f32, view<[%tokens]x{H}xf32>
    }}
  }}
  kernel.return
}}
"""


def _extract_decode_branch(section):
    """Strip top-level `scf.if %mm { ... } else { ... }` and `scf.if %gemm { ... } else { ... }` from a layer section,
    keeping ONLY the `else` (decode) branch plus all non-conditional statements (constants, comments)."""
    lines = section.splitlines()
    out = []
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s in ("scf.if %mm {", "scf.if %gemm {"):
            # Find matching `} else {` or `}` at depth 0
            depth = 1
            else_idx = None
            end_idx = None
            j = i + 1
            while j < len(lines):
                sj = lines[j].strip()
                if sj.endswith("{") and not sj.startswith("}"):
                    depth += 1
                elif sj.startswith("} else {"):
                    if depth == 1:
                        else_idx = j
                elif sj == "}":
                    depth -= 1
                    if depth == 0:
                        end_idx = j
                        break
                j += 1
            assert end_idx is not None, f"unclosed scf.if at line {i}: {lines[i]}"
            if else_idx is not None:
                for ln in lines[else_idx + 1:end_idx]:
                    # unindent by 2 spaces
                    out.append(ln[2:] if ln.startswith("  ") else ln)
            i = end_idx + 1
            continue
        out.append(lines[i])
        i += 1
    return "\n".join(out)


def prune_shared_gather(text, cfg):
    if not _on("PRUNE_SHARED_GATHER"):
        return text
    first = cfg.get("kv_shared_from")
    if not first or not cfg.get("ple"):
        return text
    a = text.find("command.def public @llm_advance(")
    b = text.find("\ncommand.def ", a + 1)
    b = len(text) if b < 0 else b
    m = text.find(f"  // ---- layer {first} ", a, b)
    h_end = text.find("\n  %head = command.parameter %weights", m, b)
    assert a >= 0 and m >= 0 and h_end >= 0, "prune_shared_gather: anchors not found"
    # DFlash feature tap guard
    tap = text.rfind("kernel.launch @g_dfl_tap[", a, b)
    if tap >= m:
        raise ValueError("prune_shared_gather: DFlash feature tap inside shared layers")

    tail = text[m:h_end + 1]
    # Hoist all `command.parameter` and layer constant declarations (`%layer_`, `%sliding_`, `%rope_`, `%store_`, `%pl_`)
    # above `scf.if %sg_go` so both branches share them cleanly without duplicating parameters!
    hoisted = []
    body_lines = []
    for ln in tail.splitlines():
        st = ln.strip()
        if " = command.parameter " in st or re.match(r"^%(?:layer|sliding|rope|store|pl)_\d+ = ", st):
            hoisted.append(ln)
        else:
            body_lines.append(ln)
    tail_body = "\n".join(body_lines) + "\n"

    # Extract decode-only body for the gathered `%ts_sg` branch
    dec_body = _extract_decode_branch(tail_body)
    # Rename local SSA defs inside dec_body (e.g. %c4_l91, %le4_l91) to avoid collisions
    local_defs = set()
    for d in re.findall(r"(?m)^\s*((?:%\w+(?:, )?)+) = ", dec_body):
        local_defs.update(n.strip() for n in d.split(","))
    ren = {n: n + "_sg" for n in local_defs}
    ren.update({
        "%t": "%ts_sg",
        "%single": "%single_sg",
        "%x": "%x_sg",
        "%y": "%y_sg",
        "%h": "%h_sg",
        "%h16q": "%h16q_sg",
        "%q": "%q_sg",
        "%o": "%o_sg",
        "%o16q": "%o16q_sg",
        "%f": "%f_sg",
        "%f16q": "%f16q_sg",
        "%pg": "%pg_sg",
        "%ple": "%ple_sg",
        "%info": "%info_sg",
    })
    dec_body = re.sub(r"%\w+", lambda mo: ren.get(mo.group(0), mo.group(0)), dec_body)
    dec_indented = "\n".join(("  " + ln) if ln.strip() else "" for ln in dec_body.splitlines()) + "\n"
    else_indented = "\n".join(("  " + ln) if ln.strip() else "" for ln in tail_body.splitlines()) + "\n"

    H = cfg["hidden"]
    QH = cfg["heads"]
    D = cfg["head_dim"]
    FF = max(cfg["ffn"]) if isinstance(cfg["ffn"], list) else cfg["ffn"]
    L = cfg["layers"]
    P = cfg["ple"]["dim"]

    setup = f"""  // PRUNE_SHARED_GATHER: on prefill epochs (%gemm && %spans <= 16), gather the <=16 span-tail rows
  // and run KV-shared layers {first}..{L - 1} through the decode matvec + split-K path (zero GEMMs / flash2).
  %c16_sg = index.constant 16 : index
  %sp_ok_sg = index.cmp ule, %spans, %c16_sg : index
  %sg_go = scalar.andi %gemm, %sp_ok_sg : i1
  %ts_sg = index.min %spans, %c16_sg : index
  %single_sg = index.cmp eq, %ts_sg, %c1 : index
  %sg_h_b = index.constant {H * 4} : offset
  %sg_hq_b = index.constant {H * 2} : offset
  %sg_q_b = index.constant {QH * D * 4} : offset
  %sg_qq_b = index.constant {QH * D * 2} : offset
  %sg_f_b = index.constant {FF * 4} : offset
  %sg_fq_b = index.constant {FF * 2} : offset
  %sg_pg_b = index.constant {P * 4} : offset
  %sg_ple_b = index.constant {L * P * 4} : offset
  %sg_inf_b = index.constant 16 : offset
  %sg_h_sz = index.scale %ts_sg, %sg_h_b : index, offset -> offset
  %sg_hq_sz = index.scale %ts_sg, %sg_hq_b : index, offset -> offset
  %sg_q_sz = index.scale %ts_sg, %sg_q_b : index, offset -> offset
  %sg_qq_sz = index.scale %ts_sg, %sg_qq_b : index, offset -> offset
  %sg_f_sz = index.scale %ts_sg, %sg_f_b : index, offset -> offset
  %sg_fq_sz = index.scale %ts_sg, %sg_fq_b : index, offset -> offset
  %sg_pg_sz = index.scale %ts_sg, %sg_pg_b : index, offset -> offset
  %sg_ple_sz = index.scale %ts_sg, %sg_ple_b : index, offset -> offset
  %sg_inf_sz = index.scale %ts_sg, %sg_inf_b : index, offset -> offset
  %x_sg = buffer.alloca<global> align(256) %sg_h_sz : buffer
  %y_sg = buffer.alloca<global> align(256) %sg_h_sz : buffer
  %h_sg = buffer.alloca<global> align(256) %sg_h_sz : buffer
  %h16q_sg = buffer.alloca<global> align(256) %sg_hq_sz : buffer
  %q_sg = buffer.alloca<global> align(256) %sg_q_sz : buffer
  %o_sg = buffer.alloca<global> align(256) %sg_q_sz : buffer
  %o16q_sg = buffer.alloca<global> align(256) %sg_qq_sz : buffer
  %f_sg = buffer.alloca<global> align(256) %sg_f_sz : buffer
  %f16q_sg = buffer.alloca<global> align(256) %sg_fq_sz : buffer
  %pg_sg = buffer.alloca<global> align(256) %sg_pg_sz : buffer
  %ple_sg = buffer.alloca<global> align(256) %sg_ple_sz : buffer
  %info_sg = buffer.alloca<global> align(256) %sg_inf_sz : buffer
""" + "\n".join(hoisted) + "\n" + """  scf.if %sg_go {
    kernel.launch @g_shared_gather[%ts_sg](%ts_sg, %t, %metadata, %info, %x, %h, %ple, %info_sg, %x_sg, %h_sg, %ple_sg) : [index](index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)
""" + dec_indented + """    kernel.launch @g_shared_scatter[%ts_sg](%ts_sg, %t, %metadata, %h_sg, %h) : [index](index, index, buffer, buffer, buffer)
  } else {
""" + else_indented + "  }\n"

    ins = text.index("command.def ")
    ins = text.rfind("\n", 0, ins) + 1
    kernels_src = _shared_gather_kernels(H, L, P)
    # Splice setup into @llm_advance and prepend kernels before first command.def
    new_text = text[:m] + setup + text[h_end + 1:]
    new_text = new_text[:ins] + kernels_src + "\n" + new_text[ins:]
    print(f"e2b_opt prune_shared_gather: gathered layers {first}..{L - 1} in @llm_advance")
    return new_text


# ======================================================================================================================
# 5. Bit-exact multi-token span-sharing in gd512_attention_split (GD512_MT=1)
# ======================================================================================================================
def _emit_gd512_mt_kernel(orig_kernel, pos_bytes):
    """Build gd512_attention_split with:
    (a) single-token path loading v0..v7 one at a time after butterfly (low VGPRs, bit-exact),
    (b) multi-token span-sharing path for 2..4 consecutive live same-row tokens at pos >= 4096 (bit-exact!)."""
    # Verify expected geometry from original kernel
    assert "%cU = index.constant 8 : index" in orig_kernel, "gd512_mt expects U=8"
    assert "%cg = index.constant 8 : index" in orig_kernel, "gd512_mt expects G=8"
    assert "view<[%tokens]x8x32x16xf32>" in orig_kernel, "gd512_mt expects D=512, QH=8"
    scale_m = re.search(r"%scale = scalar\.constant (\S+) : f32", orig_kernel)
    scale = scale_m.group(1) if scale_m else "1.0"
    kvfn_m = re.search(r"func\.call @(g_kv_offset\w*)\(", orig_kernel)
    kvfn = kvfn_m.group(1) if kvfn_m else "g_kv_offset"
    pb_m = re.search(r"%position_bytes_v = index\.constant (\d+) : offset", orig_kernel)
    pb_v = int(pb_m.group(1)) if pb_m else pos_bytes
    kstride_m = re.search(r"%kd1 = index\.constant (\d+) : offset", orig_kernel)
    kstride = int(kstride_m.group(1)) if kstride_m else pb_v
    layer_max_m = re.search(r"%layer = index\.assume %layer_arg \[range\(%layer_arg, 0, (\d+)\)\]", orig_kernel)
    layer_max = int(layer_max_m.group(1)) if layer_max_m else 51

    # Helper to emit 8-key butterfly reduction on %d{p}0..%d{p}7 -> %sr{p}0..%sr{p}7 (bit-exact with original!)
    def bfly8(p, ind):
        out = []
        # Stage 1: xor 1 -> pair (0,1), (2,3), (4,5), (6,7)
        for j in range(4):
            a, b = 2 * j, 2 * j + 1
            out.append(f"{ind}%{p}x1_{j} = scf.select %ab1, %d{p}{a}, %d{p}{b} : f32")
            out.append(f"{ind}%{p}y1_{j} = scf.select %ab1, %d{p}{b}, %d{p}{a} : f32")
            out.append(f"{ind}%{p}r1_{j}, %{p}u1_{j} = kernel.subgroup.shuffle<xor> %{p}x1_{j}, %ad1, %aw32 : f32, i32, i32")
            out.append(f"{ind}%{p}s1_{j} = scalar.addf %{p}y1_{j}, %{p}r1_{j} : f32")
        # Stage 2: xor 2 -> pairs (0,1), (2,3)
        for j in range(2):
            a, b = 2 * j, 2 * j + 1
            out.append(f"{ind}%{p}x2_{j} = scf.select %ab2, %{p}s1_{a}, %{p}s1_{b} : f32")
            out.append(f"{ind}%{p}y2_{j} = scf.select %ab2, %{p}s1_{b}, %{p}s1_{a} : f32")
            out.append(f"{ind}%{p}r2_{j}, %{p}u2_{j} = kernel.subgroup.shuffle<xor> %{p}x2_{j}, %ad2, %aw32 : f32, i32, i32")
            out.append(f"{ind}%{p}s2_{j} = scalar.addf %{p}y2_{j}, %{p}r2_{j} : f32")
        # Stage 3: xor 4 -> single (0,1)
        out.append(f"{ind}%{p}x4_0 = scf.select %ab4, %{p}s2_0, %{p}s2_1 : f32")
        out.append(f"{ind}%{p}y4_0 = scf.select %ab4, %{p}s2_1, %{p}s2_0 : f32")
        out.append(f"{ind}%{p}r4_0, %{p}u4_0 = kernel.subgroup.shuffle<xor> %{p}x4_0, %ad4, %aw32 : f32, i32, i32")
        out.append(f"{ind}%{p}s4_0 = scalar.addf %{p}y4_0, %{p}r4_0 : f32")
        # Stage 4: xor 8 & xor 16 (full subgroup sum of the 8 keys held across lane % 8)
        out.append(f"{ind}%{p}r8_0, %{p}u8_0 = kernel.subgroup.shuffle<xor> %{p}s4_0, %ad8, %aw32 : f32, i32, i32")
        out.append(f"{ind}%{p}s8_0 = scalar.addf %{p}s4_0, %{p}r8_0 : f32")
        out.append(f"{ind}%{p}r16_0, %{p}u16_0 = kernel.subgroup.shuffle<xor> %{p}s8_0, %ad16, %aw32 : f32, i32, i32")
        out.append(f"{ind}%{p}s16_0 = scalar.addf %{p}s8_0, %{p}r16_0 : f32")
        # Broadcast lane (k) to all lanes (exact 32-lane sum of key k = lane & 7)
        for k in range(8):
            out.append(f"{ind}%{p}c_k{k} = scalar.constant {k} : i32")
            out.append(f"{ind}%sr{p}{k} = kernel.subgroup.broadcast %{p}s16_0 from %{p}c_k{k} : f32, i32")
        return "\n".join(out)

    # Extract original single-token body (keep it 100% bit-exact untouched!)
    anchor = "  %live = scalar.andi %live_token, %needed : i1\n  scf.if %live {\n"
    assert orig_kernel.count(anchor) == 1
    head_part, rest_part = orig_kernel.split(anchor, 1)
    assert rest_part.endswith("  }\n  kernel.return\n}\n")
    single_body = rest_part[:-len("  }\n  kernel.return\n}\n")]

    MT_FROM = int(os.environ.get("GD512_MT_FROM", "4096"))
    # Build multi-token detection (dynamic span length 2..4 starting at span leader)
    # A token t is eligible for MT if: !sliding && live && pos >= MT_FROM.
    # Two consecutive tokens (a, b) are linked if both eligible, same row, and pos[b] == pos[a] + 1.
    # Walk back at most 4 steps to find distance `pred` from span start:
    #   pred in {1, 2, 3} -> covered by leader at (token - pred) -> EXIT (neither single nor mt!)
    #   pred == 0 && linked(token, token+1) -> LEADER for k in {2, 3, 4} -> run mt_body!
    #   else -> run single_body!
    def check_tok(tag, idx_ssa, ind):
        return f"""{ind}%{tag}_in = index.cmp ult, {idx_ssa}, %tokens : index
{ind}%{tag}_cl = scf.select %{tag}_in, {idx_ssa}, %c0 : index
{ind}%{tag}_ti = index.assume %{tag}_cl [lt(%{tag}_cl, %tokens)] : index
{ind}%{tag}_row = view.load %info_view[%{tag}_ti, 0] : view<[%tokens]x4xi32> -> i32
{ind}%{tag}_pos = view.load %info_view[%{tag}_ti, 1] : view<[%tokens]x4xi32> -> i32
{ind}%{tag}_lv = view.load %info_view[%{tag}_ti, 2] : view<[%tokens]x4xi32> -> i32
{ind}%{tag}_lvb = scalar.cmpi ne, %{tag}_lv, %c0_i32 : i32
{ind}%{tag}_far = scalar.cmpi sge, %{tag}_pos, %mt_from : i32
{ind}%{tag}_a0 = scalar.andi %{tag}_in, %{tag}_lvb : i1
{ind}%{tag}_ok = scalar.andi %{tag}_a0, %{tag}_far : i1"""

    def check_prev(d, prev_linked, ind):
        return f"""{ind}%p{d}_has = index.cmp uge, %token, %c{d}u : index
{ind}%p{d}_sub = index.sub %token, %c{d}u : index
{ind}%p{d}_cl = scf.select %p{d}_has, %p{d}_sub, %c0 : index
{ind}%p{d}_ti = index.assume %p{d}_cl [lt(%p{d}_cl, %tokens)] : index
{ind}%p{d}_row = view.load %info_view[%p{d}_ti, 0] : view<[%tokens]x4xi32> -> i32
{ind}%p{d}_pos = view.load %info_view[%p{d}_ti, 1] : view<[%tokens]x4xi32> -> i32
{ind}%p{d}_lv = view.load %info_view[%p{d}_ti, 2] : view<[%tokens]x4xi32> -> i32
{ind}%p{d}_lvb = scalar.cmpi ne, %p{d}_lv, %c0_i32 : i32
{ind}%p{d}_far = scalar.cmpi sge, %p{d}_pos, %mt_from : i32
{ind}%p{d}_rq = scalar.cmpi eq, %p{d}_row, %row32 : i32
{ind}%p{d}_dc = scalar.constant {d} : i32
{ind}%p{d}_ep = scalar.subi %position32, %p{d}_dc : i32
{ind}%p{d}_pq = scalar.cmpi eq, %p{d}_pos, %p{d}_ep : i32
{ind}%p{d}_b0 = scalar.andi %p{d}_has, %p{d}_lvb : i1
{ind}%p{d}_b1 = scalar.andi %p{d}_b0, %p{d}_far : i1
{ind}%p{d}_b2 = scalar.andi %p{d}_b1, %p{d}_rq : i1
{ind}%p{d}_b3 = scalar.andi %p{d}_b2, %p{d}_pq : i1
{ind}%p{d}_lnk = scalar.andi {prev_linked}, %p{d}_b3 : i1"""

    def check_next(d, prev_linked, ind):
        return f"""{ind}%n{d}_raw = index.add %token, %c{d}u : index
{check_tok(f"n{d}", f"%n{d}_raw", ind)}
{ind}%n{d}_rq = scalar.cmpi eq, %n{d}_row, %row32 : i32
{ind}%n{d}_dc = scalar.constant {d} : i32
{ind}%n{d}_ep = scalar.addi %position32, %n{d}_dc : i32
{ind}%n{d}_pq = scalar.cmpi eq, %n{d}_pos, %n{d}_ep : i32
{ind}%n{d}_b0 = scalar.andi %n{d}_ok, %n{d}_rq : i1
{ind}%n{d}_b1 = scalar.andi %n{d}_b0, %n{d}_pq : i1
{ind}%n{d}_lnk = scalar.andi {prev_linked}, %n{d}_b1 : i1"""

    # Inside mt_body: handle up to 4 tokens (m=0,1,2,3); active_m = (m==0 || n{m}_lnk) && (split < s_eff_m)
    mt_tok_setup = []
    for m in range(4):
        idx_raw = "%token" if m == 0 else f"%n{m}_ti"
        idx_s = "%token" if m == 0 else f"%mt_t{m}"
        assume_idx = "" if m == 0 else f"    %mt_t{m} = index.assume {idx_raw} [lt({idx_raw}, %tokens)] : index\n"
        pos_s = "%position32" if m == 0 else f"%n{m}_pos"
        valid_s = "%mt_true" if m == 0 else f"%n{m}_lnk"
        mt_tok_setup.append(f"""{assume_idx}    %mt_pb{m} = scalar.assume {pos_s} [range({pos_s}, 0, 262143)] : i32
    %mt_p{m} = index.cast %mt_pb{m} : i32 to index
    %mt_vis{m}_v = index.add %mt_p{m}, %c1 : index
    %mt_vis{m} = index.assume %mt_vis{m}_v [range(%mt_vis{m}_v, 1, 262144)] : index
    %mt_seff{m} = func.call @gd512_split_count(%mt_vis{m}) : (index) -> (index)
    %mt_spok{m} = index.cmp ult, %split, %mt_seff{m} : index
    %mt_act{m} = scalar.andi {valid_s}, %mt_spok{m} : i1
    %mt_sl{m} = index.sub %mt_seff{m}, %c1 : index
    %mt_pp{m} = index.add %mt_vis{m}, %mt_sl{m} : index
    %mt_per{m} = index.div %mt_pp{m}, %mt_seff{m} : index
    %mt_sr{m} = index.mul %split, %mt_per{m} : index
    %mt_lo{m} = index.min %mt_sr{m}, %mt_vis{m} : index
    %mt_er{m} = index.add %mt_sr{m}, %mt_per{m} : index
    %mt_hi{m} = index.min %mt_er{m}, %mt_vis{m} : index
    %mt_lq{m} = index.div %mt_lo{m}, %cU : index
    %mt_lal{m} = index.mul %mt_lq{m}, %cU : index
    %mt_qr{m} = vector.load %mt_qv[{idx_s}, %bounded_head, %lane, %c0] : view<[%tokens]x8x32x16xf32> -> vector<16xf32>
    %mt_q{m} = vector.mulf %mt_qr{m}, %mt_sv : vector<16xf32>""")

    # Union key range [mt_u_lo, mt_u_hi)
    mt_union = """    %mt_big_i = index.constant 262144 : index
    %mt_lo_e0 = scf.select %mt_act0, %mt_lal0, %mt_big_i : index
    %mt_lo_e1 = scf.select %mt_act1, %mt_lal1, %mt_big_i : index
    %mt_lo_e2 = scf.select %mt_act2, %mt_lal2, %mt_big_i : index
    %mt_lo_e3 = scf.select %mt_act3, %mt_lal3, %mt_big_i : index
    %mt_lo_01 = index.min %mt_lo_e0, %mt_lo_e1 : index
    %mt_lo_23 = index.min %mt_lo_e2, %mt_lo_e3 : index
    %mt_u_lo = index.min %mt_lo_01, %mt_lo_23 : index
    %mt_hi_e0 = scf.select %mt_act0, %mt_hi0, %c0 : index
    %mt_hi_e1 = scf.select %mt_act1, %mt_hi1, %c0 : index
    %mt_hi_e2 = scf.select %mt_act2, %mt_hi2, %c0 : index
    %mt_hi_e3 = scf.select %mt_act3, %mt_hi3, %c0 : index
    %mt_hi_01 = index.max %mt_hi_e0, %mt_hi_e1 : index
    %mt_hi_23 = index.max %mt_hi_e2, %mt_hi_e3 : index
    %mt_u_hi = index.max %mt_hi_01, %mt_hi_23 : index
    %mt_any01 = scalar.ori %mt_act0, %mt_act1 : i1
    %mt_any23 = scalar.ori %mt_act2, %mt_act3 : i1
    %mt_any = scalar.ori %mt_any01, %mt_any23 : i1"""

    # Inside the key loop:
    # 1) Load k0..k7 ONCE, dot with q0..q3 -> d{m}{u} (discard k immediately!)
    k_block = []
    for u in range(8):
        k_block.append(f"""      %mkd{u} = index.constant {u * kstride} : offset
      %mko{u} = index.add %mkb_off, %mkd{u} : offset
      %mkc{u} = buffer.view %arena[%mko{u}] : buffer -> view<1x32x16xf16>
      %mkh{u} = vector.load %mkc{u}[%kv_head, %lane, %c0] : view<1x32x16xf16> -> vector<16xf16>
      %mkf{u} = vector.extf %mkh{u} : vector<16xf16> to vector<16xf32>""")
        for m in range(4):
            k_block.append(f"""      %mp_{m}_{u} = vector.mulf %mt_q{m}, %mkf{u} : vector<16xf32>
      %d{m}{u} = vector.reduce<addf> %mp_{m}_{u}, %zero_f : vector<16xf32>, f32""")

    # 2) Butterfly reduce scores for m=0..3, compute online softmax weights %pw_{m}_{u} and rescale %l_{m}, %acc_{m}
    sf_block = []
    for m in range(4):
        sf_block.append(bfly8(str(m), "      "))
        sf_block.append(f"""      %mj_end = index.add %mj, %cU : index
      %mb_a{m} = index.cmp ugt, %mj_end, %mt_lo{m} : index
      %mb_b{m} = index.cmp ult, %mj, %mt_hi{m} : index
      %mb_c{m} = scalar.andi %mb_a{m}, %mb_b{m} : i1
      %mb_ok{m} = scalar.andi %mb_c{m}, %mt_act{m} : i1""")
        for u in range(8):
            sf_block.append(f"""      %mk_{m}_{u} = index.add %mj, %c{u}u : index
      %mokl_{m}_{u} = index.cmp uge, %mk_{m}_{u}, %mt_lo{m} : index
      %mokh_{m}_{u} = index.cmp ult, %mk_{m}_{u}, %mt_hi{m} : index
      %mok_{m}_{u} = scalar.andi %mokl_{m}_{u}, %mokh_{m}_{u} : i1
      %ms_{m}_{u} = scf.select %mok_{m}_{u}, %sr{m}{u}, %neg_big : f32""")
        sf_block.append(f"""      %mmx_{m}_0 = scalar.maxnumf %mm{m}, %ms_{m}_0 : f32
      %mmx_{m}_1 = scalar.maxnumf %mmx_{m}_0, %ms_{m}_1 : f32
      %mmx_{m}_2 = scalar.maxnumf %mmx_{m}_1, %ms_{m}_2 : f32
      %mmx_{m}_3 = scalar.maxnumf %mmx_{m}_2, %ms_{m}_3 : f32
      %mmx_{m}_4 = scalar.maxnumf %mmx_{m}_3, %ms_{m}_4 : f32
      %mmx_{m}_5 = scalar.maxnumf %mmx_{m}_4, %ms_{m}_5 : f32
      %mmx_{m}_6 = scalar.maxnumf %mmx_{m}_5, %ms_{m}_6 : f32
      %mmx_{m}_7 = scalar.maxnumf %mmx_{m}_6, %ms_{m}_7 : f32
      %msh_{m} = scalar.subf %mm{m}, %mmx_{m}_7 : f32
      %mal_{m} = scalar.expf<afn> %msh_{m} : f32
      %mls_{m} = scalar.mulf %ml{m}, %mal_{m} : f32
      %malv_{m} = vector.splat %mal_{m} : vector<16xf32>
      %maccs_{m} = vector.mulf %macc{m}, %malv_{m} : vector<16xf32>
      %mnm_{m} = scf.select %mb_ok{m}, %mmx_{m}_7, %mm{m} : f32
      %mac_{m}_0 = scf.select %mb_ok{m}, %maccs_{m}, %macc{m} : vector<16xf32>""")
        prev_l = f"%mls_{m}"
        for u in range(8):
            sf_block.append(f"""      %md_{m}_{u} = scalar.subf %ms_{m}_{u}, %mmx_{m}_7 : f32
      %mpw_{m}_{u}_raw = scalar.expf<afn> %md_{m}_{u} : f32
      %mpw_{m}_{u} = scf.select %mb_ok{m}, %mpw_{m}_{u}_raw, %zero_f : f32
      %mla_{m}_{u} = scalar.addf {prev_l}, %mpw_{m}_{u}_raw : f32""")
            prev_l = f"%mla_{m}_{u}"
        sf_block.append(f"      %mnl_{m} = scf.select %mb_ok{m}, %mla_{m}_7, %ml{m} : f32")

    # 3) Load v0..v7 ONE AT A TIME (only 16 VGPRs!) and FMA into all 4 accumulators!
    v_block = []
    for u in range(8):
        v_block.append(f"""      %mvo{u} = index.add %mko{u}, %mt_pstride : offset
      %mvc{u} = buffer.view %arena[%mvo{u}] : buffer -> view<1x32x16xf16>
      %mvh{u} = vector.load %mvc{u}[%kv_head, %lane, %c0] : view<1x32x16xf16> -> vector<16xf16>
      %mvf{u} = vector.extf %mvh{u} : vector<16xf16> to vector<16xf32>""")
        for m in range(4):
            v_block.append(f"""      %mpv_{m}_{u} = vector.splat %mpw_{m}_{u} : vector<16xf32>
      %mac_{m}_{u + 1} = vector.fmaf %mpv_{m}_{u}, %mvf{u}, %mac_{m}_{u} : vector<16xf32>""")

    # Remove duplicate %mj_end definitions (define once before sf_block!)
    sf_text = "\n".join(sf_block).replace("      %mj_end = index.add %mj, %cU : index\n", "")

    iter_args = ", ".join(
        f"%mm{m} = %neg_big : f32, %ml{m} = %zero_f : f32, %macc{m} = %mt_z4 : vector<16xf32>" for m in range(4)
    )
    iter_tys = ", ".join("f32, f32, vector<16xf32>" for _ in range(4))
    res_vars = ", ".join(f"%mf_m{m}, %mf_l{m}, %mf_a{m}" for m in range(4))
    yld_vars = ", ".join(f"%mnm_{m}, %mnl_{m}, %mac_{m}_8" for m in range(4))

    stores = []
    for m in range(4):
        idx_s = "%token" if m == 0 else f"%mt_t{m}"
        stores.append(f"""      scf.if %mt_act{m} {{
        vector.store %mf_a{m}, %mt_av[{idx_s}, %bounded_head, %split, %lane, %c0] : vector<16xf32>, view<[%tokens]x8x64x32x16xf32>
        scf.if %mt_first {{
          view.store %mf_m{m}, %mt_mlv[{idx_s}, %bounded_head, %split, 0] : f32, view<[%tokens]x8x64x2xf32>
          view.store %mf_l{m}, %mt_mlv[{idx_s}, %bounded_head, %split, 1] : f32, view<[%tokens]x8x64x2xf32>
        }}
      }}""")

    det = f"""  %live = scalar.andi %live_token, %needed : i1
  %mt_true = scalar.constant true : i1
  %mt_false = scalar.constant false : i1
  %mt_from = scalar.constant {MT_FROM} : i32
  %mt_is_sl = scalar.cmpi ne, %sliding, %c0_i32 : i32
  %mt_not_sl = scalar.xori %mt_is_sl, %mt_true : i1
  %mt_far = scalar.cmpi sge, %position32, %mt_from : i32
  %mt_el0 = scalar.andi %live, %mt_not_sl : i1
  %mt_elig = scalar.andi %mt_el0, %mt_far : i1
  %mt_skip, %mt_lead, %n1_lnk, %n2_lnk, %n3_lnk, %n1_ti, %n2_ti, %n3_ti, %n1_pos, %n2_pos, %n3_pos = scf.if %mt_elig -> (i1, i1, i1, i1, i1, index, index, index, i32, i32, i32) {{
{check_prev(1, "%mt_true", "    ")}
{check_prev(2, "%p1_lnk", "    ")}
{check_prev(3, "%p2_lnk", "    ")}
{check_prev(4, "%p3_lnk", "    ")}
    %not_p4 = scalar.xori %p4_lnk, %mt_true : i1
    %skip_here = scalar.andi %p1_lnk, %not_p4 : i1
    %no_p1 = scalar.xori %p1_lnk, %mt_true : i1
{check_next(1, "%no_p1", "    ")}
{check_next(2, "%n1_lnk", "    ")}
{check_next(3, "%n2_lnk", "    ")}
    scf.yield %skip_here, %n1_lnk, %n1_lnk, %n2_lnk, %n3_lnk, %n1_ti, %n2_ti, %n3_ti, %n1_pos, %n2_pos, %n3_pos : i1, i1, i1, i1, i1, index, index, index, i32, i32, i32
  }} else {{
    scf.yield %mt_false, %mt_false, %mt_false, %mt_false, %mt_false, %c0, %c0, %c0, %c0_i32, %c0_i32, %c0_i32 : i1, i1, i1, i1, i1, index, index, index, i32, i32, i32
  }}
  %mt_covered = scalar.ori %mt_skip, %mt_lead : i1
  %mt_not_cov = scalar.xori %mt_covered, %mt_true : i1
  %single_live = scalar.andi %live, %mt_not_cov : i1
  scf.if %single_live {{
{single_body}  }}
  scf.if %mt_lead {{
    %mt_rb = scalar.assume %row32 [range(%row32, 0, 2147483646)] : i32
    %mt_row = index.cast %mt_rb : i32 to index
    %mt_pad = index.add %context, %c15 : index
    %mt_blocks = index.div %mt_pad, %c16 : index
    %mt_kplane = index.mul %layer, %c2 : index
    %mt_pbv = index.constant {pb_v} : offset
    %mt_pstride = index.scale %pool, %mt_pbv : index, offset -> offset
    %mt_qv = buffer.view %q[%zero] : buffer -> view<[%tokens]x8x32x16xf32>
    %mt_sc = scalar.constant {scale} : f32
    %mt_sv = vector.splat %mt_sc : vector<16xf32>
    %mt_z4 = vector.splat %zero_f : vector<16xf32>
{chr(10).join(mt_tok_setup)}
{mt_union}
    scf.if %mt_any {{
      {res_vars} = scf.for %mj = [%mt_u_lo to %mt_u_hi step %cU]({iter_args}) -> ({iter_tys}) {{
        %mkb_off = func.call @{kvfn}(%origins, %mt_row, %mj, %mt_blocks, %mt_kplane, %pool) : (buffer, index, index, index, index, index) -> (offset)
{chr(10).join(k_block)}
        %mj_end = index.add %mj, %cU : index
{sf_text}
{chr(10).join(v_block)}
        scf.yield {yld_vars} : {iter_tys}
      }}
      %mt_av = buffer.view %part_acc[%zero] : buffer -> view<[%tokens]x8x64x32x16xf32>
      %mt_mlv = buffer.view %part_ml[%zero] : buffer -> view<[%tokens]x8x64x2xf32>
      %mt_first = index.cmp eq, %lane, %c0 : index
{chr(10).join(stores)}
    }}
  }}
  kernel.return
}}
"""
    return head_part + det


def gd512_mt_split(text, cfg, pos_bytes):
    if not _on("GD512_MT"):
        return text
    a = text.find('kernel.def export("gd512_attention_split")')
    if a < 0:
        return text
    b = text.index("  kernel.return\n}\n", a) + len("  kernel.return\n}\n")
    orig = text[a:b]
    new_k = _emit_gd512_mt_kernel(orig, pos_bytes)
    print("e2b_opt gd512_mt_split: enabled multi-token span sharing on gd512_attention_split")
    return text[:a] + new_k + text[b:]


def apply_all(text, cfg, pos_bytes):
    text = fast_quant_q8(text)
    text = remove_dead_post_ffn_norm(text, cfg)
    text = pack_f32_mv(text)
    text = prune_shared_gather(text, cfg)
    text = gd512_mt_split(text, cfg, pos_bytes)
    return text
