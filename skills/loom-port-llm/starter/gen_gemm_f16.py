"""F16-weight 256-row prefill GEMM designs (choice prefill.gemm.f16_m256; gfx11, the gfx12 twin keeps gen_gemm.gemm_big256).

gemm_f16_m256(mode, ks, tn) keeps gemm_big256's tile, waves and epilogue (so the skip-padding, f16-output swiglu and q/gate
split rewrites apply unchanged) and replaces the staging + K loop:
  ks   K values per LDS stage (64: gemm_big256's 256 x 72 + 128 x 72 f16 stages, 54 KB, two workgroups per WGP; 32: 256 x 40 +
       128 x 40, 30 KB: three workgroups per WGP at <= 256 VGPRs, half the prefetch registers, two barriers per 32 K)
  tn   store output columns per tile (128; 64: twice the workgroups for narrow projections, waves of 64 x 32)
Every thread stages its slice of the next stage's activations and weights with unconditional loads at the clamped next K
(the last step reloads its own slice), carried in registers across the MMAs. Same products and the same f32 sums in the same
K order as gemm_big256 (bit-identical results)."""
import os
import re

import gen_gemm


def spec():
    """GEMM_F16_M256 = 'k32', 'k64', 'k32n64' ..., 'es' ('' = off): (ks, tn_store, es) or None. ks 0 = gemm_big256's own loop."""
    v = os.environ.get("GEMM_F16_M256", "").strip().lower()
    if v in ("", "0", "off", "false", "no"):
        return None
    m = re.fullmatch(r"(?:k(32|64)(?:n(64|128))?)?(es)?", v)
    assert m and v, f"GEMM_F16_M256={v}: expected [k32 | k64 [n64 | n128]] [es]"
    return int(m.group(1) or 0), int(m.group(2) or 128), bool(m.group(3))


def variant(mode):
    """The gfx11 kernel text of GEMM_F16_M256 for MODE (None: the default kernel)."""
    ks, tn, es = spec()
    assert not (es and ks == 32), "es stages the output in the 64-K activation stage"
    if ks:
        t = gemm_f16_m256(mode, ks, tn)
    elif es and mode == "store":
        t = gen_gemm.gemm_big256("f16", mode, g32=False, a32_=False)
    else:
        return None
    return staged_epilogue(t) if es and mode == "store" else t


def staged_epilogue(t):
    """es: the f32 store epilogue through LDS. Each wave writes one 16-row fragment row of its 64 x (16 cfr) block into its own
    LDS slice (fragment layout), then reads it back as row segments and stores 16 bytes per lane (two whole 256-byte row
    segments per wave instruction) instead of 4-byte fragment stores (128 per lane). Same values."""
    m = re.search(r"%wave_cols = index\.constant (\d+) : index", t)
    wc = int(m.group(1))
    tn = int(re.search(r"view<256x(\d+)xf32, %y_layout>", t).group(1))
    cfr = wc // 16
    a = t.index("  %oc00_c = index.constant 0 : index\n")
    b = t.rindex("  kernel.return\n}")
    body = t[a:b]
    assert "vector.fragment.store<result>" in body and "%old" not in body, "store epilogue expected"
    keep = [l for l in body.split("\n") if "vector.fragment.store<result>" not in l]
    W = wc + 4                          # padded LDS row (floats)
    seg = wc // 16                      # floats per lane: 16 lanes cover a row of the wave block
    L = ["\n".join(keep).rstrip("\n"),
         "  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)",
         f"""  %es_wbytes = index.constant {16 * W * 4} : offset
  %es_woff = index.scale %bounded_subgroup, %es_wbytes : index, offset -> offset
  %es_view = buffer.view %x_stage[%es_woff] : buffer -> view<16x{W}xf32>
  %es_half = index.div %lane, %c16 : index
  %es_seg = index.constant {seg} : index
  %es_lc = index.mul %lane_row, %es_seg : index
  %es_col = index.add %wave_col, %es_lc : index"""]
    rowv = ["%wave_row", "%wave_row1", "%wave_row2", "%wave_row3"]
    for r in range(4):
        for c in range(cfr):
            L.append(f"  vector.fragment.store<result> %v{r}{c}, %es_view[%c0, %oc{r}{c}_c] shape [%c16, %c16] : vector<8xf32>, view<16x{W}xf32>")
        L.append("  kernel.barrier<workgroup> scope(subgroup) ordering(acq_rel)")
        for j in range(8):
            L.append(f"""  %es_r{r}{j}_c = index.constant {2 * j} : index
  %es_r{r}{j} = index.add %es_half, %es_r{r}{j}_c : index
  %es_v{r}{j} = vector.load %es_view[%es_r{r}{j}, %es_lc] : view<16x{W}xf32> -> vector<{seg}xf32>
  %es_g{r}{j} = index.add {rowv[r]}, %es_r{r}{j} : index
  vector.store %es_v{r}{j}, %y_view[%es_g{r}{j}, %es_col] : vector<{seg}xf32>, view<256x{tn}xf32, %y_layout>""")
        L.append("  kernel.barrier<workgroup> scope(subgroup) ordering(acq_rel)")
    assert 8 * 16 * W * 4 <= 36864
    return t[:a] + "\n".join(L) + "\n" + t[b:]


def gemm_f16_m256(mode, ks=32, tn=128):
    assert mode in ("store", "swiglu", "acc"), mode
    two_w = mode == "swiglu"
    tn = 128 if two_w else tn
    base = gen_gemm.gemm_big256("f16", mode, g32=False, a32_=False)
    TW = 128 if two_w else tn           # weight rows staged per tile
    TN = TW // 2 if two_w else TW       # output columns per weight
    cfr = 2 if two_w else TN // 32      # 16-column fragments per wave per weight (waves 4 x 2)
    wave_cols = 16 * cfr
    RF = 4
    S = ks + 8                          # padded LDS row (halfs)
    WVR = TW - (TN - wave_cols) - 15
    nw = 2 if two_w else 1
    if tn != 128:
        assert not two_w
        base = base.replace("%tn = index.constant 128 : index", f"%tn = index.constant {TN} : index")
        base = base.replace("%wave_cols = index.constant 64 : index", f"%wave_cols = index.constant {wave_cols} : index")
        base = base.replace("[range(%wave_col_value, 0, 64)]", f"[range(%wave_col_value, 0, {TN - wave_cols})]")
        base = base.replace("multiple_of(%n_arg, 128)", f"multiple_of(%n_arg, {TN})").replace("range(%n_arg, 128,", f"range(%n_arg, {TN},")
        base = base.replace("view<256x128xf32, %y_layout>", f"view<256x{TN}xf32, %y_layout>")
    head = base[: base.index("  %x_bytes = index.constant 36864 : offset\n")]
    tail = base[base.index("  %inv_view = buffer.view %x_stage[%origin]"):]
    if cfr < 4 and not two_w:   # the epilogue's fragments of the narrower wave
        keep = []
        for l in tail.split("\n"):
            m = re.search(r"%(?:oc|v|old)(\d)(\d)(?:_c|_s)?\b", l)
            if m and int(m.group(2)) >= cfr:
                continue
            keep.append(l)
        tail = "\n".join(keep)
    assert 256 * S * 2 >= 256 * 16 * 4, "the epilogue's inverse-scale table lives in the activation stage"
    L = [head.rstrip("\n")]
    L.append(f"""  %x_bytes = index.constant {256 * S * 2} : offset
  %x_stage = buffer.alloca<workgroup> align(16) %x_bytes : buffer
  %x_stage_view = buffer.view %x_stage[%origin] : buffer -> view<256x{S}xf16>
  %w_bytes = index.constant {TW * S * 2} : offset
  %w_stage = buffer.alloca<workgroup> align(16) %w_bytes : buffer
  %w_stage_view = buffer.view %w_stage[%origin] : buffer -> view<{TW}x{S}xf16>
  %c_ks = index.constant {ks} : index""")
    # activations: KS values per thread in 32-value pieces; xr rows per thread
    xr = ks // 32                       # 1 (row t) or 2 (rows t/2, t/2 + 128)
    if xr == 1:
        L.append("""  %x_stage_row = index.add %workitem, %c0 : index
  %x_stage_col = index.constant 0 : index
  %x_row_value = index.add %row_origin, %x_stage_row : index
  %x_row = index.assume %x_row_value [lt(%x_row_value, %rows)] : index""")
    else:
        L.append("""  %x_stage_row = index.div %workitem, %c2 : index
  %x_stage_row1 = index.add %x_stage_row, %c128 : index
  %x_half = index.rem %workitem, %c2 : index
  %x_stage_col = index.mul %x_half, %c32 : index
  %x_row_value = index.add %row_origin, %x_stage_row : index
  %x_row = index.assume %x_row_value [lt(%x_row_value, %rows)] : index
  %x_row1_value = index.add %x_row, %c128 : index
  %x_row1 = index.assume %x_row1_value [lt(%x_row1_value, %rows)] : index""")
    # weights: TW rows x KS values over 256 threads, in 16-value slices
    wv = TW * ks // 256                 # values per thread
    tpr = ks // wv if wv <= ks else 1   # threads per weight row
    slw = min(16, wv)                   # values per weight load (16: 32 bytes, 8: 16 bytes)
    assert wv % slw == 0 and tpr * TW == 256, (wv, tpr, TW)
    nsl = wv // slw
    L.append(f"""  %w_tpr = index.constant {tpr} : index
  %stage_row_v = index.div %workitem, %w_tpr : index
  %stage_row = index.assume %stage_row_v [range(%stage_row_v, 0, {TW - 1})] : index
  %stage_ks = index.rem %workitem, %w_tpr : index
  %w_vals = index.constant {wv} : index
  %stage_col = index.mul %stage_ks, %w_vals : index""")
    if two_w:
        L.append(f"""  %half_tw = index.constant {TN} : index
  %w_is_up = index.cmp uge, %stage_row, %half_tw : index
  %w_local_up = index.sub %stage_row, %half_tw : index
  %w_local = scf.select %w_is_up, %w_local_up, %stage_row : index
  %w_out_row_value = index.add %out_origin, %w_local : index
  %wsel = scf.select %w_is_up, %w2, %w : buffer""")
    else:
        L.append("  %w_out_row_value = index.add %out_origin, %stage_row : index")
    wsrc = "%wsel" if two_w else "%w"
    L.append(f"""  %w_out_row = index.assume %w_out_row_value [lt(%w_out_row_value, %n)] : index
  %w_row_origin = index.scale %w_out_row, %row_bytes : index, offset -> offset
  %zero8 = vector.splatf 0.0 : vector<8xf32>
  %init = vector.fragment<init> %zero8 shape [%c16, %c16] : vector<8xf32>
  %k_steps = index.div %k, %c_ks : index
  %k_last = index.sub %k, %c_ks : index
  %x_c31 = index.constant 31 : index
  %x_lim = index.sub %k, %x_c31 : index
  %wb_row = index.add %wave_col, %lane_row : index
  %wb_stride = index.constant {S * 2} : offset
  %wb_off = index.scale %wb_row, %wb_stride : index, offset -> offset
  %w_wave_view = buffer.view %w_stage[%wb_off] : buffer -> view<{WVR}x{S}xf16>""")

    def loads(sfx, kvar):
        """the stage's global loads at K origin kvar: (lines, [(name, type)])"""
        t, vals = [], []
        t.append(f"    %x_colv{sfx} = index.add {kvar}, %x_stage_col : index")
        t.append(f"    %x_col{sfx} = index.assume %x_colv{sfx} [lt(%x_colv{sfx}, %x_lim)] : index")
        t.append(f"    %x_raw{sfx} = vector.load %x_view[%x_row, %x_col{sfx}] : view<[%rows]x[%k]xf16> -> vector<32xf16>")
        vals.append((f"%x_raw{sfx}", "vector<32xf16>"))
        if xr == 2:
            t.append(f"    %x_raw1{sfx} = vector.load %x_view[%x_row1, %x_col{sfx}] : view<[%rows]x[%k]xf16> -> vector<32xf16>")
            vals.append((f"%x_raw1{sfx}", "vector<32xf16>"))
        for s in range(nsl):
            t.append(f"""    %w_c{s}{sfx}_o = index.constant {slw * s} : index
    %w_c{s}{sfx}_a = index.add {kvar}, %stage_col : index
    %w_c{s}{sfx} = index.add %w_c{s}{sfx}_a, %w_c{s}{sfx}_o : index
    %w_b{s}{sfx} = index.scale %w_c{s}{sfx}, %two : index, offset -> offset
    %w_o{s}{sfx} = index.add %w_row_origin, %w_b{s}{sfx} : offset
    %w_v{s}{sfx} = buffer.view {wsrc}[%w_o{s}{sfx}] : buffer -> view<{slw // 2}xi32>
    %w_raw{s}{sfx} = vector.load %w_v{s}{sfx}[0] : view<{slw // 2}xi32> -> vector<{slw // 2}xi32>""")
            vals.append((f"%w_raw{s}{sfx}", f"vector<{slw // 2}xi32>"))
        return t, vals

    pl, pv = loads("p", "%c0")
    L += [l[2:] for l in pl]
    accs = [f"{wi}r{r}c{c}" for wi in range(nw) for r in range(RF) for c in range(cfr)]
    _, nv = loads("n", "%k_next")
    carried = [(f"%cr{i}", pv[i][0], nv[i][0], pv[i][1]) for i in range(len(pv))]
    L.append("  " + ", ".join(f"%o{a}" for a in accs) + ", " + ", ".join(f"%unused_{i}" for i in range(len(carried)))
             + " = scf.for %step = [%c0 to %k_steps step %c1](" + ", ".join(f"%i{a} = %init : vector<8xf32>" for a in accs) + ", "
             + ", ".join(f"{c[0]} = {c[1]} : {c[3]}" for c in carried) + ") -> ("
             + ", ".join("vector<8xf32>" for _ in accs) + ", " + ", ".join(c[3] for c in carried) + ") {")
    L.append("    %k_origin = index.mul %step, %c_ks : index")
    L.append(f"    vector.store %cr0, %x_stage_view[%x_stage_row, %x_stage_col] : vector<32xf16>, view<256x{S}xf16>")
    ci = 1
    if xr == 2:
        L.append(f"    vector.store %cr1, %x_stage_view[%x_stage_row1, %x_stage_col] : vector<32xf16>, view<256x{S}xf16>")
        ci = 2
    for s in range(nsl):
        L.append(f"""    %wst{s}_o = index.constant {slw * s} : index
    %wst{s}_c = index.add %stage_col, %wst{s}_o : index
    %wst{s} = vector.bitcast %cr{ci + s} : vector<{slw // 2}xi32> to vector<{slw}xf16>
    vector.store %wst{s}, %w_stage_view[%stage_row, %wst{s}_c] : vector<{slw}xf16>, view<{TW}x{S}xf16>""")
    L.append("    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    L.append("    %k_next_raw = index.add %k_origin, %c_ks : index\n    %k_next = index.min %k_next_raw, %k_last : index")
    nl, _ = loads("n", "%k_next")
    L += nl
    cur = {a: f"%i{a}" for a in accs}
    rowv = ["%wave_row"] + [f"%wave_row{r}" for r in range(1, RF)]
    for kk in range(ks // 16):
        L.append(f"    %fk{kk} = index.constant {kk * 16} : index")
        for r in range(RF):
            L.append(f"    %l{r}_{kk} = vector.fragment.load<lhs> %x_stage_view[{rowv[r]}, %fk{kk}] shape [%c16, %c16] : view<256x{S}xf16> -> vector<16xf16>")
        for wi in range(nw):
            for c in range(cfr):
                L.append(f"""    %wr{wi}{c}_{kk} = index.constant {wi * TN + c * 16} : index
    %rv{wi}{c}_{kk} = vector.load %w_wave_view[%wr{wi}{c}_{kk}, %fk{kk}] : view<{WVR}x{S}xf16> -> vector<16xf16>
    %rf{wi}{c}_{kk} = vector.fragment<rhs> %rv{wi}{c}_{kk} shape [%c16, %c16] : vector<16xf16>""")
        for wi in range(nw):
            for c in range(cfr):
                for r in range(RF):
                    a = f"{wi}r{r}c{c}"
                    L.append(f"    %m{a}_{kk} = vector.mma %l{r}_{kk}, %rf{wi}{c}_{kk}, {cur[a]} : vector<16xf16>, vector<16xf16>, vector<8xf32>")
                    cur[a] = f"%m{a}_{kk}"
    L.append("    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    L.append("    scf.yield " + ", ".join(cur[a] for a in accs) + ", " + ", ".join(c[2] for c in carried) + " : "
             + ", ".join("vector<8xf32>" for _ in accs) + ", " + ", ".join(c[3] for c in carried) + "\n  }")
    return "\n".join(L) + "\n" + tail
