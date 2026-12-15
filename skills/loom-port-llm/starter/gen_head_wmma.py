"""Wide verification head on int8 WMMA (choice decode.head.wmma, env HEAD_WMMA): 17-64 token epochs read the head once.

The int8 head matvecs (g_head_mv_t16_q8, gen_llm.head_mv) hold 16 spans' activations in registers, so a 64-token epoch streams and
DECODES the head four times and spends ~45 VALU operations per (row, token, 32-value group) (Qwen3.5-9B on the R9700: 8.2 ms per
64-token step, issue-bound, one weight pass is ~2 ms). g_head_mv_wmma{TG}_q8 (TG = 32 or 64 spans per workgroup column) decodes
every 128-row chunk once per workgroup and multiplies it with all TG tokens on gfx12 int8 WMMA (v_wmma_i32_16x16x16_iu8):

  workgroup (span group, 128-row chunk), 256 threads = 8 waves; wave w owns weight rows 16 w .. 16 w + 15 (the WMMA's N axis), the
  TG tokens are the M axis (TG / 16 tiles). K runs in stages of 128 values (4 groups of 32): the workgroup decodes the stage's weight
  codes (g_q6_k_icodes, bit for bit the matvec's codes) and loads the tokens' int8 codes into LDS; every group is two K = 16 WMMAs
  per token tile (int32, exact) whose results are scaled as iq_dot does (q6_k: (ilo s0 + ihi s1) da) and accumulated in F32.

Numerics: the integer dots are exact and the per-group scaling is the matvec's, but the groups are summed sequentially per
(token, row) (the matvec's xor butterfly tree over 32 lanes then the 4 waves in order is not reproduced): results differ from
g_head_mv_t16_q8 by float summation order (~1e-7 relative), deterministic and independent of the other tokens in the epoch. The
trunk of 17+ token epochs already takes the GEMM (draft.verify.mm_from), so verification is not bit-equal to decode there either.

Outputs are those of head_mv_whole (partials[span, chunk] = (best logit bits, lowest best row), logits[span, row]), same
packet/liveness/token lookup. Only q6_k heads (the Qwen3.5 / Q4_K_M family) are generated; other formats keep the matvec."""
import os

ACTIVE = False   # set by gen_llm when the WMMA kernels are emitted (head_wiring then routes 17+ spans to them)
PXW = 144    # LDS row pitch (bytes) of the weight and activation stages: 128 values + 16 pad (bank spread)
PXA = 144
LGP = 132    # row pitch (floats) of the logits tile


def enabled():
    return os.environ.get("HEAD_WMMA", "0").lower() not in ("", "0", "false", "no", "off")


def widths():
    """Token widths of the WMMA variants, ascending (HEAD_WMMA_WIDTHS, default 32,64): the smallest one >= the epoch's spans launches."""
    return tuple(int(x) for x in os.environ.get("HEAD_WMMA_WIDTHS", "32,64").split(",") if x)


def opts():
    """HEAD_WMMA_OPTS: comma-separated design switches. swar: the weight stage loads each superblock half's ql / qh once and assembles the
    codes of its two groups on 32-bit words (as decode.q6k.swar) instead of two g_q6_k_icodes calls; bcast: the per-token scale
    table is one float per (group, token), read through a stride-0 result-fragment view instead of a x16 replicated table."""
    return {x for x in os.environ.get("HEAD_WMMA_OPTS", "").split(",") if x}


def name(tg):
    return f"g_head_mv_wmma{tg}_q8_rdna4"


def head_mv_wmma(tg, V, H, fmt="q6_k", rb=None, block_bytes=210, target=True):
    """IR text of g_head_mv_wmma{tg}_q8 over a V x H q6_k head (rb row bytes, block_bytes per 256-value block)."""
    assert fmt == "q6_k" and tg in (16, 32, 48, 64) and H % 128 == 0
    NT = tg // 16
    CH = (V + 127) // 128
    HG = H // 32
    rb = rb or H // 256 * block_bytes
    NS = H // 128                       # stages
    WST = 128 * PXW
    XST = tg * PXA
    WSC = 128 * 4 * 2 * 4
    O = opts()
    SWAR, BCAST = "swar" in O, "bcast" in O
    DAV = 4 * tg * 4 * (1 if BCAST else 16)
    TBL = tg * 2 * 4
    o_x, o_sc = WST, WST + XST
    o_da = max(WST + XST + WSC, tg * LGP * 4)   # the logits tile overlays the stages; the scale tables and the span table sit after it
    o_tb = o_da + DAV
    total = o_tb + TBL
    lg_bytes = tg * LGP * 4
    assert lg_bytes <= o_tb, (lg_bytes, o_tb)
    nm = name(tg)
    L = []
    A = L.append
    A(f"""
kernel.def {"target(@rdna4) " if target else ""}export("{nm}") @{nm}(%spans: index) {{
  %c1 = index.constant 1 : index
  %lanes = index.constant 256 : index
  %chunks = index.constant {CH} : index
  %tg = index.constant {tg} : index
  %tg_less = index.constant {tg - 1} : index
  %padded = index.add %spans, %tg_less : index
  %span_groups = index.div %padded, %tg : index
  kernel.launch.config workgroups(%span_groups, %chunks, %c1) workgroup_size(%lanes, %c1, %c1) : index
}} launch(%spans_arg: index, %tokens_arg: index, %metadata: buffer, %h: buffer, %w: buffer, %partials: buffer, %logits: buffer) {{
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %chunk_id = kernel.workgroup.id<y> : index
  %chunk = index.assume %chunk_id [range(%chunk_id, 0, {CH - 1})] : index
  %sgroup = kernel.workgroup.id<x> : index
  %tid_id = kernel.workitem.id<x> : index
  %tid = index.assume %tid_id [range(%tid_id, 0, 255)] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, 7)] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c16o = index.constant 16 : offset
  %c0 = index.constant 0 : index
  %c1x = index.constant 1 : index
  %c1 = index.constant 1 : index
  %tg = index.constant {tg} : index
  %c2 = index.constant 2 : index
  %c4 = index.constant 4 : index
  %c8 = index.constant 8 : index
  %c16 = index.constant 16 : index
  %c32 = index.constant 32 : index
  %c128 = index.constant 128 : index
  %zero_f = scalar.constant 0.0 : f32
  %neg_inf = scalar.constant -3.0e38 : f32
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %false = scalar.constant false : i1
  %rows = index.constant 128 : index
  %vocab = index.constant {V} : index
  %row_bytes = index.constant {rb} : offset
  %block_bytes = index.constant {block_bytes} : offset
  %header = buffer.view %metadata[%zero] : buffer -> view<4xi32>
  %count32 = view.load %header[0] : view<4xi32> -> i32
  %count_bound = scalar.assume %count32 [range(%count32, 0, 8192)] : i32
  %count = index.cast %count_bound : i32 to index
  %packets = buffer.view %metadata[%c16o] : buffer -> view<[%spans]x9xi32>
  %xq_view = buffer.view %h[%zero] : buffer -> view<[%tokens]x{HG}x8xi32>
  %xm_k = index.constant {H} : offset
  %xm_off = index.scale %tokens, %xm_k : index, offset -> offset
  %xm_view = buffer.view %h[%xm_off] : buffer -> view<[%tokens]x{HG}x2xf32>
  %span0 = index.mul %sgroup, %tg : index
  %first_row = index.mul %chunk, %rows : index
  // ---- LDS: weight stage | activation stage | scales | da (replicated x16 for the result-fragment load) | span table (logits tile overlays the first three)
  %lds_bytes = index.constant {total} : offset
  %lds = buffer.alloca<workgroup> align(16) %lds_bytes : buffer
  %o_x = index.constant {o_x} : offset
  %o_sc = index.constant {o_sc} : offset
  %o_da = index.constant {o_da} : offset
  %o_tb = index.constant {o_tb} : offset
  %a_schema = encoding.define #encoding.operand<element_format=i8, payload_elements=8, payload_registers=2> : encoding<schema>
  %a_layout = encoding.layout.dense : encoding<layout>
  %bc_layout = encoding.layout.strided [1, 0] : encoding<layout>
  %b_layout = encoding.layout.strided [1, {PXW}] : encoding<layout>
  %a_storage = encoding.define #encoding.storage {{layout = %a_layout : encoding<layout>, schema = %a_schema : encoding<schema>}} : encoding<storage>
  %b_storage = encoding.define #encoding.storage {{layout = %b_layout : encoding<layout>, schema = %a_schema : encoding<schema>}} : encoding<storage>
  %w_st = buffer.view %lds[%zero] : buffer -> view<128x{PXW}xi8>
  %w_stb = buffer.view %lds[%zero] : buffer -> view<{PXW}x128xi8, %b_storage>
  %x_sti = buffer.view %lds[%o_x] : buffer -> view<{tg}x{PXA // 4}xi32>
  %x_sta = buffer.view %lds[%o_x] : buffer -> view<{tg}x{PXA}xi8, %a_storage>
  %sc_view = buffer.view %lds[%o_sc] : buffer -> view<128x4x2xf32>
  %da_view = buffer.view %lds[%o_da] : buffer -> view<{4 * tg}x16xf32{", %bc_layout" if BCAST else ""}>
  %tb_view = buffer.view %lds[%o_tb] : buffer -> view<{tg}x2xi32>
  %lg_view = buffer.view %lds[%zero] : buffer -> view<{tg}x{LGP}xf32>
  // ---- span table: token row and liveness of each of the workgroup's spans (head_mv_whole's per-span prologue)
  %tab = index.cmp ult, %tid, %tg : index
  scf.if %tab {{
    %sp_raw = index.add %span0, %tid : index
    %in_s = index.cmp ult, %sp_raw, %spans : index
    %in_c = index.cmp ult, %sp_raw, %count : index
    %in = scalar.andi %in_s, %in_c : i1
    %live, %tok = scf.if %in -> (i32, i32) {{
      %sp = index.assume %sp_raw [lt(%sp_raw, %spans)] : index
      %flags = view.load %packets[%sp, 6] : view<[%spans]x9xi32> -> i32
      %bits = scalar.andi %flags, %c1_i32 : i32
      %length32 = view.load %packets[%sp, 0] : view<[%spans]x9xi32> -> i32
      %input32 = view.load %packets[%sp, 4] : view<[%spans]x9xi32> -> i32
      %last32 = scalar.addi %input32, %length32 : i32
      %tok32 = scalar.subi %last32, %c1_i32 : i32
      %tok_low = scalar.maxsi %tok32, %c0_i32 : i32
      %tok_bound = scalar.assume %tok_low [range(%tok_low, 0, 8191)] : i32
      %tok_value = index.cast %tok_bound : i32 to index
      %tokens_last = index.sub %tokens, %c1x : index
      %tok_safe = index.min %tok_value, %tokens_last : index
      %tok_i = index.cast %tok_safe : index to i32
      scf.yield %bits, %tok_i : i32, i32
    }} else {{
      scf.yield %c0_i32, %c0_i32 : i32, i32
    }}
    view.store %tok, %tb_view[%tid, %c0] : i32, view<{tg}x2xi32>
    view.store %live, %tb_view[%tid, %c1x] : i32, view<{tg}x2xi32>
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  // ---- this thread's stage roles
  %act_t = index.div %tid, %c4 : index
  %act_q = index.rem %tid, %c4 : index
  %act_on = index.cmp ult, %act_t, %tg : index
  %tg_last = index.constant {tg - 1} : index
  %act_tc = index.min %act_t, %tg_last : index
  %act_tok_i = view.load %tb_view[%act_tc, %c0] : view<{tg}x2xi32> -> i32
  %act_live_i = view.load %tb_view[%act_tc, %c1x] : view<{tg}x2xi32> -> i32
  %act_tok_b = scalar.assume %act_tok_i [range(%act_tok_i, 0, 8191)] : i32
  %act_tok = index.cast %act_tok_b : i32 to index
  %act_live = scalar.cmpi ne, %act_live_i, %c0_i32 : i32
  %act_use = scalar.andi %act_live, %act_on : i1
  %act_q8 = index.mul %act_q, %c8 : index
  %w_rl = index.div %tid, %c2 : index
  %w_part = index.rem %tid, %c2 : index
  %w_row_value = index.add %first_row, %w_rl : index
  %w_last = index.constant {V - 1} : index
  %w_row = index.min %w_row_value, %w_last : index
  %w_ro = index.scale %w_row, %row_bytes : index, offset -> offset
  %wave16 = index.mul %wave, %c16 : index
  %lane_n = index.rem %lane, %c16 : index
  %my_row = index.add %wave16, %lane_n : index
  %izero = vector.splati 0 : vector<8xi32>
  %iinit = vector.fragment<init> %izero shape [%c16, %c16] : vector<8xi32>
  %fzero = vector.splatf 0.0 : vector<8xf32>
""")
    accs = [f"%acc{t}" for t in range(NT)]
    PF = "pf" in O and SWAR
    CARRY = [("xc", "vector<8xi32>"), ("xd", "f32"), ("ql_w", "vector<8xi32>"), ("qh_w", "vector<8xi32>"), ("scb", "vector<8xi8>"), ("dd", "f32")]

    def loads(S, X):
        """Global loads of stage S (names suffixed X): the activation codes + scale of this thread's (token, group), and with swar the
        superblock half's ql / qh words, the scale bytes and d of this thread's row."""
        t = f"""    %blk{X} = index.div {S}, %c2 : index
    %half{X} = index.rem {S}, %c2 : index
    %blk_bytes{X} = index.scale %blk{X}, %block_bytes : index, offset -> offset
    %w_o{X} = index.add %w_ro, %blk_bytes{X} : offset
    %gk_a{X} = index.mul {S}, %c4 : index
    %gk{X} = index.add %gk_a{X}, %act_q : index
    %xc{X}, %xd{X} = scf.if %act_use -> (vector<8xi32>, f32) {{
      %tk{X} = index.assume %act_tok [range(%act_tok, 0, 8191), lt(%act_tok, %tokens)] : index
      %gb{X} = index.assume %gk{X} [lt(%gk{X}, {HG})] : index
      %cw{X} = vector.load %xq_view[%tk{X}, %gb{X}, %c0] : view<[%tokens]x{HG}x8xi32> -> vector<8xi32>
      %mt{X} = vector.load %xm_view[%tk{X}, %gb{X}, %c0] : view<[%tokens]x{HG}x2xf32> -> vector<2xf32>
      %m0{X} = vector.extract %mt{X}[0] : vector<2xf32> -> f32
      scf.yield %cw{X}, %m0{X} : vector<8xi32>, f32
    }} else {{
      %zi8{X} = vector.splati 0 : vector<8xi32>
      scf.yield %zi8{X}, %zero_f : vector<8xi32>, f32
    }}
"""
        if SWAR:
            t += f"""    %ql_o_a{X} = index.mul %half{X}, %c64 : index
    %ql_o_c{X} = index.add %ql_o_a{X}, %ql_o_b : index
    %ql_o_i{X} = index.cast %ql_o_c{X} : index to offset
    %ql_o{X} = index.add %w_o{X}, %ql_o_i{X} : offset
    %ql_v{X} = buffer.view %w[%ql_o{X}] : buffer -> view<32xi8>
    %ql{X} = vector.load %ql_v{X}[0] : view<32xi8> -> vector<32xi8>
    %ql_w{X} = vector.bitcast %ql{X} : vector<32xi8> to vector<8xi32>
    %qh_o_a{X} = index.mul %half{X}, %c32 : index
    %qh_o_b{X} = index.add %qh_o_a{X}, %c128 : index
    %qh_o_i{X} = index.cast %qh_o_b{X} : index to offset
    %qh_o{X} = index.add %w_o{X}, %qh_o_i{X} : offset
    %qh_v{X} = buffer.view %w[%qh_o{X}] : buffer -> view<32xi8>
    %qh{X} = vector.load %qh_v{X}[0] : view<32xi8> -> vector<32xi8>
    %qh_w{X} = vector.bitcast %qh{X} : vector<32xi8> to vector<8xi32>
    %sc_o_a{X} = index.mul %half{X}, %c8 : index
    %sc_o_d{X} = index.add %sc_o_a{X}, %sc_o_c : index
    %sc_o_i{X} = index.cast %sc_o_d{X} : index to offset
    %sc_o{X} = index.add %w_o{X}, %sc_o_i{X} : offset
    %sc_v{X} = buffer.view %w[%sc_o{X}] : buffer -> view<8xi8>
    %scb{X} = vector.load %sc_v{X}[0] : view<8xi8> -> vector<8xi8>
    %dd_o{X} = index.add %w_o{X}, %dd_off : offset
    %dd_v{X} = buffer.view %w[%dd_o{X}] : buffer -> view<1xf16>
    %dd_h{X} = view.load %dd_v{X}[0] : view<1xf16> -> f16
    %dd{X} = scalar.extf %dd_h{X} : f16 to f32
"""
        return t

    def stage_store(X):
        t = f"""    scf.if %act_on {{
      vector.store %xc{X}, %x_sti[%act_tc, %act_q8] : vector<8xi32>, view<{tg}x{PXA // 4}xi32>
      {"" if BCAST else f"%dvec = vector.splat %xd{X} : vector<16xf32>"}
      %da_row_a = index.mul %act_q, %tg : index
      %da_row = index.add %da_row_a, %act_tc : index
      {f"view.store %xd{X}, %da_view[%da_row, %c0] : f32, view<{4 * tg}x16xf32, %bc_layout>" if BCAST else f"vector.store %dvec, %da_view[%da_row, %c0] : vector<16xf32>, view<{4 * tg}x16xf32>"}
    }}
"""
        if SWAR:
            for jj in range(2):
                t += f"""    {f"%ql_s1{X} = vector.shrui %ql_w{X}, %four_w : vector<8xi32>" if jj else ""}
    %low_w{jj}{X} = vector.andi {f"%ql_s1{X}" if jj else f"%ql_w{X}"}, %nib_w : vector<8xi32>
    %qh_s{jj}{X} = vector.shrui %qh_w{X}, %sh_hi{jj} : vector<8xi32>
    %qh_b{jj}{X} = vector.andi %qh_s{jj}{X}, %two_w : vector<8xi32>
    %hi_w{jj}{X} = vector.shli %qh_b{jj}{X}, %four_w : vector<8xi32>
    %comb_w{jj}{X} = vector.ori %low_w{jj}{X}, %hi_w{jj}{X} : vector<8xi32>
    %flip_w{jj}{X} = vector.xori %comb_w{jj}{X}, %bit5_w : vector<8xi32>
    %neg_w{jj}{X} = vector.andi %flip_w{jj}{X}, %bit5_w : vector<8xi32>
    %neg1_w{jj}{X} = vector.shli %neg_w{jj}{X}, %one_w : vector<8xi32>
    %neg2_w{jj}{X} = vector.shli %neg_w{jj}{X}, %two_s : vector<8xi32>
    %neg12_w{jj}{X} = vector.ori %neg1_w{jj}{X}, %neg2_w{jj}{X} : vector<8xi32>
    %sgn_w{jj}{X} = vector.ori %flip_w{jj}{X}, %neg12_w{jj}{X} : vector<8xi32>
    %jx{jj}{X} = index.add %w_part, {"%c0" if jj == 0 else "%c2"} : index
    %wk{jj}{X} = index.mul %jx{jj}{X}, %c8 : index
    vector.store %sgn_w{jj}{X}, %w_sti[%w_rl, %wk{jj}{X}] : vector<8xi32>, view<128x{PXW // 4}xi32>
    %sa{jj}{X} = vector.extract %scb{X}[{2 * jj}] : vector<8xi8> -> i8
    %sb{jj}{X} = vector.extract %scb{X}[{2 * jj + 1}] : vector<8xi8> -> i8
    %saf{jj}{X} = scalar.sitofp %sa{jj}{X} : i8 to f32
    %sbf{jj}{X} = scalar.sitofp %sb{jj}{X} : i8 to f32
    %ws0_{jj}{X} = scalar.mulf %saf{jj}{X}, %dd{X} : f32
    %ws1_{jj}{X} = scalar.mulf %sbf{jj}{X}, %dd{X} : f32
    %wsv{jj}{X} = vector.from_elements %ws0_{jj}{X}, %ws1_{jj}{X} : vector<2xf32>
    %jxs{jj}{X} = index.assume %jx{jj}{X} [range(%jx{jj}{X}, 0, 3)] : index
    vector.store %wsv{jj}{X}, %sc_view[%w_rl, %jxs{jj}{X}, %c0] : vector<2xf32>, view<128x4x2xf32>
"""
        else:
            for jj in range(2):
                t += f"""    %jx{jj} = index.add %w_part, {"%c0" if jj == 0 else "%c2"} : index
    %wg{jj} = index.add %half4, %jx{jj} : index
    %wq{jj}, %ws0_{jj}, %ws1_{jj} = func.call @g_q6_k_icodes(%w, %w_o, %wg{jj}) : (buffer, offset, index) -> (vector<32xi8>, f32, f32)
    %wk{jj} = index.mul %jx{jj}, %c32 : index
    vector.store %wq{jj}, %w_st[%w_rl, %wk{jj}] : vector<32xi8>, view<128x{PXW}xi8>
    %wsv{jj} = vector.from_elements %ws0_{jj}, %ws1_{jj} : vector<2xf32>
    %jxs{jj} = index.assume %jx{jj} [range(%jx{jj}, 0, 3)] : index
    vector.store %wsv{jj}, %sc_view[%w_rl, %jxs{jj}, %c0] : vector<2xf32>, view<128x4x2xf32>
"""
        return t

    if SWAR:   # loop-invariant constants of the swar decode and its loads
        A("""  %c64 = index.constant 64 : index
  %c8x = index.constant 8 : index
  %c192 = index.constant 192 : index
  %dd_off = index.constant 208 : offset
  %nib_w = vector.splati 252645135 : vector<8xi32>
  %two_w = vector.splati 50529027 : vector<8xi32>
  %bit5_w = vector.splati 538976288 : vector<8xi32>
  %one_w = vector.splati 1 : vector<8xi32>
  %two_s = vector.splati 2 : vector<8xi32>
  %four_w = vector.splati 4 : vector<8xi32>
  %part2 = index.mul %w_part, %c2 : index
  %part2_i = index.cast %part2 : index to i32
  %sh_hi0 = vector.splat %part2_i : vector<8xi32>
  %sh_hi1 = vector.addi %sh_hi0, %four_w : vector<8xi32>
  %w_sti = buffer.view %lds[%zero] : buffer -> view<128x""" + str(PXW // 4) + """xi32>
  %ql_o_b = index.mul %w_part, %c32 : index
  %sc_o_b = index.mul %w_part, %c2 : index
  %sc_o_c = index.add %sc_o_b, %c192 : index
""")
    if PF:
        A(f"  %last_stage = index.constant {NS - 1} : index")
        A(loads("%c0", "_p"))
        carried = [f"%{n}_i = %{n}_p : {ty}" for n, ty in CARRY]
        A("  " + ", ".join(f"{a}_o" for a in accs) + ", " + ", ".join(f"%{n}_end" for n, _ in CARRY) + f" = scf.for %s = [%c0 to %nstages step %c1](" +
          ", ".join(f"{a} = %fzero : vector<8xf32>" for a in accs) + ", " + ", ".join(carried) + ") -> (" +
          ", ".join("vector<8xf32>" for _ in accs) + ", " + ", ".join(ty for _, ty in CARRY) + ") {")
        A("    // ---- stage s: decode the loaded words, then load stage s + 1 while the WMMAs of stage s run")
        A(stage_store("_i"))
    else:
        A("  " + ", ".join(f"{a}_o" for a in accs) + f" = scf.for %s = [%c0 to %nstages step %c1](" +
          ", ".join(f"{a} = %fzero : vector<8xf32>" for a in accs) + ") -> (" + ", ".join("vector<8xf32>" for _ in accs) + ") {")
        A("    // ---- stage: weights (thread = row x half of the 4 groups) and activations (thread = token x group)")
        A(loads("%s", ""))
        A(f"    %half4 = index.mul %half, %c4 : index")
        A(stage_store(""))
    A("    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    if PF:
        A("    %s_n = index.add %s, %c1 : index\n    %s_nc = index.min %s_n, %last_stage : index")
        A(loads("%s_nc", "_n"))
    cur = {t: f"%acc{t}" for t in range(NT)}
    for jg in range(4):
        A(f"""    %kb{jg}_lo = index.constant {32 * jg} : index
    %kb{jg}_hi = index.constant {32 * jg + 16} : index
    %bl{jg} = vector.fragment.load<rhs> %w_stb[%kb{jg}_lo, %wave16] shape [%c16, %c16] : view<{PXW}x128xi8, %b_storage> -> vector<2xi32>
    %bh{jg} = vector.fragment.load<rhs> %w_stb[%kb{jg}_hi, %wave16] shape [%c16, %c16] : view<{PXW}x128xi8, %b_storage> -> vector<2xi32>
    %js{jg} = index.constant {jg} : index
    %s0_{jg} = view.load %sc_view[%my_row, %js{jg}, %c0] : view<128x4x2xf32> -> f32
    %s1_{jg} = view.load %sc_view[%my_row, %js{jg}, %c1x] : view<128x4x2xf32> -> f32
    %s0v{jg} = vector.splat %s0_{jg} : vector<8xf32>
    %s1v{jg} = vector.splat %s1_{jg} : vector<8xf32>""")
        for t in range(NT):
            A(f"""    %tr{jg}_{t} = index.constant {16 * t} : index
    %al{jg}_{t} = vector.fragment.load<lhs> %x_sta[%tr{jg}_{t}, %kb{jg}_lo] shape [%c16, %c16] : view<{tg}x{PXA}xi8, %a_storage> -> vector<2xi32>
    %ah{jg}_{t} = vector.fragment.load<lhs> %x_sta[%tr{jg}_{t}, %kb{jg}_hi] shape [%c16, %c16] : view<{tg}x{PXA}xi8, %a_storage> -> vector<2xi32>
    %il{jg}_{t} = vector.mma %al{jg}_{t}, %bl{jg}, %iinit : vector<2xi32>, vector<2xi32>, vector<8xi32>
    %ih{jg}_{t} = vector.mma %ah{jg}_{t}, %bh{jg}, %iinit : vector<2xi32>, vector<2xi32>, vector<8xi32>
    %dr{jg}_{t} = index.constant {jg * tg + 16 * t} : index
    %dv{jg}_{t} = vector.fragment.load<result> %da_view[%dr{jg}_{t}, %c0] shape [%c16, %c16] : view<{4 * tg}x16xf32{", %bc_layout" if BCAST else ""}> -> vector<8xf32>
    %fl{jg}_{t} = vector.sitofp %il{jg}_{t} : vector<8xi32> to vector<8xf32>
    %fh{jg}_{t} = vector.sitofp %ih{jg}_{t} : vector<8xi32> to vector<8xf32>
    %p0{jg}_{t} = vector.mulf %fl{jg}_{t}, %s0v{jg} : vector<8xf32>
    %p1{jg}_{t} = vector.fmaf %fh{jg}_{t}, %s1v{jg}, %p0{jg}_{t} : vector<8xf32>
    %ac{jg}_{t} = vector.fmaf %p1{jg}_{t}, %dv{jg}_{t}, {cur[t]} : vector<8xf32>""")
            cur[t] = f"%ac{jg}_{t}"
    A("    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    A("    scf.yield " + ", ".join(cur[t] for t in range(NT)) + (", " + ", ".join(f"%{n}_n" for n, _ in CARRY) if PF else "") + " : " + ", ".join("vector<8xf32>" for _ in accs) + (", " + ", ".join(ty for _, ty in CARRY) if PF else ""))
    A("  }")
    # epilogue
    for t in range(NT):
        A(f"""  %er{t} = index.constant {16 * t} : index
  vector.fragment.store<result> %acc{t}_o, %lg_view[%er{t}, %wave16] shape [%c16, %c16] : vector<8xf32>, view<{tg}x{LGP}xf32>""")
    A(f"""  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %partial_view = buffer.view %partials[%zero] : buffer -> view<[%spans]x{CH}x2xi32>
  %logit_view = buffer.view %logits[%zero] : buffer -> view<[%spans]x{CH * 128}xf32>
  // logits: thread = row, two token phases (coalesced over rows)
  %e_r = index.rem %tid, %c128 : index
  %e_ph = index.div %tid, %c128 : index
  %e_rowv = index.add %first_row, %e_r : index
  %e_inv = index.cmp ult, %e_rowv, %vocab : index
  %e_lrow = index.assume %e_rowv [range(%e_rowv, 0, {CH * 128 - 1})] : index
  %half_tg = index.constant {tg // 2} : index
  scf.for %i = [%c0 to %half_tg step %c1] {{
    %i2 = index.mul %i, %c2 : index
    %j = index.add %i2, %e_ph : index
    %jb = index.assume %j [range(%j, 0, {tg - 1})] : index
    %lv_i = view.load %tb_view[%jb, %c1x] : view<{tg}x2xi32> -> i32
    %lv = scalar.cmpi ne, %lv_i, %c0_i32 : i32
    scf.if %lv {{
      %v = view.load %lg_view[%jb, %e_r] : view<{tg}x{LGP}xf32> -> f32
      %sp = index.add %span0, %jb : index
      %sps = index.assume %sp [lt(%sp, %spans)] : index
      %stored = scf.select %e_inv, %v, %neg_inf : f32
      view.store %stored, %logit_view[%sps, %e_lrow] : f32, view<[%spans]x{CH * 128}xf32>
    }}
  }}
  // argmax per token (ascending rows, strict >: the lowest best row)
  scf.if %tab {{
    %aj = index.assume %tid [range(%tid, 0, {tg - 1})] : index
    %lv_i = view.load %tb_view[%aj, %c1x] : view<{tg}x2xi32> -> i32
    %lv = scalar.cmpi ne, %lv_i, %c0_i32 : i32
    scf.if %lv {{
      %best, %best_id = scf.for %r = [%c0 to %rows step %c1](%bv = %neg_inf : f32, %bi = %c0_i32 : i32) -> (f32, i32) {{
        %rb = index.assume %r [range(%r, 0, 127)] : index
        %v = view.load %lg_view[%aj, %rb] : view<{tg}x{LGP}xf32> -> f32
        %row_value = index.add %first_row, %rb : index
        %in_vocab = index.cmp ult, %row_value, %vocab : index
        %greater = scalar.cmpf ogt, %v, %bv : f32
        %better = scalar.andi %greater, %in_vocab : i1
        %row32 = index.cast %row_value : index to i32
        %nv = scf.select %better, %v, %bv : f32
        %ni = scf.select %better, %row32, %bi : i32
        scf.yield %nv, %ni : f32, i32
      }}
      %sp = index.add %span0, %aj : index
      %ss = index.assume %sp [lt(%sp, %spans)] : index
      %bits_value = scalar.bitcast %best : f32 to i32
      view.store %bits_value, %partial_view[%ss, %chunk, %c0] : i32, view<[%spans]x{CH}x2xi32>
      view.store %best_id, %partial_view[%ss, %chunk, %c1x] : i32, view<[%spans]x{CH}x2xi32>
    }}
  }}
  kernel.return
}}
""")
    text = "\n".join(L)
    text = text.replace("  %izero = vector.splati 0 : vector<8xi32>", f"  %nstages = index.constant {NS} : index\n  %izero = vector.splati 0 : vector<8xi32>", 1)
    return text
