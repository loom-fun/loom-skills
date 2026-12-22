"""draft.propose.screen (PROPOSE_SCREEN=BASIS.gguf, relative to the kit): DFlash-2 proposal candidates from a low-rank screen of the target's head.

A drafted step reads the whole output head twice: once to verify, once for the proposals. The proposals only need their top 16
candidates, and hidden states occupy few directions of the hidden space, so a rank-r copy of the head ranks the vocabulary almost as the
head does. BASIS (make_screen.py basis, one small file per model) holds `screen.basis.weight`, r x H in Q8_0: the r leading principal
directions B of the model's final hidden states. The build adds `screen.head.weight`, V x r in Q4_0 (the head times B^T), and puts both in
parameter/proposal-screen.gguf (make_screen.py head). One proposal pass:

1. z = B h (g_mv_q8_0_k<H>), quantized (g_quant_q8); 2. a = S z (g_mv_q4_0_k<r>): an approximate logit per vocabulary row;
3. g_scr_pick: 256 lanes each keep the best 2 rows of one residue class (row mod 256): 512 candidates;
4. g_scr_score: the candidates' exact logits from the target's own head (the head kernel's int8 arithmetic);
5. g_scr_top: the 16 best with g_dfl_topk's order and score transform, in its output buffers.

Bytes per pass at V = 202048, H = 6656, r = 512: 58 MB + 3.5 MB + 7 x 512 rows (13 MB) instead of 757 MB. Proposals only: the verified
output cannot change, a missed candidate costs acceptance. Matvec epochs (up to 16 block tokens); larger cohorts read the head."""
import os
import re
import sys

LANES, TOP = 256, 2
CAND = LANES * TOP
PER = 8   # candidates per g_scr_score workgroup


def path():
    p = os.environ.get("PROPOSE_SCREEN", "").strip()
    kit = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    return "" if p in ("", "0", "off") else os.path.abspath(p if os.path.isabs(p) else os.path.join(kit, p))


def tensors(V):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from make_screen import read_header
    b = read_header(path())["screen.basis.weight"]
    r = b["shape"][1]
    assert b["type"] == "q8_0" and r % 32 == 0, b
    return b, dict(shape=(r, V), bytes=V * r // 32 * 18)


def _span(rows="%rows"):
    """live, token row of proposal row %row (g_head_mv's packet rules)"""
    return f"""  %header = buffer.view %metadata[%zero] : buffer -> view<4xi32>
  %count32 = view.load %header[0] : view<4xi32> -> i32
  %count_b = scalar.assume %count32 [range(%count32, 0, 8192)] : i32
  %count = index.cast %count_b : i32 to index
  %packets = buffer.view %metadata[%c16o] : buffer -> view<[{rows}]x9xi32>
  %in_c = index.cmp ult, %row, %count : index
  %flags = view.load %packets[%row, 6] : view<[{rows}]x9xi32> -> i32
  %bits = scalar.andi %flags, %c1_i32 : i32
  %selected = scalar.cmpi ne, %bits, %c0_i32 : i32
  %live = scalar.andi %selected, %in_c : i1
  %length32 = view.load %packets[%row, 0] : view<[{rows}]x9xi32> -> i32
  %input32 = view.load %packets[%row, 4] : view<[{rows}]x9xi32> -> i32
  %last32 = scalar.addi %input32, %length32 : i32
  %tok32 = scalar.subi %last32, %c1_i32 : i32
  %tok_low = scalar.maxsi %tok32, %c0_i32 : i32
  %tok_b = scalar.assume %tok_low [range(%tok_low, 0, 8191)] : i32
  %tok_v = index.cast %tok_b : i32 to index
  %tok_last = index.sub %tokens, %c1 : index
  %tok_m = index.min %tok_v, %tok_last : index
  %token = index.assume %tok_m [lt(%tok_m, %tokens)] : index
"""


HEAD = """  %rows = index.assume %rows_arg [range(%rows_arg, 1, 8192)] : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %row_id = kernel.workgroup.id<x> : index
  %row = index.assume %row_id [range(%row_id, 0, 2147483646), lt(%row_id, %rows)] : index
  %zero = index.constant 0 : offset
  %c16o = index.constant 16 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %zero_f = scalar.constant 0.0 : f32
  %neg = scalar.constant -3.0e38 : f32
"""


def pick_kernel(V):
    U = 8
    body = []
    st = ("%v1", "%i1", "%v2", "%i2")
    for u in range(U):
        n = tuple(f"%{a}_{u}" for a in ("a1", "j1", "a2", "j2"))
        body.append(f"""      %cu{u} = index.constant {u * LANES} : index
      %r{u} = index.add %rb, %cu{u} : index
      %ok{u} = index.cmp ult, %r{u}, %vocab : index
      %rc{u} = index.min %r{u}, %vlast : index
      %rs{u} = index.assume %rc{u} [range(%rc{u}, 0, {V - 1})] : index
      %x{u}_ = view.load %av[%token, %rs{u}] : view<[%tokens]x{V}xf32> -> f32""")
    for u in range(U):
        n = tuple(f"%{a}_{u}" for a in ("a1", "j1", "a2", "j2"))
        body.append(f"""      %x{u} = scf.select %ok{u}, %x{u}_, %neg : f32
      %id{u} = index.cast %rs{u} : index to i32
      %g1_{u} = scalar.cmpf ogt, %x{u}, {st[0]} : f32
      %g2_{u} = scalar.cmpf ogt, %x{u}, {st[2]} : f32
      %t2_{u} = scf.select %g2_{u}, %x{u}, {st[2]} : f32
      %k2_{u} = scf.select %g2_{u}, %id{u}, {st[3]} : i32
      {n[2]} = scf.select %g1_{u}, {st[0]}, %t2_{u} : f32
      {n[3]} = scf.select %g1_{u}, {st[1]}, %k2_{u} : i32
      {n[0]} = scf.select %g1_{u}, %x{u}, {st[0]} : f32
      {n[1]} = scf.select %g1_{u}, %id{u}, {st[1]} : i32""")
        st = n
    return f"""
// draft.propose.screen (draft/gen_screen.py): per proposal row the best {TOP} vocabulary rows of each residue class mod {LANES}.
kernel.def export("g_scr_pick") @g_scr_pick(%rows: index) {{
  %c1 = index.constant 1 : index
  %lanes = index.constant {LANES} : index
  kernel.launch.config workgroups(%rows, %c1, %c1) workgroup_size(%lanes, %c1, %c1) : index
}} launch(%rows_arg: index, %tokens_arg: index, %metadata: buffer, %approx: buffer, %cand: buffer) {{
{HEAD}  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, {LANES - 1})] : index
{_span()}  %cv = buffer.view %cand[%zero] : buffer -> view<[%rows]x{TOP}x{LANES}xi32>
  %av = buffer.view %approx[%zero] : buffer -> view<[%tokens]x{V}xf32>
  %vocab = index.constant {V} : index
  %vlast = index.constant {V - 1} : index
  %step = index.constant {U * LANES} : index
  %lane32 = index.cast %lane : index to i32
  scf.if %live {{
    %f1, %n1, %f2, %n2 = scf.for %b = [%c0 to %vocab step %step](%v1 = %neg : f32, %i1 = %lane32 : i32, %v2 = %neg : f32, %i2 = %lane32 : i32) -> (f32, i32, f32, i32) {{
      %rb = index.add %b, %lane : index
{chr(10).join(body)}
      scf.yield {', '.join(st)} : f32, i32, f32, i32
    }}
    view.store %n1, %cv[%row, 0, %lane] : i32, view<[%rows]x{TOP}x{LANES}xi32>
    view.store %n2, %cv[%row, 1, %lane] : i32, view<[%rows]x{TOP}x{LANES}xi32>
  }}
  kernel.return
}}
"""


def score_kernel(V, H, fmt, row_bytes, block_bytes, codes):
    G = H // 32; W = -(-G // 32); LN = W * 32; GPB = {144: 8}[block_bytes]
    dots = "\n".join(f"""      %wk{k} = vector.slice %wq[{4 * k}] : vector<32xi8> -> vector<4xi8>
      %qk{k} = vector.slice %q[{4 * k}] : vector<32xi8> -> vector<4xi8>
      %ac{k} = vector.dot4i<s8s8> %wk{k}, %qk{k}, {f'%ac{k - 1}' if k else '%zero1i'} : vector<4xi8>, vector<4xi8>, vector<1xi32>""" for k in range(8))
    return f"""
// draft.propose.screen: the exact logits of the picked rows (g_head_mv_q8's arithmetic; {PER} candidates per workgroup).
kernel.def export("g_scr_score") @g_scr_score(%rows: index) {{
  %c1 = index.constant 1 : index
  %cw = index.constant {CAND // PER} : index
  %lanes = index.constant {LN} : index
  kernel.launch.config workgroups(%rows, %cw, %c1) workgroup_size(%lanes, %c1, %c1) : index
}} launch(%rows_arg: index, %tokens_arg: index, %metadata: buffer, %h: buffer, %w: buffer, %cand: buffer, %score: buffer) {{
{HEAD}  %cg_id = kernel.workgroup.id<y> : index
  %cg = index.assume %cg_id [range(%cg_id, 0, {CAND // PER - 1})] : index
  %item_id = kernel.workitem.id<x> : index
  %item = index.assume %item_id [range(%item_id, 0, {LN - 1})] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, {W - 1})] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
{_span()}  %cper = index.constant {PER} : index
  %cW = index.constant {W} : index
  %groups = index.constant {G} : index
  %row_bytes = index.constant {row_bytes} : offset
  %block_bytes = index.constant {block_bytes} : offset
  %zero32i8 = vector.splati 0 : vector<32xi8>
  %zero1i = vector.splati 0 : vector<1xi32>
  %ok = index.cmp ult, %item, %groups : index
  %g_last = index.constant {G - 1} : index
  %g_c = index.min %item, %g_last : index
  %g = index.assume %g_c [range(%g_c, 0, {G - 1})] : index
  %cgpb = index.constant {GPB} : index
  %blk = index.div %g, %cgpb : index
  %within = index.rem %g, %cgpb : index
  %ba = index.scale %blk, %block_bytes : index, offset -> offset
  %xq_view = buffer.view %h[%zero] : buffer -> view<[%tokens]x{G}x8xi32>
  %xm_k = index.constant {H} : offset
  %xm_off = index.scale %tokens, %xm_k : index, offset -> offset
  %xm_view = buffer.view %h[%xm_off] : buffer -> view<[%tokens]x{G}x2xf32>
  %cv = buffer.view %cand[%zero] : buffer -> view<[%rows]x{CAND // PER}x{PER}xi32>
  %sv = buffer.view %score[%zero] : buffer -> view<[%rows]x{CAND // PER}x{PER}xf32>
  %part_bytes = index.constant {W * PER * 4} : offset
  %parts = buffer.alloca<workgroup> align(16) %part_bytes : buffer
  %pv = buffer.view %parts[%zero] : buffer -> view<{W}x{PER}xf32>
  %use = scalar.andi %live, %ok : i1
  %first = index.cmp eq, %lane, %c0 : index
  scf.if %live {{
    %cw8 = vector.load %xq_view[%token, %g, %c0] : view<[%tokens]x{G}x8xi32> -> vector<8xi32>
    %cb = vector.bitcast %cw8 : vector<8xi32> to vector<32xi8>
    %okv = vector.splat %ok : vector<32xi1>
    %q = vector.select %okv, %cb, %zero32i8 : vector<32xi8>
    %da = view.load %xm_view[%token, %g, 0] : view<[%tokens]x{G}x2xf32> -> f32
    %xs = view.load %xm_view[%token, %g, 1] : view<[%tokens]x{G}x2xf32> -> f32
    scf.for %c = [%c0 to %cper step %c1] {{
      %cb8 = index.assume %c [range(%c, 0, {PER - 1})] : index
      %id32 = view.load %cv[%row, %cg, %cb8] : view<[%rows]x{CAND // PER}x{PER}xi32> -> i32
      %id_b = scalar.assume %id32 [range(%id32, 0, {V - 1})] : i32
      %id = index.cast %id_b : i32 to index
      %ro = index.scale %id, %row_bytes : index, offset -> offset
      %o = index.add %ro, %ba : offset
      %wq, %sc, %mn = func.call @g_{fmt}_icodes(%w, %o, %within) : (buffer, offset, index) -> (vector<32xi8>, f32, f32)
{dots}
      %ie = vector.extract %ac7[0] : vector<1xi32> -> i32
      %df = scalar.sitofp %ie : i32 to f32
      %pd = scalar.mulf %df, %sc : f32
      %pm = scalar.mulf %xs, %mn : f32
      %pq = scalar.subf %pd, %pm : f32
      %pa_ = scalar.mulf %pq, %da : f32
      %pa = scf.select %ok, %pa_, %zero_f : f32
      %sum = kernel.subgroup.reduce<addf> %pa : f32
      scf.if %first {{
        view.store %sum, %pv[%wave, %cb8] : f32, view<{W}x{PER}xf32>
      }}
    }}
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %mine = index.cmp ult, %item, %cper : index
  %fold = scalar.andi %mine, %live : i1
  scf.if %fold {{
    %me = index.assume %item [range(%item, 0, {PER - 1})] : index
    %total = scf.for %ww = [%c0 to %cW step %c1](%acc = %zero_f : f32) -> (f32) {{
      %bw = index.assume %ww [range(%ww, 0, {W - 1})] : index
      %p = view.load %pv[%bw, %me] : view<{W}x{PER}xf32> -> f32
      %nx = scalar.addf %acc, %p : f32
      scf.yield %nx : f32
    }}
    view.store %total, %sv[%row, %cg, %me] : f32, view<[%rows]x{CAND // PER}x{PER}xf32>
  }}
  kernel.return
}}
"""


def top_kernel(topk_text):
    """The 16 best candidates, in g_dfl_topk's order (score, then the lower id) with its score transform (taken from its text)."""
    a = topk_text.index("        %lg = scalar.addf %best, %zero_f : f32")
    unary = topk_text[a:topk_text.index("        view.store %win, %iv", a)]
    consts = re.search(r"(?m)^  %lscale = .*$", topk_text).group(0)
    return f"""
// draft.propose.screen: the 16 best of the {CAND} scored candidates (ties: the lower vocabulary id), scores as g_dfl_topk writes them.
kernel.def export("g_scr_top") @g_scr_top(%rows: index) {{
  %c1 = index.constant 1 : index
  %lanes = index.constant {CAND // 2} : index
  kernel.launch.config workgroups(%rows, %c1, %c1) workgroup_size(%lanes, %c1, %c1) : index
}} launch(%rows_arg: index, %tokens_arg: index, %metadata: buffer, %cand: buffer, %score: buffer, %ids: buffer, %scores: buffer) {{
{HEAD}{consts}
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, {CAND // 2 - 1})] : index
{_span()}  %big = scalar.constant 2147483647 : i32
  %ck = index.constant 16 : index
  %cv = buffer.view %cand[%zero] : buffer -> view<[%rows]x2x{CAND // 2}xi32>
  %ev = buffer.view %score[%zero] : buffer -> view<[%rows]x2x{CAND // 2}xf32>
  %iv = buffer.view %ids[%zero] : buffer -> view<[%rows]x16xi32>
  %sv = buffer.view %scores[%zero] : buffer -> view<[%rows]x16xf32>
  %first = index.cmp eq, %lane, %c0 : index
  %i0 = view.load %cv[%row, 0, %lane] : view<[%rows]x2x{CAND // 2}xi32> -> i32
  %i1 = view.load %cv[%row, 1, %lane] : view<[%rows]x2x{CAND // 2}xi32> -> i32
  %e0 = view.load %ev[%row, 0, %lane] : view<[%rows]x2x{CAND // 2}xf32> -> f32
  %e1 = view.load %ev[%row, 1, %lane] : view<[%rows]x2x{CAND // 2}xf32> -> f32
  scf.if %live {{
    %z0, %z1 = scf.for %r = [%c0 to %ck step %c1](%a = %e0 : f32, %b = %e1 : f32) -> (f32, f32) {{
      %rb = index.assume %r [range(%r, 0, 15)] : index
      %gt = scalar.cmpf ogt, %b, %a : f32
      %eq = scalar.cmpf oeq, %b, %a : f32
      %lo = scalar.cmpi slt, %i1, %i0 : i32
      %tie = scalar.andi %eq, %lo : i1
      %take = scalar.ori %gt, %tie : i1
      %bv = scf.select %take, %b, %a : f32
      %bi = scf.select %take, %i1, %i0 : i32
      %best = kernel.workgroup.reduce<maxnumf> %bv : f32
      %is_best = scalar.cmpf oeq, %bv, %best : f32
      %cand_i = scf.select %is_best, %bi, %big : i32
      %win = kernel.workgroup.reduce<minsi> %cand_i : i32
      scf.if %first {{
{unary}        view.store %win, %iv[%row, %rb] : i32, view<[%rows]x16xi32>
        view.store %zu, %sv[%row, %rb] : f32, view<[%rows]x16xf32>
      }}
      %h0 = scalar.cmpi eq, %i0, %win : i32
      %h1 = scalar.cmpi eq, %i1, %win : i32
      %na = scf.select %h0, %neg, %a : f32
      %nb = scf.select %h1, %neg, %b : f32
      scf.yield %na, %nb : f32, f32
    }}
  }}
  kernel.return
}}
"""


def program(g, old):
    """The proposal pass: `old` (the head pass and g_dfl_topk) for GEMM epochs, the screen for matvec epochs."""
    V, H = g["V"], g["H"]
    b, s = tensors(V)
    r = b["shape"][1]
    assert b["shape"][0] == H, (b, H)
    mv = g["mv_name"]

    def launches(fmt, K, n, var, xq, w, wb, y):
        a = f"[{var}, %t]({var}, %t, %zero_i32, {xq}, {w}, {y}) : [index, index](index, index, i32, buffer, view<{wb}xi8>, buffer)"
        k = lambda tg: f"kernel.launch @{mv(fmt, K, False, n, tg, True)}{a}"
        return f"""    scf.if %scr_le4 {{
      {k(4)}
    }} else {{
      scf.if %scr_le8 {{
        {k(8)}
      }} else {{
        {k(16)}
      }}
    }}
"""
    return f"""  // draft.propose.screen (draft/gen_screen.py)
  %scr_c4 = index.constant 4 : index
  %scr_c8 = index.constant 8 : index
  %scr_le4 = index.cmp ule, %t, %scr_c4 : index
  %scr_le8 = index.cmp ule, %t, %scr_c8 : index
  %scr_r = index.constant {r} : index
  %scr_v = index.constant {V} : index
  %scr_zb = index.constant {r * 4} : offset
  %scr_vb = index.constant {V * 4} : offset
  %scr_cb = index.constant {CAND * 4} : offset
  %scr_zs = index.scale %t, %scr_zb : index, offset -> offset
  %scr_vs = index.scale %t, %scr_vb : index, offset -> offset
  %scr_cs = index.scale %row_cap, %scr_cb : index, offset -> offset
  %w_scr_b = command.parameter %w_draft, "screen.basis.weight" : view<{b["bytes"]}xi8>
  %w_scr_h = command.parameter %w_draft, "screen.head.weight" : view<{s["bytes"]}xi8>
  scf.if %mm {{
{old}  }} else {{
    %scr_z = buffer.alloca<global> align(256) %scr_zs : buffer
    %scr_zq = buffer.alloca<global> align(256) %scr_zs : buffer
    %scr_a = buffer.alloca<global> align(256) %scr_vs : buffer
    %scr_ci = buffer.alloca<global> align(256) %scr_cs : buffer
    %scr_ce = buffer.alloca<global> align(256) %scr_cs : buffer
    kernel.launch @g_quant_q8[%t, %nH](%t, %nH, %h, %h16q) : [index, index](index, index, buffer, buffer)
{launches("q8_0", H, r, "%scr_r", "%h16q", "%w_scr_b", b["bytes"], "%scr_z")}    kernel.launch @g_quant_q8[%t, %scr_r](%t, %scr_r, %scr_z, %scr_zq) : [index, index](index, index, buffer, buffer)
{launches("q4_0", r, V, "%scr_v", "%scr_zq", "%w_scr_h", s["bytes"], "%scr_a")}    kernel.launch @g_scr_pick[%row_cap](%row_cap, %t, %rows_meta, %scr_a, %scr_ci) : [index](index, index, buffer, buffer, buffer)
    kernel.launch @g_scr_score[%row_cap](%row_cap, %t, %rows_meta, %h16q, %head, %scr_ci, %scr_ce) : [index](index, index, buffer, buffer, view<{g["hsize"]}xi8>, buffer, buffer)
    kernel.launch @g_scr_top[%row_cap](%row_cap, %t, %rows_meta, %scr_ci, %scr_ce, %cand_ids, %cand_scores) : [index](index, index, buffer, buffer, buffer, buffer, buffer)
  }}
"""


def kernels(g, topk_text):
    V, H, fmt = g["V"], g["H"], g["head_fmt"]
    assert fmt == "q4_k", "PROPOSE_SCREEN: a Q4_K head"
    return pick_kernel(V) + score_kernel(V, H, fmt, H // 256 * 144, 144, None) + top_kernel(topk_text)
