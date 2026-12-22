"""Mid-size Q4_K WMMA GEMM for 9-32 token epochs (choice decode.gemm.mid): one weight read serves the whole epoch.

The 64-row kernel of gen_gemm.gemm() pads such an epoch to 64 rows and stages dequantized weights through LDS; the int8 matvec
(gen_llm.mv) runs one dot4 chain per token. Here the wave is the tile: M (16 | 32) rows x C columns of each weight (gate and up
together for swiglu). Every lane dequantizes its own weight row straight into the rhs fragments, no LDS and no barrier in the loop.
KS waves of a workgroup split K by superblocks and sum their tiles through LDS, so that short outputs (N = 6656) still fill the GPU.
Loop = one 256-value superblock (four 32-byte pages, unrolled); the 8 scales and minima of a superblock decode at once (SWAR).

The weights have to be read ONCE: a wave consumes 32 of a superblock's 144 bytes per page of every row it owns, so with many resident
waves the L2 evicts half-used lines and reads them again (gate/up at 7 waves per SIMD: R9700 458 us, Strix Halo 2-4 ms, against 238 and
642 us for the stream). Two remedies: OCC caps the workgroups per WGP through the LDS size (enough with the R9700's 8 MB L2, with the next
page's codes and the next XA activation loads in flight), and PS keeps the whole next superblock in registers (Strix Halo, 2 MB L2).
gfx11 fragments need both wave halves to hold the same row: with PS each half loads its 16 bytes per page and swaps with the other.

Same launch signature as gen_gemm.gemm() (rows >= M: the epoch's rows padded to 64; rows past M are neither read nor written).
Same dequantized f16 weights and f32 accumulation as the 64-row kernel; only the order of the K sum differs."""
import os
import re

import gen_gemm as G
import gen_head_mid as HD

V8 = "vector<8xf32>"


def _loop_q4k(A, J, MF, ws, twelve, PS, XA, chunks, woff, xoff, RW, XV, W, V, fr, rawt, xt):
    """The K loop of a Q4_K kernel, one superblock per step. Returns the accumulator names (%f<name> after the loop)."""
    # ---- loads: tag names the values, sb the superblock index value
    def load_hdr(tag, sb, ind):
        A(f"{ind}%{tag}_off = index.scale {sb}, %block_bytes : index, offset -> offset")
        for wi, c in J:
            A(f'''{ind}%{tag}_h{wi}{c}_o = index.add %wo{c}, %{tag}_off : offset
{ind}%{tag}_h{wi}{c}_v = buffer.view %{ws[wi]}[%{tag}_h{wi}{c}_o] : buffer -> view<4xi32>
{ind}%{tag}_h{wi}{c} = vector.load %{tag}_h{wi}{c}_v[0] : view<4xi32> -> vector<4xi32>''')

    def load_page(tag, sb, p, ind):
        """code load p of superblock sb: %{tag}_r<w><c>"""
        A(f'''{ind}%{tag}_o0 = index.scale {sb}, %block_bytes : index, offset -> offset
{ind}%{tag}_o1 = index.add %{tag}_o0, %pg{p} : offset
{ind}%{tag}_o2 = index.add %{tag}_o1, %half_off : offset''')
        for wi, c in J:
            A(f'''{ind}%{tag}_r{wi}{c}_o = index.add %wo{c}, %{tag}_o2 : offset
{ind}%{tag}_r{wi}{c}_v = buffer.view %{ws[wi]}[%{tag}_r{wi}{c}_o] : buffer -> view<{RW}xi32>
{ind}%{tag}_r{wi}{c} = vector.load %{tag}_r{wi}{c}_v[0] : view<{RW}xi32> -> {rawt}''')

    def load_sb(tag, sb, ind):   # PS: header and the four pages, in address order
        load_hdr(tag, sb, ind)
        for p in range(4):
            load_page(f"{tag}_{p}", sb, p, ind)

    def load_x(tag, sb, j, ind):
        """activation load j of superblock sb: %{tag}_x<m>"""
        A(f'''{ind}%{tag}_k0 = index.mul {sb}, %c256 : index
{ind}%{tag}_k1 = index.add %{tag}_k0, %gk{j} : index
{ind}%{tag}_k2 = index.add %{tag}_k1, %half_k : index
{ind}%{tag}_k = index.assume %{tag}_k2 [lt(%{tag}_k2, %k_lim)] : index''')
        for m in range(MF):
            A(f"{ind}%{tag}_x{m} = vector.load %x_view[%xr{m}, %{tag}_k] : view<[%rows]x[%k]xf16> -> {xt}")

    nws, nxs = len(woff), len(xoff)
    # carried: (name in the loop, type, prologue value, next iteration's value)
    carry = [(f"%c_h{wi}{c}", "vector<4xi32>", f"%pre_h{wi}{c}", f"%nx_h{wi}{c}") for wi, c in J]
    for p in range(4 if PS else 1):
        q = f"_{p}" if PS else ""
        carry += [(f"%c{q}_r{wi}{c}", rawt, f"%pre{q}_r{wi}{c}", f"%nx{q}_r{wi}{c}") for wi, c in J]
    carry += [(f"%cx{i}_x{m}", xt, f"%prx{i}_x{m}", f"%nxx{i}_x{m}") for i in range(XA) for m in range(MF)]
    accs = [f"{wi}{c}_{m}" for wi, c in J for m in range(MF)]
    if PS:
        load_sb("pre", "%sb0", "  ")
    else:
        load_hdr("pre", "%sb0", "  ")
        load_page("pre", "%sb0", 0, "  ")
    for i in range(XA):
        load_x(f"prx{i}", "%sb0", i, "  ")
    args = ", ".join([f"%a{a} = %init : {V8}" for a in accs] + [f"{n} = {p} : {t}" for n, t, p, _ in carry])
    tys = ", ".join([V8] * len(accs) + [t for _, t, _, _ in carry])
    A(f'''  {", ".join([f"%f{a}" for a in accs] + [f"%drop_{n[1:]}" for n, _, _, _ in carry])} = scf.for %sb = [%sb0 to %sb1 step %c1]({args}) -> ({tys}) {{
    %sbn_a = index.add %sb, %c1 : index
    %sbn_b = index.min %sbn_a, %sb_last : index
    %sbn = index.assume %sbn_b [lt(%sbn_b, %blocks)] : index
    %sbc = index.assume %sb [lt(%sb, %blocks)] : index''')
    I = "    "
    cur = {a: f"%a{a}" for a in accs}
    # scales and minima of the superblock: get_scale_min_k4, four groups per word
    for wi, c in J:
        t = f"{wi}{c}"
        A(f'''{I}%d{t}_w0 = vector.extract %c_h{t}[0] : vector<4xi32> -> i32
{I}%d{t}_w1 = vector.extract %c_h{t}[1] : vector<4xi32> -> i32
{I}%d{t}_w2 = vector.extract %c_h{t}[2] : vector<4xi32> -> i32
{I}%d{t}_w3 = vector.extract %c_h{t}[3] : vector<4xi32> -> i32
{I}%d{t}_s0 = scalar.andi %d{t}_w1, %m3f : i32
{I}%d{t}_n0 = scalar.andi %d{t}_w2, %m3f : i32
{I}%d{t}_s1a = scalar.andi %d{t}_w3, %m0f : i32
{I}%d{t}_s1b = scalar.shrui %d{t}_w1, %i2 : i32
{I}%d{t}_s1c = scalar.andi %d{t}_s1b, %m30 : i32
{I}%d{t}_s1 = scalar.ori %d{t}_s1a, %d{t}_s1c : i32
{I}%d{t}_n1a = scalar.shrui %d{t}_w3, %i4 : i32
{I}%d{t}_n1b = scalar.andi %d{t}_n1a, %m0f : i32
{I}%d{t}_n1c = scalar.shrui %d{t}_w2, %i2 : i32
{I}%d{t}_n1d = scalar.andi %d{t}_n1c, %m30 : i32
{I}%d{t}_n1 = scalar.ori %d{t}_n1b, %d{t}_n1d : i32
{I}%d{t}_dv = vector.from_elements %d{t}_w0 : vector<1xi32>
{I}%d{t}_dh = vector.bitcast %d{t}_dv : vector<1xi32> to vector<2xf16>
{I}%d{t}_d = vector.extract %d{t}_dh[0] : vector<2xf16> -> f16
{I}%d{t}_mp = vector.extract %d{t}_dh[1] : vector<2xf16> -> f16
{I}%d{t}_m = scalar.negf %d{t}_mp : f16
{I}%d{t}_sv = vector.from_elements %d{t}_s0, %d{t}_s1 : vector<2xi32>
{I}%d{t}_nv = vector.from_elements %d{t}_n0, %d{t}_n1 : vector<2xi32>
{I}%d{t}_sb = vector.bitcast %d{t}_sv : vector<2xi32> to vector<8xi8>
{I}%d{t}_nb = vector.bitcast %d{t}_nv : vector<2xi32> to vector<8xi8>
{I}%d{t}_sf = vector.uitofp %d{t}_sb : vector<8xi8> to vector<8xf16>
{I}%d{t}_nf = vector.uitofp %d{t}_nb : vector<8xi8> to vector<8xf16>
{I}%d{t}_ds = vector.splat %d{t}_d : vector<8xf16>
{I}%d{t}_ms = vector.splat %d{t}_m : vector<8xf16>
{I}%d{t}_S = vector.mulf %d{t}_sf, %d{t}_ds : vector<8xf16>
{I}%d{t}_N = vector.mulf %d{t}_nf, %d{t}_ms : vector<8xf16>''')
    if PS:
        load_sb("nx", "%sbn", I)
    lw = lx = -1
    for ci, (wst, wo, xst, xo, j) in enumerate(chunks):
        if wst != lw and PS and not twelve:   # both wave halves need both halves of the page
            for wi, c in J:
                t = f"{wi}{c}"
                for b in range(4):
                    A(f"""{I}%e{wst}{t}_{b} = vector.extract %c_{wst}_r{t}[{b}] : {rawt} -> i32
{I}%x{wst}{t}_{b}, %xu{wst}{t}_{b} = kernel.subgroup.shuffle<xor> %e{wst}{t}_{b}, %x16_i, %x32_i : i32, i32, i32""")
                A(f"""{I}%o{wst}{t} = vector.from_elements {", ".join(f"%x{wst}{t}_{b}" for b in range(4))} : {rawt}
{I}%u{wst}{t}_0 = scf.select %is_lo, %c_{wst}_r{t}, %o{wst}{t} : {rawt}
{I}%u{wst}{t}_1 = scf.select %is_lo, %o{wst}{t}, %c_{wst}_r{t} : {rawt}""")
        if PS:
            lw = wst
        if wst != lw:   # a new code load is in use: issue the next one
            lw = wst
            last = wst == nws - 1
            load_page("nx" if last else f"p{wst + 1}", "%sbn" if last else "%sbc", (wst + 1) % nws, I)
            if last:
                load_hdr("nx", "%sbn", I)
        if xst != lx:
            lx = xst
            nxt = xst + XA
            load_x(f"nxx{nxt - nxs}" if nxt >= nxs else f"g{nxt}", "%sbn" if nxt >= nxs else "%sbc", nxt % nxs, I)
        ct, xc = f"c_{wst}" if PS else "c" if wst == 0 else f"p{wst}", f"cx{xst}" if xst < XA else f"g{xst}"
        for m in range(MF):
            A(f'''{I}%l{ci}_{m}_v = vector.slice %{xc}_x{m}[{xo if wo is not None else 0}] : {xt} -> {fr}
{I}%l{ci}_{m} = vector.fragment<lhs> %l{ci}_{m}_v shape [%c16, %c16] : {fr}''')
        for wi, c in J:
            t, q = f"{wi}{c}", f"%q{ci}_{wi}{c}"
            A(f'''{I}{q}_se = vector.extract %d{t}_S[{j}] : vector<8xf16> -> f16
{I}{q}_ne = vector.extract %d{t}_N[{j}] : vector<8xf16> -> f16
{I}{q}_sv = vector.splat {q}_se : {fr}
{I}{q}_nv = vector.splat {q}_ne : {fr}
{I}{q}_w = vector.slice {f"%{ct}_r{t}[{wo}]" if wo is not None else f"%u{wst}{t}_{xo}[0]"} : {rawt} -> vector<{W}xi32>''')
            src = f"{q}_w"
            if j % 2:
                A(f"{I}{q}_h = vector.shrui {q}_w, %four_w : vector<{W}xi32>")
                src = f"{q}_h"
            A(f'''{I}{q}_k = vector.andi {src}, %nibble_mask : vector<{W}xi32>
{I}{q}_b = vector.bitcast {q}_k : vector<{W}xi32> to vector<{V}xi8>
{I}{q}_c = vector.uitofp {q}_b : vector<{V}xi8> to {fr}
{I}{q}_f = vector.fmaf {q}_c, {q}_sv, {q}_nv : {fr}
{I}{q}_r = vector.fragment<rhs> {q}_f shape [%c16, %c16] : {fr}''')
            for m in range(MF):
                a, nm = f"{t}_{m}", f"%m{ci}_{t}_{m}"
                A(f"{I}{nm} = vector.mma %l{ci}_{m}, {q}_r, {cur[a]} : {fr}, {fr}, {V8}")
                cur[a] = nm
    A(f"{I}scf.yield " + ", ".join([cur[a] for a in accs] + [n for _, _, _, n in carry]) + f" : {tys}\n  }}")
    return accs


def _loop_q8(A, J, MF, ws, twelve):
    """The K loop of a Q8_0 kernel: two 34-byte blocks (64 values) per step, the next step's weights and activations in flight. gfx12: each wave
    half holds 16 of a block's 32 values, two fragments of 8; gfx11: both halves hold all 32, two fragments of 16."""
    accs = [f"{wi}{c}_{m}" for wi, c in J for m in range(MF)]
    V, loads = (8, 1) if twelve else (16, 2)      # values per fragment; 16-value loads per block and lane
    fr, I = f"vector<{V}xf16>", "    "

    def load(tag, sb, ind):
        A(f"{ind}%{tag}_o = index.scale {sb}, %block_bytes : index, offset -> offset\n{ind}%{tag}_k0 = index.mul {sb}, %c256 : index")
        for b in range(2):
            A(f"{ind}%{tag}_bc{b} = index.constant {34 * b} : offset")
            for wi, c in J:
                t = f"{tag}_{wi}{c}_{b}"
                A(f"""{ind}%{t}_so0 = index.add %wo{c}, %{tag}_o : offset
{ind}%{t}_so = index.add %{t}_so0, %{tag}_bc{b} : offset
{ind}%{t}_sv = buffer.view %{ws[wi]}[%{t}_so] : buffer -> view<1xf16>
{ind}%{t}_s = view.load %{t}_sv[0] : view<1xf16> -> f16""")
                for u in range(loads):
                    A(f"""{ind}%{t}_c{u}_k = index.constant {2 + 16 * u} : offset
{ind}%{t}_c{u}_o0 = index.add %{t}_so, %{t}_c{u}_k : offset
{ind}%{t}_c{u}_o = index.add %{t}_c{u}_o0, %q8_half : offset
{ind}%{t}_c{u}_v = buffer.view %{ws[wi]}[%{t}_c{u}_o] : buffer -> view<16xi8>
{ind}%{t}_c{u} = vector.load %{t}_c{u}_v[0] : view<16xi8> -> vector<16xi8>""")
            for u in range(loads):
                A(f"""{ind}%{tag}_{b}{u}_kc = index.constant {32 * b + 16 * u} : index
{ind}%{tag}_{b}{u}_k1 = index.add %{tag}_k0, %{tag}_{b}{u}_kc : index
{ind}%{tag}_{b}{u}_k2 = index.add %{tag}_{b}{u}_k1, %q8_half_k : index
{ind}%{tag}_{b}{u}_k = index.assume %{tag}_{b}{u}_k2 [lt(%{tag}_{b}{u}_k2, %k_lim)] : index""")
                for m in range(MF):
                    A(f"{ind}%{tag}_{b}{u}_x{m} = vector.load %x_view[%xr{m}, %{tag}_{b}{u}_k] : view<[%rows]x[%k]xf16> -> vector<16xf16>")

    names = [(f"{wi}{c}_{b}_s", "f16") for b in range(2) for wi, c in J] + \
            [(f"{wi}{c}_{b}_c{u}", "vector<16xi8>") for b in range(2) for wi, c in J for u in range(loads)] + \
            [(f"{b}{u}_x{m}", "vector<16xf16>") for b in range(2) for u in range(loads) for m in range(MF)]
    A("  %q8_lane16 = index.constant 16 : offset")
    A("  %q8_half = index.scale %lane_half, %q8_lane16 : index, offset -> offset\n  %q8_half_k = index.mul %lane_half, %c16 : index" if twelve else
      "  %q8_half = index.constant 0 : offset\n  %q8_half_k = index.constant 0 : index")
    load("pre", "%sb0", "  ")
    args = ", ".join([f"%a{a} = %init : {V8}" for a in accs] + [f"%c_{n} = %pre_{n} : {t}" for n, t in names])
    tys = ", ".join([V8] * len(accs) + [t for _, t in names])
    A(f"""  {", ".join([f"%f{a}" for a in accs] + [f"%drop_{n}" for n, _ in names])} = scf.for %sb = [%sb0 to %sb1 step %c1]({args}) -> ({tys}) {{
    %sbn_a = index.add %sb, %c1 : index
    %sbn_b = index.min %sbn_a, %sb_last : index
    %sbn = index.assume %sbn_b [lt(%sbn_b, %blocks)] : index""")
    load("nx", "%sbn", I)
    cur = {a: f"%a{a}" for a in accs}
    for b in range(2):
        for wi, c in J:
            A(f"{I}%d{wi}{c}_{b} = vector.splat %c_{wi}{c}_{b}_s : vector<16xf16>")
            for u in range(loads):
                A(f"""{I}%g{wi}{c}_{b}{u} = vector.sitofp %c_{wi}{c}_{b}_c{u} : vector<16xi8> to vector<16xf16>
{I}%h{wi}{c}_{b}{u} = vector.mulf %g{wi}{c}_{b}{u}, %d{wi}{c}_{b} : vector<16xf16>""")
        for g in range(2):   # two fragments per block: halves of one load (gfx12), or one load each (gfx11)
            u, at = (0, 8 * g) if twelve else (g, 0)
            for m in range(MF):
                A(f"""{I}%l{b}{g}_{m}_v = vector.slice %c_{b}{u}_x{m}[{at}] : vector<16xf16> -> {fr}
{I}%l{b}{g}_{m} = vector.fragment<lhs> %l{b}{g}_{m}_v shape [%c16, %c16] : {fr}""")
            for wi, c in J:
                q = f"%r{b}{g}_{wi}{c}"
                A(f"""{I}{q}_v = vector.slice %h{wi}{c}_{b}{u}[{at}] : vector<16xf16> -> {fr}
{I}{q} = vector.fragment<rhs> {q}_v shape [%c16, %c16] : {fr}""")
                for m in range(MF):
                    a = f"{wi}{c}_{m}"
                    A(f"{I}%m{b}{g}_{a} = vector.mma %l{b}{g}_{m}, {q}, {cur[a]} : {fr}, {fr}, {V8}")
                    cur[a] = f"%m{b}{g}_{a}"
    A(f"{I}scf.yield " + ", ".join([cur[a] for a in accs] + [f"%nx_{n}" for n, _ in names]) + f" : {tys}\n  }}")
    return accs


def gemm_mid(mode, M, gfx, C=32, NW=1, KS=2, name=None, OCC=0, YS=None, PS=False, XA=1, F16O=False, fmt="q4_k"):
    sw = mode == "swiglu"
    twelve = gfx == "gfx12"
    W, V = (2, 8) if twelve else (4, 16)          # words / values of one fragment per lane
    RW, XV = 4, 16                                # words / activation values of one 16-byte / 32-byte lane load
    # MMA order of a superblock: (code load, its first word, activation load, its first value, 32-value group), and where the loads start
    if twelve:   # a load feeds two fragments of the lane's wave half
        chunks = [(p, 2 * u, 2 * p + g, 8 * u, 2 * p + g) for p in range(4) for g in range(2) for u in range(2)]
        woff, xoff = [16 + 32 * p for p in range(4)], [32 * j for j in range(8)]
    else:
        chunks = [(2 * p + u, 0, 4 * p + 2 * u + g, 0, 2 * p + g) for p in range(4) for u in range(2) for g in range(2)]
        woff, xoff = [16 + 16 * h for h in range(8)], [64 * p + 32 * g + 16 * u for p in range(4) for u in range(2) for g in range(2)]
    if PS:   # the whole next superblock in flight: every lane loads its wave half's 16 bytes of each of the four pages
        woff = [16 + 32 * p for p in range(4)]
        if not twelve:
            chunks = [(p, None, 4 * p + 2 * u + g, u, 2 * p + g) for p in range(4) for u in range(2) for g in range(2)]
    q8 = fmt == "q8_0"                            # raw GGUF blocks: f16 scale + 32 codes; a loop step takes 64 values (two blocks)
    BV, BB = (64, 68) if q8 else (256, 144)       # values and bytes per loop step
    nw = 2 if sw else 1
    CF, MF = C // 16, M // 16                     # column fragments per weight, row fragments
    J = [(wi, c) for wi in range(nw) for c in range(CF)]
    TW = C * NW
    NT = 32 * NW * KS
    name = name or f"{G.PREFIX}_mid_{fmt}_{mode}_m{M}"
    ws = ["w", "w2"][:nw]
    fr = f"vector<{V}xf16>"
    rawt, xt = f"vector<{RW}xi32>", f"vector<{XV}xf16>"
    tgt = "target(@rdna4) " if twelve else ""
    L = []
    A = L.append
    A(f'''kernel.def {tgt}export("{name}") @{name}(%rows: index, %n: index) {{
  %c1 = index.constant 1 : index
  %ctw = index.constant {TW} : index
  %cnt = index.constant {NT} : index
  %out_tiles = index.div %n, %ctw : index
  kernel.launch.config workgroups(%out_tiles, %c1, %c1) workgroup_size(%cnt, %c1, %c1) : index
}} launch(%rows_arg: index, %k_arg: index, %n_arg: index, %x: buffer, %scales: buffer, {", ".join(f"%{w}: buffer" for w in ws)}, %y: buffer{", %scales_out: buffer" if F16O else ""}) {{
  %rows = index.assume %rows_arg [range(%rows_arg, {M}, 8192), multiple_of(%rows_arg, 16)] : index
  %k = index.assume %k_arg [range(%k_arg, {BV * KS}, 65536), multiple_of(%k_arg, {BV})] : index
  %n = index.assume %n_arg [range(%n_arg, {TW}, 262144), multiple_of(%n_arg, {TW})] : index
  %origin = index.constant 0 : offset
  %sixteen = index.constant 16 : offset
  %block_bytes = index.constant {BB} : offset
  %half_bytes = index.constant 16 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c16 = index.constant 16 : index
  %ctw = index.constant {TW} : index
  %cnw = index.constant {NW} : index
  %cks = index.constant {KS} : index
  %cC = index.constant {C} : index
  %c256 = index.constant {BV} : index
  %nibble_mask = vector.splati 252645135 : vector<{W}xi32>
  %four_w = vector.splati 4 : vector<{W}xi32>
  %m3f = scalar.constant 1061109567 : i32
  %m0f = scalar.constant 252645135 : i32
  %m30 = scalar.constant 808464432 : i32
  %i2 = scalar.constant 2 : i32
  %i4 = scalar.constant 4 : i32
  %zero8 = vector.splatf 0.0 : {V8}
  %init = vector.fragment<init> %zero8 shape [%c16, %c16] : {V8}
  %out_tile_count = index.div %n, %ctw : index
  %out_group_id = kernel.workgroup.id<x> : index
  %out_group = index.assume %out_group_id [lt(%out_group_id, %out_tile_count)] : index
  %sg_id = kernel.subgroup.id : index
  %sg = index.assume %sg_id [range(%sg_id, 0, {NW * KS - 1})] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %lane_row = index.rem %lane, %c16 : index
  %lane_half = index.div %lane, %c16 : index
  %wn_v = index.rem %sg, %cnw : index
  %wn = index.assume %wn_v [range(%wn_v, 0, {NW - 1})] : index
  %ks_v = index.div %sg, %cnw : index
  %ks = index.assume %ks_v [range(%ks_v, 0, {KS - 1})] : index
  %ks_p1 = index.add %ks, %c1 : index
  %blocks = index.div %k, %c256 : index
  %row_bytes = index.scale %blocks, %block_bytes : index, offset -> offset
  // superblocks [sb0, sb1) of this wave's K slice
  %sb0_a = index.mul %ks, %blocks : index
  %sb0_b = index.div %sb0_a, %cks : index
  %sb0 = index.assume %sb0_b [lt(%sb0_b, %blocks)] : index
  %sb1_a = index.mul %ks_p1, %blocks : index
  %sb1 = index.div %sb1_a, %cks : index
  %sb_last = index.sub %sb1, %c1 : index
  %xv_less = index.constant {XV - 1} : index
  %k_lim = index.sub %k, %xv_less : index
  %out_origin = index.mul %out_group, %ctw : index
  %wave_out = index.mul %wn, %cC : index
  %col_base = index.add %out_origin, %wave_out : index
  %ystr = {f'index.constant {YS}' if YS else 'index.add %n, %c0'} : index
  %x_view = buffer.view %x[%origin] : buffer -> view<[%rows]x[%k]xf16>
  %s_view = buffer.view %scales[%origin] : buffer -> view<[%rows]x2xf32>''')
    if PS and not twelve:
        A("  %half_off = index.scale %lane_half, %half_bytes : index, offset -> offset\n  %half_k = index.constant 0 : index\n"
          "  %x16_i = scalar.constant 16 : i32\n  %x32_i = scalar.constant 32 : i32\n  %is_lo = index.cmp eq, %lane_half, %c0 : index")
    elif twelve:
        A("  %half_off = index.scale %lane_half, %half_bytes : index, offset -> offset\n  %half_k = index.mul %lane_half, %c16 : index")
    else:
        A("  %half_off = index.constant 0 : offset\n  %half_k = index.constant 0 : index")
    for c in range(CF):
        A(f'''  %cf{c} = index.constant {16 * c} : index
  %wr{c}_a = index.add %col_base, %cf{c} : index
  %wr{c}_b = index.add %wr{c}_a, %lane_row : index
  %wr{c} = index.assume %wr{c}_b [lt(%wr{c}_b, %n)] : index
  %wo{c} = index.scale %wr{c}, %row_bytes : index, offset -> offset''')
    for m in range(MF):
        A(f'''  %mf{m} = index.constant {16 * m} : index
  %xr{m}_a = index.add %mf{m}, %lane_row : index
  %xr{m} = index.assume %xr{m}_a [range(%xr{m}_a, 0, {M - 1}), lt(%xr{m}_a, %rows)] : index''')
    for i, v in enumerate(woff):
        A(f"  %pg{i} = index.constant {v} : offset")
    for i, v in enumerate(xoff):
        A(f"  %gk{i} = index.constant {v} : index")

    if q8:
        accs = _loop_q8(A, J, MF, ws, twelve)
    else:
        accs = _loop_q4k(A, J, MF, ws, twelve, PS, XA, chunks, woff, xoff, RW, XV, W, V, fr, rawt, xt)

    yt = "f16" if F16O else "f32"
    # ---- K-slice sum through LDS, row scale, output
    na = len(accs)
    red = max(1, KS - 1) * NW * na * 1024
    if OCC:   # LDS sized so that at most OCC workgroups share a WGP (128 KB): see the module docstring, "Occupancy"
        red = max(red, min(65536, 131072 // OCC) // 1024 * 1024 - 1024 - M * 64)
    A(f'''  %red_bytes = index.constant {red} : offset
  %red = buffer.alloca<workgroup> align(16) %red_bytes : buffer
  %red_view = buffer.view %red[%origin] : buffer -> view<{max(1, KS - 1)}x{NW}x{na}x32x8xf32>
  %inv_bytes = index.constant {M * 64} : offset
  %inv_tile = buffer.alloca<workgroup> align(16) %inv_bytes : buffer
  %inv_view = buffer.view %inv_tile[%origin] : buffer -> view<{M}x16xf32>
  %ks_zero = index.cmp eq, %ks, %c0 : index
  %ks_pos = index.cmp ne, %ks, %c0 : index
  %wid0 = kernel.workitem.id<x> : index
  %wid = index.assume %wid0 [range(%wid0, 0, {NT - 1})] : index
  %cM = index.constant {M} : index
  %writer = index.cmp ult, %wid, %cM : index
  scf.if %writer {{
    %ir = index.assume %wid [range(%wid, 0, {M - 1}), lt(%wid, %rows)] : index
    %inverse = view.load %s_view[%ir, %c1] : view<[%rows]x2xf32> -> f32
    %inverse16 = vector.splat %inverse : vector<16xf32>
    vector.store %inverse16, %inv_view[%ir, %c0] : vector<16xf32>, view<{M}x16xf32>
  }}''')
    if F16O:   # the f16 result needs no row scale: its consumer reads (1, 1) for a live row (input scale != 0), (0, 0) for a dead one
        A(f'''  %so_n0 = index.cmp eq, %out_group, %c0 : index
  %so_act = scalar.andi %so_n0, %writer : i1
  scf.if %so_act {{
    %so_r = index.assume %wid [range(%wid, 0, {M - 1}), lt(%wid, %rows)] : index
    %so_none = scalar.constant 0.0 : f32
    %so_one = scalar.constant 1.0 : f32
    %so_in = view.load %s_view[%so_r, %c0] : view<[%rows]x2xf32> -> f32
    %so_live = scalar.cmpf one, %so_in, %so_none : f32
    %so_val = scf.select %so_live, %so_one, %so_none : f32
    %so_view = buffer.view %scales_out[%origin] : buffer -> view<[%rows]x2xf32>
    view.store %so_val, %so_view[%so_r, %c0] : f32, view<[%rows]x2xf32>
    view.store %so_val, %so_view[%so_r, %c1] : f32, view<[%rows]x2xf32>
  }}''')
    for i in range(na):
        A(f"  %ai{i} = index.constant {i} : index")
    if KS > 1:
        A(f'''  scf.if %ks_pos {{
    %ks_m1 = index.sub %ks, %c1 : index
    %ks_s = index.assume %ks_m1 [range(%ks_m1, 0, {KS - 2})] : index''')
        for i, a in enumerate(accs):
            A(f"    vector.store %f{a}, %red_view[%ks_s, %wn, %ai{i}, %lane, %c0] : {V8}, view<{KS - 1}x{NW}x{na}x32x8xf32>")
        A("  }")
    A(f'''  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  scf.if %ks_zero {{
    %y_layout = encoding.layout.strided [%ystr, %c1] : encoding<layout>
    %four = index.constant {2 if F16O else 4} : offset
    %tile_offset = index.scale %out_origin, %four : index, offset -> offset
    %y_view = buffer.view %y[%tile_offset] : buffer -> view<{M}x{TW}x{yt}, %y_layout>''')
    for m in range(MF):
        A(f"    %inv{m} = vector.fragment.load<result> %inv_view[%mf{m}, %c0] shape [%c16, %c16] : view<{M}x16xf32> -> {V8}")
    for s in range(KS - 1):
        A(f"    %rs{s} = index.constant {s} : index")
    for i, a in enumerate(accs):
        v = f"%f{a}"
        for s in range(KS - 1):
            A(f"    %rd{a}_{s} = vector.load %red_view[%rs{s}, %wn, %ai{i}, %lane, %c0] : view<{KS - 1}x{NW}x{na}x32x8xf32> -> {V8}\n"
              f"    %su{a}_{s} = vector.addf {v}, %rd{a}_{s} : {V8}")
            v = f"%su{a}_{s}"
        A(f"    %o{a} = vector.mulf {v}, %inv{a[-1]} : {V8}")
    A(f"    %wob = index.assume %wave_out [range(%wave_out, 0, {TW - C})] : index")
    for c in range(CF):
        A(f"    %oc{c} = index.add %wob, %cf{c} : index")
        for m in range(MF):
            v = f"%o0{c}_{m}"
            if sw:
                A(f"    %sg{c}_{m} = vector.siluf<afn> %o0{c}_{m} : {V8}\n    %act{c}_{m} = vector.mulf %sg{c}_{m}, %o1{c}_{m} : {V8}")
                v = f"%act{c}_{m}"
            A(f"    vector.fragment.store<result> {v}, %y_view[%mf{m}, %oc{c}] shape [%c16, %c16] : {V8}, view<{M}x{TW}x{yt}, %y_layout>")
    A("  }\n  kernel.return\n}\n")
    return "\n".join(L)


def cat(text, widths):
    """A store kernel over several projections of the same activations in one launch (q, gate, k, v): the arguments after %y are %w2, %y2, ...;
    output tile column c belongs to the projection whose cumulative width range holds it, chosen once per workgroup. Same tile arithmetic."""
    assert len(widths) >= 2 and "_store_" in text
    ends = [sum(widths[:j + 1]) for j in range(len(widths))]
    extra = "".join(f", %w{j}: buffer, %y{j}: buffer" for j in range(2, len(widths) + 1))
    body = ["  %cat_oo = index.mul %out_group, %ctw : index\n  %cat_s0 = index.constant 0 : index\n",
            f"  %cat_l0 = index.constant {widths[0]} : index\n"]
    s, l, w, y = "%cat_s0", "%cat_l0", "%w", "%y"
    for j in range(1, len(widths)):
        body.append(f"  %cat_c{j} = index.constant {ends[j - 1]} : index\n  %cat_d{j} = index.constant {widths[j]} : index\n"
                    f"  %cat_b{j} = index.cmp uge, %cat_oo, %cat_c{j} : index\n"
                    f"  %cat_s{j} = scf.select %cat_b{j}, %cat_c{j}, {s} : index\n  %cat_l{j} = scf.select %cat_b{j}, %cat_d{j}, {l} : index\n"
                    f"  %cat_w{j} = scf.select %cat_b{j}, %w{j + 1}, {w} : buffer\n  %cat_y{j} = scf.select %cat_b{j}, %y{j + 1}, {y} : buffer\n")
        s, l, w, y = (f"%cat_{v}{j}" for v in "slwy")
    body.append(f"  %cat_o = index.sub %cat_oo, {s} : index\n"
                f"  %out_origin = index.assume %cat_o [range(%cat_o, 0, {max(widths) - 1})] : index\n"
                f"  %cat_n = index.assume {l} [range({l}, {min(widths)}, {max(widths)})] : index\n")
    for a, b, one in ((", %w: buffer, %y: buffer) {", ", %w: buffer, %y: buffer" + extra + ") {", True),
                      ("  %out_origin = index.mul %out_group, %ctw : index\n", "".join(body), True),
                      ("_b, %n)] : index\n", "_b, %cat_n)] : index\n", False),
                      ("  %ystr = index.add %n, %c0 : index\n", "  %ystr = index.add %cat_n, %c0 : index\n", True),
                      (" = buffer.view %y[", f" = buffer.view {y}[", True), (" = buffer.view %w[", f" = buffer.view {w}[", False)):
        assert text.count(a) == 1 or not one and a in text, a
        text = text.replace(a, b)
    return text


def enabled():
    """GEMM_MID=1 (choice decode.gemm.mid): the padded 64-row Q4_K GEMM launches of the verify / proposal / catch-up programs take the
    16- or 32-row kernel when the epoch has at most that many tokens."""
    return os.environ.get("GEMM_MID", "0").strip().lower() not in ("", "0", "false", "no", "off")


def shape(mode, K, N, M, gfx, m=1):
    """gemm_mid() arguments of a launch of m projections, from kernel sweeps on cold weights (us per launch at 16 / 32 rows, R9700): gate + up
    6656 x 19968 267 / 301 (uncapped 490 / 344; 8-row int8 matvec 250, one weight read 238); down 19968 x 6656 133 / 159 (read 120); output
    4096 x 6656 34 / 43; q 6656 x 4096 33 / 43 (reads 24); q + gate + k + v in one launch 65 / 74 (82 as four, read 53). Strix Halo (2 MB L2: only the whole-superblock prefetch keeps lines from being
    read twice): 768 / 979 (int8 678 at 8 rows, 931 at 16; the 64-row GEMM ~1850; read 642), down 429 / 611 (565, 1820; read 326),
    output 119 / 155, q 118 / 151, q + gate + k + v 199 / 261 (290 as four, read 143)."""
    small = M == 16
    if gfx == "gfx12":
        o = dict(C=32, NW=1)
        if mode == "swiglu" and small:
            o.update(C=16, KS=4, OCC=3)
        elif mode == "swiglu" or N >= 16384:
            o.update(KS=4, OCC=2)
        elif K >= 16384:
            o.update(C=16 if small else 32, KS=8, OCC=2)
        elif m > 1:   # several projections in one launch
            o.update(KS=4, OCC=2)
        elif N > 4096 and small:
            o.update(C=16, KS=8, OCC=2)
        else:
            o.update(KS=6, OCC=3 if N > 4096 or not small else 0)
    elif mode == "swiglu":
        o = dict(C=16, NW=2, KS=2, OCC=3, PS=True)
    elif N >= 16384:
        o = dict(C=32, NW=1, KS=4, OCC=3, PS=True)
    elif (m == 1 or not small) and (K >= 16384 or N > 4096):
        o = dict(C=32, NW=1, KS=8 if K >= 16384 else 6, OCC=3, PS=True)
    else:
        o = dict(C=16, NW=2, KS=6, OCC=2, PS=True)
    while o["KS"] > 1 and K // 256 < 2 * o["KS"]:
        o["KS"] -= 2
    o.update(KS=max(o["KS"], 1), XA=2)
    return o


def shape_q8(K, N, M, gfx):
    """gemm_mid() arguments of a Q8_0 launch."""
    return dict(C=16, NW=1, KS=8 if K >= 1024 else 4, OCC=0)


from gen_gemm_rdna4 import enabled as _rdna4  # noqa: E402
TARGETS = (("gfx11", ""),) + ((("gfx12", "_rdna4"),) if _rdna4() else ())
# a launch of the 64-row kernel, alone or (choice prefill.gemm.f16o_swiglu, f16o_fuse.py) in a dual-group with the row scale of its result
_L = re.compile(r"^(?P<grp>( *)// dual-group: rdna4 [^\n]*\n)?(?P<ind> *)kernel\.launch @g_gemm_q4_k_(?P<mode>store|swiglu)\[%tp, (?P<nv>%\w+)\]"
                r"\(%tp, (?P<kv>%\w+), (?P<nv2>%\w+), (?P<rest>.*)$(?(grp)\n(?P<rs>[^\n]*)\n *// dual-group: end$)", re.M)

F16O = os.environ.get("GEMM_MID_F16O", "0").strip().lower() not in ("", "0", "false", "no", "off")   # choice decode.gemm.mid_f16o
if F16O:   # the row scale of a swiglu result that follows its launch belongs to the match
    _L = re.compile(_L.pattern[:-1] + r"|(?P<rs2>\n(?P=ind)kernel\.launch @g_row_scale_f16\w*\[[^\n]*)?)", re.M)
Q8 = os.environ.get("GEMM_MID_Q8", "0").strip().lower() not in ("", "0", "false", "no", "off")   # choice decode.gemm.mid_q8
_L8 = re.compile(r"^( *)kernel\.launch @g_gemm_q8_0_store\[%tp, (%\w+)\]\(%tp, (%\w+), \2, (.*)$", re.M)
_RS = re.compile(r"kernel\.launch @g_row_scale_f16\w*\[%t\]\(.*, (?P<nv>%\w+), (?P<y>%\w+), (?P<s>%\w+), (?P<y16>%\w+)\) : ")
_ARGS = re.compile(r"(?P<x>%\w+), (?P<s>%\w+), (?P<w>%\w+), (?P<y>%\w+)\) : \[index, index\]\(index, index, index, buffer, buffer, (?P<wt>view<\d+xi8>), buffer\)$")
_BETWEEN = re.compile(r"^\s*(?:\}|\} else \{|scf\.if %\w+ \{|%\w+ = index\.constant \d+ : index|%\w+ = index\.cmp \w+, %t, %\w+ : index|"
                      r"kernel\.launch @g_(?:gemm|mv)_\w+\[.*)?$")
CAT = os.environ.get("GEMM_MID_CAT", "0").strip().lower() not in ("", "0", "false", "no", "off")   # choice decode.gemm.mid_cat


def joinable(prog, p, q):
    """Launch q may run inside p's: same activations, scales and K, and only the leaves of other epoch shapes between them."""
    a, b = _ARGS.match(p.group("rest")), _ARGS.match(q.group("rest"))
    return bool(a and b and p.group("kv") == q.group("kv") and (a.group("x"), a.group("s")) == (b.group("x"), b.group("s"))
                and all(_BETWEEN.match(l) for l in prog[p.end():q.start()].split("\n")))


def fuse(text, H=0, V=0):
    """Route every such launch of every command program and append the kernels (gfx11 kernel + `_rdna4` twin; dual_target.py selects).
    Returns (text, launches)."""
    kernels, n, heads = {}, 0, 0
    parts = re.split(r"(?=^command\.def )", text, flags=re.M)
    for pi, prog in enumerate(parts):
        if not prog.startswith("command.def ") or "%tp = index." not in prog:
            continue
        con = {m.group(1): int(m.group(2)) for m in re.finditer(r"^ *(%\w+) = index\.constant (\d+) : index$", prog, re.M)}

        ms, runs = list(_L.finditer(prog)), {}   # match start -> (leader, its run)
        ok = [m for m in ms if m.group("mode") == "store" and con.get(m.group("nv"), 0) % 32 == 0 and con.get(m.group("nv")) and "\n" not in m.group(0)]
        i = 0
        while CAT and i < len(ok):
            run = [ok[i]]
            while i + len(run) < len(ok) and joinable(prog, run[-1], ok[i + len(run)]):
                run.append(ok[i + len(run)])
            if len(run) > 1:
                runs.update({r.start(): (run[0], run) for r in run})
            i += len(run)

        def sub(m):
            nonlocal n
            ind, mode, nv, kv, nv2, rest, rs = (m.group(k) for k in ("ind", "mode", "nv", "kv", "nv2", "rest", "rs"))
            rs = f"\n{rs}" if rs else ""
            K, N = con.get(kv), con.get(nv)
            if nv != nv2 or not K or not N or K % 256 or N % 32 or K < 512:
                return m.group(0)
            rs2 = (m.group("rs2") or "") if F16O else ""
            f16 = _RS.search(rs or rs2) if F16O and mode == "swiglu" else None
            if f16 and rest.split(") : ")[0].endswith(", " + f16.group("y")) and f16.group("nv") == nv:
                a, t = rest.split(") : ")
                rest = f"{a[:a.rindex(', ')]}, {f16.group('y16')}, {f16.group('s')}) : {t[:-1]}, buffer)"
                rs = ""
            else:
                f16 = None
            n += 1
            lead, run = runs.get(m.start(), (m, [m]))
            i2, i4 = ind + "  ", ind + "    "
            ws = tuple(con[r.group("nv")] for r in run)
            N = sum(ws)
            nm = f"{mode}_cat{len(ws)}" if len(ws) > 1 else mode + "_f16o" * bool(f16)
            for M in (16, 32):
                for gfx, tw in TARGETS:
                    kernels[f"{G.PREFIX}_mid_q4_k_{nm}_m{M}_k{K}_n{N}{tw}"] = (mode, M, gfx, dict(shape(mode, K, N, M, gfx, len(ws)), F16O=bool(f16)), ws)
            pre = (f"{ind}%mid16_{n}_c = index.constant 16 : index\n{ind}%mid32_{n}_c = index.constant 32 : index\n"
                   f"{ind}%mid16_{n} = index.cmp ule, %t, %mid16_{n}_c : index\n{ind}%mid32_{n} = index.cmp ule, %t, %mid32_{n}_c : index\n")
            if lead.start() != m.start():   # its projection ran in the leader's launch
                return f"{pre}{ind}scf.if %mid32_{n} {{\n{ind}}} else {{\n{m.group(0)}\n{ind}}}"
            if len(ws) > 1:
                pre += f"{ind}%midn_{n} = index.constant {N} : index\n"
                nv, args, tys = f"%midn_{n}", "", ""
                for r in run[1:]:
                    a = _ARGS.match(r.group("rest"))
                    args += f", {a.group('w')}, {a.group('y')}"
                    tys += f", {a.group('wt')}, buffer"
                a = _ARGS.match(rest)
                rest = f"{a.group('x')}, {a.group('s')}, {a.group('w')}, {a.group('y')}{args}) : [index, index](index, index, index, buffer, buffer, {a.group('wt')}, buffer{tys})"
            base, tail = f"{G.PREFIX}_mid_q4_k_{nm}", f"_k{K}_n{N}[%tp, {nv}](%tp, {kv}, {nv}, {rest}"
            if rs2 and not f16:   # not its result's row scale: keep it behind every leaf
                rs = rs2.replace("\n", "\n", 1)
            return (f"{pre}{ind}scf.if %mid16_{n} {{\n{i2}kernel.launch @{base}_m16{tail}{rs}\n{ind}}} else {{\n"
                    f"{i2}scf.if %mid32_{n} {{\n{i4}kernel.launch @{base}_m32{tail}{rs}\n{i2}}} else {{\n{m.group(0)}\n{i2}}}\n{ind}}}")
        prog = _L.sub(sub, prog)

        def sub_q8(m):   # choice decode.gemm.mid_q8: a Q8_0 store launch of the 64-row kernel
            nonlocal n
            ind, nv, kv, rest = m.groups()
            K, N = con.get(kv), con.get(nv)
            if not K or not N or K % 64 or N % 32 or K < 512:
                return m.group(0)
            n += 1
            for M in (16, 32):
                for gfx, tw in TARGETS:
                    kernels[f"{G.PREFIX}_mid_q8_0_store_m{M}_k{K}_n{N}{tw}"] = ("store", M, gfx, dict(shape_q8(K, N, M, gfx), fmt="q8_0"), (N,))
            i2, i4 = ind + "  ", ind + "    "
            tail = f"_k{K}_n{N}[%tp, {nv}](%tp, {kv}, {nv}, {rest}"
            return (f"{ind}%mid16_{n}_c = index.constant 16 : index\n{ind}%mid32_{n}_c = index.constant 32 : index\n"
                    f"{ind}%mid16_{n} = index.cmp ule, %t, %mid16_{n}_c : index\n{ind}%mid32_{n} = index.cmp ule, %t, %mid32_{n}_c : index\n"
                    f"{ind}scf.if %mid16_{n} {{\n{i2}kernel.launch @{G.PREFIX}_mid_q8_0_store_m16{tail}\n{ind}}} else {{\n"
                    f"{i2}scf.if %mid32_{n} {{\n{i4}kernel.launch @{G.PREFIX}_mid_q8_0_store_m32{tail}\n{i2}}} else {{\n{m.group(0)}\n{i2}}}\n{ind}}}")
        if Q8:
            prog = _L8.sub(sub_q8, prog)
        assert prog.count("_store_cat") == 2 * len({r[0].start() for r in runs.values()}), "a run lost its launch"
        if HD.enabled() and H and V % 32 == 0:   # choice decode.head.mid
            def head(M, rows, kc, nc, x16, sc, w, y, ws):
                for gfx, tw in TARGETS:
                    kernels[f"{G.PREFIX}_mid_q4_k_store_m{M}_k{H}_n{V}{tw}"] = ("store", M, gfx, dict(shape("store", H, V, M, gfx), YS=-(-V // 128) * 128), (V,))
                return (f"kernel.launch @{G.PREFIX}_mid_q4_k_store_m{M}_k{H}_n{V}[{rows}, {nc}]({rows}, {kc}, {nc}, {x16}, {sc}, {w}, {y}) : "
                        f"[index, index](index, index, index, buffer, buffer, view<{ws}xi8>, buffer)")
            prog, h = HD.fuse(prog, H, V, head)
            heads += h
        parts[pi] = prog
    if not kernels:
        return text, 0
    src = "\n".join((lambda t, ws: cat(t, ws) if len(ws) > 1 else t)(gemm_mid(v[0], v[1], v[2], name=k, **v[3]), v[4]) for k, v in kernels.items())
    if heads:
        src += HD.gather(H) + HD.part(V, -(-V // 128))
    first = next(i for i, p in enumerate(parts) if p.startswith("command.def "))
    parts.insert(first, src + "\n")
    return "".join(parts), (n, heads)


if __name__ == "__main__":   # gen_gemm_mid.py gfx11|gfx12 mode:M:C:NW:KS[:OCC[:PS[:XA]]] ... : kernels g_mid_<mode>_m<M>c<C>w<NW>k<KS> (benches)
    import sys
    for sp in sys.argv[2:]:
        mode, *v = sp.split(":")
        M, C, NW, KS, OCC, PS, XA = map(int, v + ["0", "0", "1"][len(v) - 4:])
        if mode == "q8":
            print(gemm_mid("store", M, sys.argv[1], C, NW, KS, OCC=OCC, fmt="q8_0", name=f"g_mid_q8_m{M}c{C}w{NW}k{KS}o{OCC}p0x1"))
            continue
        cw = {"cat": (4096, 4096, 256, 256), "catt": (128, 192, 32, 64)}.get(mode)   # the q, gate, k, v widths of the Muse-Glimmer shapes; test widths
        t = gemm_mid("store" if cw else mode, M, sys.argv[1], C, NW, KS, OCC=OCC, PS=bool(PS), XA=XA,
                     name=f"g_mid_{'store_' + mode if cw else mode}_m{M}c{C}w{NW}k{KS}o{OCC}p{PS}x{XA}")
        print(cat(t, cw) if cw else t)
