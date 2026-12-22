"""Maskless, prefetching middle loop for the gfx11 whole-tile flash2 kernel (FLASH2_MID, applied by gen_flash2.py after flash2_peel.py).

flash2_peel.py runs every key tile but the last in one loop whose block never takes the masked path, but still builds the causal and window
masks of all 32 keys and selects with them twice. Only the first key tile of a far sliding-window tile holds keys below the window (the
window's low edge moves by 15 keys over the 16 queries), so the loop splits:
  head    that one key tile (zero or one iteration), the loop body unchanged;
  middle  the tiles after it: every key visible, no masks (`m`).
`b` keeps one loop instead (chained loops cost the register allocator 20 to 40 VGPRs, past the 192 that two 16-wave workgroups per WGP allow): the
window mask sits in a branch taken by that first tile only. A masked key's score is -3e38 and every query of the tile has visible keys, so
its weight is exactly 0 without a second select.
`p` adds a one-tile-ahead prefetch to the middle loop: the K/V values of tile t + 1 are loaded while tile t computes (unconditionally: the key
position is clamped to the last visible key, so no branch result forces a wait), and the page entry of tile t + 2 with them, so the two
dependent global loads of a tile no longer stall a workgroup between its barriers; the record's map pointer is read once.
`r` computes the key positions of a block from the lane's parity bit and constants: the eight offsets were live across the whole kernel (8 VGPRs).
`s` skews the V^T staging: each 16-row fragment of it starts 16 bytes further (vt_skew), so the 16 lanes that store one dim offset of 16
eight-dim segments spread over 8 LDS banks instead of hitting one (16 -> 2 service rounds per store).
`h` converts a lane's eight weights to f16 before the xor-16 exchange instead of the sixteen after it: half the exchange, conversions and
selects.
`z` skips the rescale of the accumulators when no query of the wave has a new maximum (flash2_trim.lazy: the factor is exactly 1).
`f` fences the scheduler between fragments and softmax stages (scf.schedule.fence, no instruction), which bounds what it keeps in flight and
the register copies that makes. The fence points were picked by compiling random subsets at head_dim 128 on SDK 0.3.0: `bfprs` 190 VGPRs, `bfhprsz`
192 (two 16-wave workgroups per WGP need <= 192), without fences 199-204. Check the compile report again after a change to this kernel or the SDK.
Same arithmetic in the same order: bit-identical results.
"""
import re

LOOP = re.compile(r"^(?P<ind> *)%m_hot, %l_hot, (?P<outs>[^=]*) = scf\.for %kt = \[%c0 to %kt_hot step %c1\]\((?P<args>.*)\) -> \((?P<types>.*)\) \{$")


def vt_skew(text):
    """V^T fragment d (rows 16 d .. 16 d + 15) at 16 d bytes past its place in the plain view; every store and fragment load follows."""
    m = re.search(r"  %vt_bytes = index\.constant (\d+) : offset\n", text)
    view = re.search(r"  %vt_view = buffer\.view %vt_tile\[%origin\] : buffer -> (view<(\d+)x\d+xf16>)\n", text)
    nf = int(view.group(2)) // 16
    text = text.replace(m.group(0), f"  %vt_bytes = index.constant {int(m.group(1)) + 16 * nf} : offset\n", 1)
    loads = "".join(f"  %vt_sk{d} = index.constant {16 * d} : offset\n  %vt_view{d} = buffer.view %vt_tile[%vt_sk{d}] : buffer -> {view.group(1)}\n" for d in range(nf))
    text = text.replace(view.group(0), loads, 1)
    dim = re.search(r"  %st_dim = index\.assume [^\n]*\n", text)
    text = text.replace(dim.group(0), dim.group(0) + f"""  %vt_c16 = index.constant 16 : index
  %vt_one = index.constant 1 : offset
  %vt_frag = index.div %st_dim, %vt_c16 : index
  %vt_skv = index.mul %vt_frag, %vt_c16 : index
  %vt_ski = index.assume %vt_skv [range(%vt_skv, 0, {16 * (nf - 1)})] : index
  %vt_sko = index.scale %vt_ski, %vt_one : index, offset -> offset
  %vt_sview = buffer.view %vt_tile[%vt_sko] : buffer -> {view.group(1)}
""", 1)
    text = re.sub(r"(view\.store %\w+, )%vt_view\[", r"\1%vt_sview[", text)
    text = re.sub(r"%vt_view\[%d(\d+)r,", lambda x: f"%vt_view{int(x.group(1)) // 16}[%d{x.group(1)}r,", text)
    assert "%vt_view[" not in text
    return text


def lean_positions(text):
    """%kpos<kb> = splat(base + lane half) + (0, 2, .. 14) instead of splat(base) + a vector held in registers"""
    a = "  %row_off = vector.iota %half32 step %two_i32 : vector<8xi32>\n"
    assert text.count(a) == 1
    text = text.replace(a, "  %row_off = vector.iota %c0_i32 step %two_i32 : vector<8xi32>\n")
    text, n = re.subn(r"^( *)%base(\d+)_v(_pt)? = vector\.splat (%base\d+(?:_pt)?) : vector<8xi32>\n",
                      lambda m: f"{m[1]}%base{m[2]}_h2{m[3] or ''} = scalar.addi {m[4]}, %half32 : i32\n{m[1]}%base{m[2]}_v{m[3] or ''} = vector.splat %base{m[2]}_h2{m[3] or ''} : vector<8xi32>\n",
                      text, flags=re.M)
    assert n == len(re.findall(r"%kpos\d+(?:_pt)? = ", text)), n
    return text


def half_exchange(b, i):
    """P^T of a 16-key block from f16 halves: (own, partner) words exchanged and selected as i32, interleaved as f16"""
    for kb in re.findall(r"^\s*%partner(\d+) = ", b, flags=re.M):
        a = re.search(rf"^\s*%pi{kb}_0 = ", b, flags=re.M)
        z = re.search(rf"^\s*%pt{kb}_h = [^\n]*\n", b, flags=re.M)
        own = re.search(rf"%pi{kb}_0 = vector\.extract (%\w+)\[", b).group(1)
        L = [f"%hx{kb} = vector.fptrunc {own} : vector<8xf32> to vector<8xf16>", f"%hw{kb} = vector.bitcast %hx{kb} : vector<8xf16> to vector<4xi32>"]
        for j in range(4):
            L += [f"%hi{kb}_{j} = vector.extract %hw{kb}[{j}] : vector<4xi32> -> i32",
                  f"%ho{kb}_{j}, %hu{kb}_{j} = kernel.subgroup.shuffle<xor> %hi{kb}_{j}, %exchange, %width : i32, i32, i32"]
        L += [f"%hp{kb} = vector.from_elements {', '.join(f'%ho{kb}_{j}' for j in range(4))} : vector<4xi32>",
              f"%he{kb} = scf.select %hi_half, %hp{kb}, %hw{kb} : vector<4xi32>", f"%hd{kb} = scf.select %hi_half, %hw{kb}, %hp{kb} : vector<4xi32>",
              f"%heh{kb} = vector.bitcast %he{kb} : vector<4xi32> to vector<8xf16>", f"%hdh{kb} = vector.bitcast %hd{kb} : vector<4xi32> to vector<8xf16>",
              f"%pt{kb}_h = vector.interleave<0> %heh{kb}, %hdh{kb} : vector<8xf16>, vector<8xf16> -> vector<16xf16>"]
        b = b[:a.start()] + "".join(i + x + "\n" for x in L) + b[z.end():]
    return b


def _rename(body, suffix, keep):
    """body with every name it defines suffixed; keep: name -> replacement for the loop-carried values"""
    defined = set()
    for ln in body:
        d = re.match(r"\s*(%\w+(?:, %\w+)*) = ", ln)
        if d:
            defined.update(re.findall(r"%\w+", d.group(1)))
        defined.update(re.findall(r"scf\.for (%\w+) = ", ln))
        if "scf.for" in ln or "scf.if" in ln:
            defined.update(re.findall(r"[(,] ?(%\w+) = ", ln))
    mp = {n: n + suffix for n in defined}
    mp.update(keep)
    return [re.sub(r"%\w+", lambda m: mp.get(m.group(0), m.group(0)), ln) for ln in body]


def hot(text, opts):
    text = _hot(text, opts)
    if "f" in opts:
        pts = [r"kl\d+_[1-7]", r"vl[1-7]_\d+"] + ["lmax_c0", "hx0", "hx1", "lz_chg", "lsum_c0", r"pt\d+"] if {"h", "z"} <= set(opts) else [r"kl\d+_[135]", r"vl[1-7]_\d+"]
        text, n = re.subn(r"^( *)(%(?:" + "|".join(pts) + r")(?:_pt)? = (?!vector\.mma))", r"\1scf.schedule.fence\n\1\2", text, flags=re.M)
        assert n
    return text


def _hot(text, opts):
    opts = set(opts)
    assert opts <= {"b", "f", "h", "m", "p", "r", "s", "z"} and (opts & {"b", "m"} or "p" not in opts) and not opts >= {"b", "m"}, opts
    if "s" in opts:
        text = vt_skew(text)
    if "r" in opts:
        text = lean_positions(text)
    if not opts & {"b", "m"}:
        return text
    lines = text.split("\n")
    hi = next(i for i, ln in enumerate(lines) if LOOP.match(ln))
    m = LOOP.match(lines[hi])
    ind = m.group("ind")
    yi = next(i for i in range(hi + 1, len(lines)) if lines[i].lstrip().startswith("scf.yield %m_new, %l_new,"))
    assert lines[yi + 1].strip() == "}"
    body, yld = lines[hi + 1:yi], lines[yi]
    names = re.findall(r"(%\w+) = ", m.group("args"))                                 # %m, %l, %a0 ...
    inits = [x.split(" = ")[1].split(" : ")[0] for x in m.group("args").split(", ")]
    tys = [x.split(" : ")[1] for x in m.group("args").split(", ")]
    outs = ["%m_hot", "%l_hot"] + [o.strip() for o in m.group("outs").split(",")]
    hd = [o.replace("_hot", "_hd") for o in outs]
    # head loop: the body as it is, at most one iteration
    hb = _rename(body, "_h", {"%kt": "%kt_h", **{n: n + "_h" for n in names}})
    hy = re.sub(r"%\w+", lambda x: x.group(0) + "_h", yld)
    out = [f"{ind}%khead_w = scf.select %use_window, %c1, %c0 : index", f"{ind}%khead = index.min %khead_w, %kt_hot : index",
           f"{ind}{', '.join(hd)} = scf.for %kt_h = [%c0 to %khead step %c1](" + ", ".join(f"{n}_h = {v} : {t}" for n, v, t in zip(names, inits, tys)) +
           f") -> ({m.group('types')}) {{"] + hb + [hy, f"{ind}}}"]
    first = "%khead"
    if "b" in opts:
        hd, first = inits, "%c0"
        out = [f"{ind}%hot_edge_ok = scalar.andi %use_window, %true_const : i1"]
    # middle loop: every key visible
    b = "\n".join(body)
    masks = {}
    for kb in re.findall(r"^\s*%masked(\d+) = ", b, flags=re.M):
        masks[kb] = [ln for ln in body if re.match(rf"\s*%(?:base{kb}_v|base{kb}_h2|kpos{kb}|inwin{kb}) = ", ln)]
    b = re.sub(r"^\s*%(?:causal|inwin|winok|valid|kpos|masked)\d+ = [^\n]*\n", "", b, flags=re.M)
    b = re.sub(r"^\s*%base\d+_(?:v|h2) = [^\n]*\n", "", b, flags=re.M)
    b = re.sub(r"^\s*%p\d+ = vector\.select [^\n]*\n", "", b, flags=re.M)
    b = re.sub(r"%masked(\d+)\b", r"%hm\1" if "b" in opts else r"%sc\1", b)
    for kb, ls in masks.items() if "b" in opts else ():
        a = re.search(rf"^\s*%sc{kb} = [^\n]*\n", b, flags=re.M)
        base = re.search(rf"^\s*%base{kb} = [^\n]*\n", b, flags=re.M).group(0)
        b = b.replace(base, "", 1).replace(a.group(0), a.group(0) + base + f"{ind}  %hm{kb} = scf.if %hot_edge -> (vector<8xf32>) {{\n" + "".join("  " + x + "\n" for x in ls) +
                      f"{ind}    %hs{kb} = vector.select %inwin{kb}, %sc{kb}, %neg_v : vector<8xf32>\n{ind}    scf.yield %hs{kb} : vector<8xf32>\n"
                      f"{ind}  }} else {{\n{ind}    scf.yield %sc{kb} : vector<8xf32>\n{ind}  }}\n", 1)
    if "b" in opts:
        b = f"{ind}  %hot_first = index.cmp eq, %kt, %c0 : index\n{ind}  %hot_edge = scalar.andi %hot_first, %hot_edge_ok : i1\n" + b
    b = re.sub(r"%p(\d+)\b", r"%pe\1", b)
    # `%need` blocks: the else branch, straight
    while True:
        a = re.search(r"^( *)([^\n=]*) = scf\.if %need\d+ -> [^\n]*\{\n", b, flags=re.M)
        if not a:
            break
        i = a.group(1)
        e = b.index(f"\n{i}}} else {{\n", a.end())
        z = b.index(f"\n{i}}}", e + 1 + len(i) + 1)
        br = b[e + len(f"\n{i}}} else {{\n"):z].split("\n")
        ys = [x.strip() for x in re.match(r"\s*scf\.yield ([^:]*) :", br[-1]).group(1).split(",")]
        mp = dict(zip(ys, [x.strip() for x in a.group(2).split(",")]))
        br = [re.sub(r"%\w+", lambda x: mp.get(x.group(0), x.group(0)), ln) for ln in br[:-1]]
        b = b[:a.start()] + "\n".join(br) + b[z + len(f"\n{i}}}"):]
    b = re.sub(r"^\s*%(?:nb_\w+|need\d+|win_lo15|pos15_i32|pos0_i32|lane_col32m|iota16|zero16h) = [^\n]*\n", "", b, flags=re.M)
    if "z" in opts:
        import flash2_trim
        b = flash2_trim.lazy(b)
    if "h" in opts:
        b = half_exchange(b, ind + "  ")
    # staging: every key is written, no branch
    s = re.search(r"^ *%key_valid0 = [^\n]*\n *%kvals0, %vvals0 = scf\.if %key_valid0 -> [^\n]*\{\n(?P<ld>(?:[^\n]*\n)*?) *scf\.yield %kh0, %vh0 : [^\n]*\n *\} else \{\n[^\n]*\n *\}\n", b, flags=re.M)
    assert s, "flash2_mid: power-of-two staging of 32-key tiles expected"
    ld = s.group("ld")
    margs, mtypes, pre, extra_yield = [], [], [], []
    if "p" not in opts:
        b = b[:s.start()] + ld.replace("%kh0", "%kvals0").replace("%vh0", "%vvals0") + b[s.end():]
    else:
        fn = re.search(r"func\.call @(\w+)_kv_offset\(", ld).group(1)
        kvt = re.search(r"%kh0 = vector\.load [^\n]* -> (vector<\d+xf16>)", ld).group(1)
        load = ld[ld.index("      %k_cache0"):]
        def pos(sfx, kt):   # the key this lane stages in tile KT, clamped to the last visible key
            return [f"%pf_t{sfx} = index.madd {kt}, %ckt, %key_low : index", f"%pf_k{sfx} = index.add %pf_t{sfx}, %st_key : index",
                    f"%pf_c{sfx} = index.min %pf_k{sfx}, %pos_last : index", f"%pf_p{sfx} = index.assume %pf_c{sfx} [range(%pf_c{sfx}, 0, 262143)] : index",
                    f"%pf_e{sfx} = func.call @{fn}_kv_page(%origins, %pf_map, %pf_p{sfx}, %blocks) : (buffer, offset, index, index) -> (i32)"]
        def kv(sfx, page, p):
            t = load.replace("%k_offset0", f"%pf_ko{sfx}").replace("%v_offset0", f"%pf_vo{sfx}")
            t = re.sub(r"%(k_cache|v_cache|kh|vh)0", rf"%pf_\1{sfx}", t)
            return [f"%pf_ko{sfx} = func.call @{fn}_kv_page_offset({page}, {p}, %k_plane, %pool) : (i32, index, index, index) -> (offset)",
                    f"%pf_vo{sfx} = func.call @{fn}_kv_page_offset({page}, {p}, %v_plane, %pool) : (i32, index, index, index) -> (offset)"] + [x.strip() for x in t.strip("\n").split("\n")]
        pre = [f"%pf_map = func.call @{fn}_kv_map(%origins, %row) : (buffer, index) -> (offset)"] + pos("a", first) + kv("a", "%pf_ea", "%pf_pa") + \
            [f"%pf_kt1 = index.add {first}, %c1 : index"] + pos("b", "%pf_kt1")
        margs = [("%cr_k", "%pf_kha", kvt), ("%cr_v", "%pf_vha", kvt), ("%cr_e", "%pf_eb", "i32")]
        nxt = ["%pf_ktn = index.add %kt, %c1 : index", "%pf_tn = index.madd %pf_ktn, %ckt, %key_low : index", "%pf_kn = index.add %pf_tn, %st_key : index",
               "%pf_cn = index.min %pf_kn, %pos_last : index", "%pf_pn = index.assume %pf_cn [range(%pf_cn, 0, 262143)] : index"] + kv("n", "%cr_e", "%pf_pn") + \
              ["%pf_ktm = index.add %pf_ktn, %c1 : index"] + pos("m", "%pf_ktm")
        b = b[:s.start()] + b[s.end():]
        b = b.replace("%kvals0", "%cr_k").replace("%vvals0", "%cr_v")
        bar = "    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"
        assert b.count(bar) >= 1
        b = b.replace(bar, bar + "".join(f"{ind}  {x}\n" for x in nxt), 1)
        extra_yield = [("%pf_khn", kvt), ("%pf_vhn", kvt), ("%pf_em", "i32")]
        b = re.sub(r"^\s*%key_pos0 = [^\n]*\n", "", b, flags=re.M)
    out += [ind + x for x in pre]
    a2 = [f"{n} = {h} : {t}" for n, h, t in zip(names, hd, tys)] + [f"{n} = {v} : {t}" for n, v, t in margs]
    o2 = outs + [f"%pf_x{i}" for i in range(len(margs))]
    out.append(f"{ind}{', '.join(o2)} = scf.for %kt = [{first} to %kt_hot step %c1]({', '.join(a2)}) -> ({', '.join([m.group('types')] + [t for _, _, t in margs])}) {{")
    v, t = yld.split(" : ", 1)
    out += b.split("\n") + [", ".join([v] + [x for x, _ in extra_yield]) + " : " + ", ".join([t] + [y for _, y in extra_yield]), f"{ind}}}"]
    return "\n".join(lines[:hi] + out + lines[yi + 2:])


def page_functions(kv_offset):
    """@P_kv_map / @P_kv_page / @P_kv_page_offset: the steps of gen_llm's paged @P_kv_offset (its text), for the prefetch"""
    P = re.search(r"func\.def inline @(\w+)_kv_offset\(", kv_offset).group(1)
    cap = re.search(r"%bounded_position = index\.assume %position \[range\(%position, 0, (\d+)\)\]", kv_offset).group(1)
    stride = re.search(r"%record_stride = index\.constant (\d+) : offset", kv_offset).group(1)
    pb = re.search(r"%position_bytes = index\.constant (\d+) : offset", kv_offset).group(1)
    view = re.search(r"%map64 = view\.load %records\[(\d+)\] : view<(\d+)xi64>", kv_offset)
    return f"""// The three steps of @{P}_kv_offset (flash2_mid.py): the row's page map, a position's page entry, a position's byte offset in a plane.
func.def inline @{P}_kv_map(%origins: buffer, %row: index) -> (offset) {{
  %record_stride = index.constant {stride} : offset
  %bounded_row = index.assume %row [range(%row, 0, 2147483646)] : index
  %record_offset = index.scale %bounded_row, %record_stride : index, offset -> offset
  %records = buffer.view %origins[%record_offset] : buffer -> view<{view.group(2)}xi64>
  %map64 = view.load %records[{view.group(1)}] : view<{view.group(2)}xi64> -> i64
  %map_bound = scalar.assume %map64 [range(%map64, 0, 9223372036854775807)] : i64
  %map_origin = index.cast %map_bound : i64 to offset
  func.return %map_origin : offset
}}

func.def inline @{P}_kv_page(%origins: buffer, %map_origin: offset, %position: index, %blocks: index) -> (i32) {{
  %c1 = index.constant 1 : index
  %c16 = index.constant 16 : index
  %bounded_position = index.assume %position [range(%position, 0, {cap})] : index
  %page_value = index.div %bounded_position, %c16 : index
  %last = index.sub %blocks, %c1 : index
  %page = index.assume %page_value [range(%page_value, 0, %last), lt(%page_value, %blocks)] : index
  %map = buffer.view %origins[%map_origin] : buffer -> view<[%blocks]xi32>
  %physical32 = view.load %map[%page] : view<[%blocks]xi32> -> i32
  func.return %physical32 : i32
}}

func.def inline @{P}_kv_page_offset(%physical32: i32, %position: index, %plane: index, %pool: index) -> (offset) {{
  %c16 = index.constant 16 : index
  %position_bytes = index.constant {pb} : offset
  %bounded_position = index.assume %position [range(%position, 0, {cap})] : index
  %bounded_physical = scalar.assume %physical32 [range(%physical32, 0, 134217727)] : i32
  %physical = index.cast %bounded_physical : i32 to index
  %page_base = index.mul %physical, %c16 : index
  %within = index.rem %bounded_position, %c16 : index
  %slot = index.add %page_base, %within : index
  %plane_slot = index.madd %plane, %pool, %slot : index
  %bytes = index.scale %plane_slot, %position_bytes : index, offset -> offset
  func.return %bytes : offset
}}
"""
