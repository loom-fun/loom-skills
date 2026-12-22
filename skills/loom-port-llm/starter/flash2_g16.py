"""Trims of the gfx12 twin of the generic flash2 kernel (gen_flash2.py: head_dim 64 / 128; choice prefill.attn.flash2_g16, env FLASH2_G16).

WMMA and VALU do not overlap on RDNA4 (device/rdna4/prefill.md), so every per-score instruction of the tile loop costs time next to the matrix work.
FLASH2_G16 is a comma list, applied after flash2_peel.py (which leaves a hot loop over every key tile but the last, plus the last tile):
  hot   the hot loop is split: tile 0 keeps the masks (a sliding layer's key range starts at the first query's window, so the keys that
        some of the 16 queries may not see are its first 15), every later tile holds only written, visible keys and drops the key
        validity test, the causal / window compares and both selects. Same results, bit for bit.
  lazy  the O^T rescale runs only when a query column's running max changed (flash2_trim.lazy; same results, bit for bit).
  st32 / st16   which K/V values a staging lane carries: a wave takes 32 consecutive keys of one 8-dim segment (st32) or 16 keys of two segments (st16)
        instead of two keys of all 16 segments, whose V^T stores (one row per dim, 8 rows apart, 144-byte rows) all land in one bank of the
        workgroup memory (the same bytes in the same places).
  x2    the scores stay unscaled and one fused multiply-add per score feeds a base-2 exponential: exp2(s c - max c), c = log2(e) / sqrt(head_dim)
        (three instructions fewer per score; moves the last bit of the weights, so the partial kernel must take it too: it does).
  pp    (with hot) the hot loop carries the page numbers of its keys: the page-table loads of tile kt + 1 are in flight during tile kt, so a tile
        waits for one global round trip (its K/V) instead of two dependent ones (same results, bit for bit).
  pk    (after pp) the hot loop also carries the K/V values of its keys, loaded during the previous tile, so a tile starts with the workgroup
        memory stores (same results, bit for bit; 8 more vector registers per 32 keys).
"""
import math
import re

POS_BYTES = None

HOT = re.compile(r"^(?P<ind> *)%m_hot, %l_hot, (?P<outs>[^=]*) = scf\.for %kt = \[%c0 to %kt_hot step %c1\]\((?P<args>.*)\) -> \((?P<types>.*)\) \{$")


def _defs(lines):
    d = set()
    for ln in lines:
        m = re.match(r"\s*(%\w+(?:, %\w+)*) = ", ln)
        if m:
            d.update(re.findall(r"%\w+", m.group(1)))
        d.update(re.findall(r"scf\.for (%\w+) = ", ln))
        if "scf.for" in ln or "scf.if" in ln:
            d.update(re.findall(r"[(,] ?(%\w+) = ", ln))
    return d


def hot(text):
    lines = text.split("\n")
    hi = next((i for i, ln in enumerate(lines) if HOT.match(ln)), None)
    if hi is None:
        return text   # an unpeeled or one-tile kernel
    m = HOT.match(lines[hi])
    ind = m.group("ind")
    end = next(i for i in range(hi + 1, len(lines)) if lines[i] == ind + "}")
    body = lines[hi + 1:end]                        # up to and including the yield
    args = m.group("args")
    names = [a for a, _ in re.findall(r"(%\w+) = (%\w+) : ", args)]
    outs = ["%m_hot", "%l_hot"] + [o.strip() for o in m.group("outs").split(",")]
    assert len(names) == len(outs), (names, outs)
    mp = {n: n + "_eg" for n in _defs(body) | set(names) | set(outs) | {"%kt"}}
    ren = lambda t: re.sub(r"%\w+", lambda x: mp.get(x.group(0), x.group(0)), t)
    out = lines[:hi]
    out += [f"{ind}%kt_eg_any = index.cmp uge, %kt_hot, %c1 : index", f"{ind}%kt_edge = scf.select %kt_eg_any, %c1, %c0 : index"]
    out.append(ren(lines[hi].replace("[%c0 to %kt_hot step", "[%c0 to %kt_edge step", 1)))
    out += [ren(ln) for ln in body] + [ind + "}"]
    h = lines[hi].replace("[%c0 to %kt_hot step", "[%kt_edge to %kt_hot step", 1)
    for n, o in zip(names, outs):
        h, k = re.subn(re.escape(n) + r" = %\w+ : ", f"{n} = {o}_eg : ", h, count=1)
        assert k == 1, n
    out.append(h)
    b = "\n".join(body)
    b, n0 = re.subn(r"^(\s*%key_valid\d*) = index\.cmp ule, .*$", r"\1 = scalar.constant true : i1", b, flags=re.M)
    kb = sorted(set(re.findall(r"%masked(\d+) = ", b)))
    assert n0 and kb
    for k in kb:
        for v in ("base{}_v", "kpos{}", "causal{}", "inwin{}", "winok{}", "valid{}", "masked{}", "p{}"):
            b, n = re.subn(r"^\s*%" + v.format(k) + r" = [^\n]*\n", "", b, count=1, flags=re.M)
            assert n == 1, (v, k)
        b = re.sub(rf"%masked{k}\b", f"%sc{k}", b)
        b = re.sub(rf"%p{k}\b", f"%pe{k}", b)
    out += b.split("\n") + lines[end:]
    return "\n".join(out)


def pages(text):
    lines = text.split("\n")
    hi = next(i for i, ln in enumerate(lines) if ln.lstrip().startswith("%m_hot, %l_hot, ") and "[%kt_edge to %kt_hot step" in ln)
    ind = re.match(r" *", lines[hi]).group(0)
    end = next(i for i in range(hi + 1, len(lines)) if lines[i] == ind + "}")
    body = lines[hi + 1:end]
    ks = sorted({m.group(1) for ln in body for m in [re.search(r"%k_offset(\d*) = func\.call @g_kv_offset\(%origins, %row, %kp\1, %blocks, %k_plane, %pool\)", ln)] if m})
    assert ks
    pre = f"""{ind}%pp_c1 = index.constant 1 : index
{ind}%pp_c16 = index.constant 16 : index
{ind}%pp_stride = index.constant 40 : offset
{ind}%pp_pb = index.constant {POS_BYTES} : offset
{ind}%pp_rec_off = index.scale %row, %pp_stride : index, offset -> offset
{ind}%pp_rec = buffer.view %origins[%pp_rec_off] : buffer -> view<5xi64>
{ind}%pp_m64 = view.load %pp_rec[4] : view<5xi64> -> i64
{ind}%pp_mb = scalar.assume %pp_m64 [range(%pp_m64, 0, 9223372036854775807)] : i64
{ind}%pp_mo = index.cast %pp_mb : i64 to offset
{ind}%pp_map = buffer.view %origins[%pp_mo] : buffer -> view<[%blocks]xi32>
{ind}%pp_last = index.sub %blocks, %pp_c1 : index
{ind}%pp_kpl = index.mul %k_plane, %pool : index
{ind}%pp_vpl = index.mul %v_plane, %pool : index"""
    def load(k, kt, sfx, ind):
        off = {"": "%c0"}.get(k) or f"%pp_spo{k}"
        return f"""{ind}%pp_tf{k}{sfx} = index.madd {kt}, %ckt, %key_low : index
{ind}%pp_kq{k}{sfx} = index.add %st_key, {off} : index
{ind}%pp_kr{k}{sfx} = index.add %pp_tf{k}{sfx}, %pp_kq{k}{sfx} : index
{ind}%pp_in{k}{sfx} = index.cmp ule, %pp_kr{k}{sfx}, %pos_last : index
{ind}%pp_ks{k}{sfx} = scf.select %pp_in{k}{sfx}, %pp_kr{k}{sfx}, %pos_last : index
{ind}%pp_pv{k}{sfx} = index.div %pp_ks{k}{sfx}, %pp_c16 : index
{ind}%pp_pg{k}{sfx} = index.assume %pp_pv{k}{sfx} [range(%pp_pv{k}{sfx}, 0, %pp_last), lt(%pp_pv{k}{sfx}, %blocks)] : index
{ind}%pp_ph{k}{sfx} = view.load %pp_map[%pp_pg{k}{sfx}] : view<[%blocks]xi32> -> i32"""
    b = "\n".join(body)
    spo = {k: re.search(rf"%spo{k} = index\.constant (\d+) : index", b).group(1) for k in ks if k}
    pre += "".join(f"\n{ind}%pp_spo{k} = index.constant {v} : index" for k, v in spo.items())
    for k in ks:
        pre += "\n" + load(k, "%kt_edge", "_p", ind)
        for w in "kv":
            pat = re.compile(rf"^( *)%{w}_offset{k} = func\.call @g_kv_offset\(%origins, %row, %kp{k}, %blocks, %{w}_plane, %pool\) : [^\n]*$", re.M)
            b, n = pat.subn(lambda m, w=w, k=k: "\n".join(m.group(1) + x for x in (
                f"%pp_{w}a{k} = scalar.assume %pp_cy{k} [range(%pp_cy{k}, 0, 134217727)] : i32", f"%pp_{w}b{k} = index.cast %pp_{w}a{k} : i32 to index",
                f"%pp_{w}c{k} = index.mul %pp_{w}b{k}, %pp_c16 : index", f"%pp_{w}d{k} = index.rem %kp{k}, %pp_c16 : index",
                f"%pp_{w}e{k} = index.add %pp_{w}c{k}, %pp_{w}d{k} : index", f"%pp_{w}f{k} = index.add %pp_{w}pl, %pp_{w}e{k} : index",
                f"%{w}_offset{k} = index.scale %pp_{w}f{k}, %pp_pb : index, offset -> offset")), b)
            assert n == 1, (w, k)
    bar = "kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)"
    i = b.index(bar); i = b.index("\n", i) + 1
    bi = ind + "  "
    b = b[:i] + f"{bi}%pp_next = index.add %kt, %pp_c1 : index\n" + "\n".join(load(k, "%pp_next", "_n", bi) for k in ks) + "\n" + b[i:]
    y = re.search(r"^ *scf\.yield %m_new, %l_new,[^\n]*$", b, re.M).group(0)
    v, t = y.split(" : ", 1)
    b = b.replace(y, v + "".join(f", %pp_ph{k}_n" for k in ks) + " : " + t + ", i32" * len(ks), 1)
    m = re.match(r"^(.*?) = scf\.for (.*)\) -> \((.*)\) \{$", lines[hi])
    head = (m.group(1) + "".join(f", %pp_r{k}" for k in ks) + " = scf.for " + m.group(2) + "".join(f", %pp_cy{k} = %pp_ph{k}_p : i32" for k in ks)
            + ") -> (" + m.group(3) + ", i32" * len(ks) + ") {")
    return "\n".join(lines[:hi] + [pre, head] + b.split("\n") + lines[end:])


def values(text):
    """pk: on the text pages() wrote. The page numbers then run one tile further ahead: the loop carries page(kt + 1) next to the values of kt."""
    lines = text.split("\n")
    hi = next(i for i, ln in enumerate(lines) if ln.lstrip().startswith("%m_hot, %l_hot, ") and "[%kt_edge to %kt_hot step" in ln)
    ind = re.match(r" *", lines[hi]).group(0)
    end = next(i for i in range(hi + 1, len(lines)) if lines[i] == ind + "}")
    b = "\n".join(lines[hi + 1:end])
    pre = "\n".join(lines[:hi])
    ks = re.findall(r"%pp_ph(\d*)_n = view\.load", b)
    V = "vector<8xf16>"
    ldk = ""
    for k in ks:
        # the tile's own loads leave the body; their address text is reused for the next tile
        m = re.search(rf"^ *%key_valid{k} = scalar\.constant true : i1\n *%kvals{k}, %vvals{k} = scf\.if [^\n]*\n(?P<l>[\s\S]*?)\n *scf\.yield %kh{k}, %vh{k} : [^\n]*\n *\}} else \{{\n[^\n]*\n *\}}\n", b, re.M)
        assert m, k
        b = b[:m.start()] + b[m.end():]
        b = re.sub(rf"%([kv])vals{k}\b", lambda x, k=k: f"%pk_{x.group(1)}{k}", b)
        l = m.group("l").replace(f"%key_pos{k}", f"%pk_pos{k}")
        names = sorted(_defs(l.split("\n")), key=len, reverse=True)
        def text_for(sfx, pos, page, ind, l=l, names=names, k=k):
            t = l
            for n in names:
                t = re.sub(re.escape(n) + r"\b", n + sfx, t)
            t = t.replace(f"%pk_pos{k}", pos).replace(f"%pp_cy{k}", page)
            return re.sub(r"^ *", ind, t, flags=re.M)
        # before the loop: values of tile kt_edge, page of kt_edge + 1
        pre += "\n" + text_for("_q", f"%pp_ks{k}_p", f"%pp_ph{k}_p", ind)
        ldk += text_for("_n", f"%pk_np{k}", f"%pp_cy{k}", ind + "  ") + "\n"
    # pages one tile further: the initial value is page(kt_edge + 1), the loop loads page(kt + 2)
    pblk = "\n".join(ln for ln in pre.split("\n") if re.match(r" *%pp_\w+_p = ", ln))
    p2 = re.sub(r"(%pp_\w+)_p\b", r"\1_p2", pblk).replace("%kt_edge", "%pk_e1")
    pre += f"\n{ind}%pk_e1 = index.add %kt_edge, %pp_c1 : index\n" + p2
    bi = ind + "  "
    nx = "%pp_next = index.add %kt, %pp_c1 : index\n"
    assert nx in b
    pos = ""
    for k in ks:
        off = re.search(rf"%pp_kq{k}_n = index\.add %st_key, (%\w+) : index", b).group(1)
        pos += (f"{bi}%pk_ntf{k} = index.madd %pp_next, %ckt, %key_low : index\n{bi}%pk_nq{k} = index.add %st_key, {off} : index\n{bi}%pk_nr{k} = index.add %pk_ntf{k}, %pk_nq{k} : index\n"
                f"{bi}%pk_ni{k} = index.cmp ule, %pk_nr{k}, %pos_last : index\n{bi}%pk_np{k} = scf.select %pk_ni{k}, %pk_nr{k}, %pos_last : index\n")
    b = b.replace(nx, nx + pos + ldk + f"{bi}%pk_n2 = index.add %pp_next, %pp_c1 : index\n", 1)
    b = re.sub(r"(%pp_tf\d*_n = index\.madd )%pp_next,", r"\1%pk_n2,", b)
    y = re.search(r"^ *scf\.yield %m_new, %l_new,[^\n]*$", b, re.M).group(0)
    v, t = y.split(" : ", 1)
    b = b.replace(y, v + "".join(f", %kh{k}_n, %vh{k}_n" for k in ks) + " : " + t + f", {V}" * (2 * len(ks)), 1)
    h = re.sub(r"(%pp_cy\d* = %pp_ph\d*)_p\b", r"\1_p2", lines[hi])
    m = re.match(r"^(.*?) = scf\.for (.*)\) -> \((.*)\) \{$", h)
    head = (m.group(1) + "".join(f", %pk_rk{k}, %pk_rv{k}" for k in ks) + " = scf.for " + m.group(2)
            + "".join(f", %pk_k{k} = %kh{k}_q : {V}, %pk_v{k} = %vh{k}_q : {V}" for k in ks) + ") -> (" + m.group(3) + f", {V}" * (2 * len(ks)) + ") {")
    return "\n".join([pre, head] + b.split("\n") + lines[end:])


def exp2(text, dim):
    c = math.log2(math.e) / math.sqrt(dim)
    sc = re.findall(r"^ *(%sc\d+\w*) = vector\.mulf (%\w+), %scale_v : vector<8xf32>\n", text, re.M)
    text, a = re.subn(r"^ *%sc\d+\w* = vector\.mulf %\w+, %scale_v : vector<8xf32>\n", "", text, flags=re.M)
    ren = dict(sc)
    text = re.sub(r"%sc\d+\w*", lambda m: ren.get(m.group(0), m.group(0)), text)
    text, b = re.subn(r"^( *)(%alpha\w*) = scalar\.expf<afn> (%\w+) : f32$", r"\1\2_x = scalar.mulf \3, %x2_c : f32\n\1\2 = scalar.exp2f<afn> \2_x : f32", text, flags=re.M)
    text, d = re.subn(r"^( *)(%m_new\w*?)_v(\w*) = vector\.splat (%\w+) : vector<8xf32>$",
                      r"\1\2_x\3 = scalar.mulf \4, %x2_nc : f32\n\1\2_v\3 = vector.splat \2_x\3 : vector<8xf32>", text, flags=re.M)
    text, e = re.subn(r"^( *)(%sh\d+\w*) = vector\.subf (%\w+), (%\w+) : vector<8xf32>\n( *)(%pe\d+\w*) = vector\.expf<afn> \2 : vector<8xf32>$",
                      r"\1\2 = vector.fmaf \3, %x2_cv, \4 : vector<8xf32>\n\5\6 = vector.exp2f<afn> \2 : vector<8xf32>", text, flags=re.M)
    assert a and a == e and b and b == d, (a, b, d, e)
    at = re.search(r"^  %ns_v = |^ *%m_final, |^ *%kt_hot = ", text, re.M).start()
    return text[:at] + (f"  %x2_c = scalar.constant {c!r} : f32\n  %x2_nc = scalar.constant {-c!r} : f32\n"
                        "  %x2_cv = vector.splat %x2_c : vector<8xf32>\n") + text[at:]


def staging(text, keys):
    old_k = re.search(r"^  %st_key_value = index\.div %workitem, %ctpk : index$", text, re.M)
    old_s = re.search(r"^  %st_seg = index\.rem %workitem, %ctpk : index$", text, re.M)
    assert old_k and old_s and "%ctpk = index.constant 16 : index" in text, "flash2_g16: st needs head_dim 128 and 16 waves of 32 keys"
    if keys == 32:
        k = "  %st_c32 = index.constant 32 : index\n  %st_key_value = index.rem %workitem, %st_c32 : index"
        g = "  %st_seg = index.div %workitem, %st_c32 : index"
    else:
        k = ("  %st_c32 = index.constant 32 : index\n  %st_c2 = index.constant 2 : index\n  %st_l = index.rem %workitem, %st_c32 : index\n  %st_w = index.div %workitem, %st_c32 : index\n"
             "  %st_k0 = index.rem %st_l, %ctpk : index\n  %st_w0 = index.rem %st_w, %st_c2 : index\n  %st_key_value = index.madd %st_w0, %ctpk, %st_k0 : index")
        g = ("  %st_l1 = index.div %st_l, %ctpk : index\n  %st_w1 = index.div %st_w, %st_c2 : index\n  %st_seg = index.madd %st_w1, %st_c2, %st_l1 : index")
    return text.replace(old_k.group(0), k, 1).replace(old_s.group(0), g, 1)


def trim(text, spec, dim, pos_bytes=None):
    global POS_BYTES
    POS_BYTES = pos_bytes
    opts = [o.strip() for o in spec.split(",") if o.strip()]
    assert set(opts) <= {"hot", "lazy", "x2", "pp", "pk", "st32", "st16"}, spec
    if "hot" in opts:
        text = hot(text)
    if "lazy" in opts:
        import flash2_trim
        # one rescale block per copy of the loop body: flash2_trim.lazy knows one, so each copy goes through it by itself
        pat = re.compile(r"(?:^ *%os\d+\w* = vector\.mulf %\w+, %alpha\w*_v\w* : vector<8xf32>\n)+", re.M)
        def one(m):
            blk = m.group(0)
            r = re.findall(r"^( *)(%os\d+\w*) = vector\.mulf (%\w+), (%\w+) : vector<8xf32>$", blk, re.M)
            sfx = re.fullmatch(r"%os\d+(\w*)", r[0][1]).group(1)
            ind, ty = r[0][0], ", ".join(["vector<8xf32>"] * len(r))
            old = {"": "%m", "_eg": "%m_eg", "_pt": "%m_hot"}[sfx]
            if "%m_new" + sfx + " =" not in text:
                raise SystemExit("flash2_g16: lazy")
            if sfx == "_pt" and "%m_hot, " not in text:
                raise SystemExit("flash2_g16: lazy peel")
            return (f"{ind}%lz_chg{sfx} = scalar.cmpf one, %m_new{sfx}, {old} : f32\n{ind}%lz_any{sfx} = kernel.subgroup.vote.any %lz_chg{sfx} : i1\n"
                    f"{ind}{', '.join(x[1] for x in r)} = scf.if %lz_any{sfx} -> ({ty}) {{\n"
                    + "".join(f"{ind}  {x[1]}_z = vector.mulf {x[2]}, {x[3]} : vector<8xf32>\n" for x in r)
                    + f"{ind}  scf.yield {', '.join(x[1] + '_z' for x in r)} : {ty}\n{ind}}} else {{\n{ind}  scf.yield {', '.join(x[2] for x in r)} : {ty}\n{ind}}}\n")
        text, n = pat.subn(one, text)
        assert n >= 1
    if "pp" in opts:
        text = pages(text)
    if "pk" in opts:
        text = values(text)
    for o in ("st32", "st16"):
        if o in opts and "%pp_c1" in text:   # the listed-tile kernel (the partial one has no hot loop)
            text = staging(text, int(o[2:]))
    if "x2" in opts:
        text = exp2(text, dim)
    return text
