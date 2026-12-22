"""Trims of the gfx12 twin of the generic flash2 kernel (gen_flash2.py: head_dim 64 / 128; choice prefill.attn.flash2_g16, env FLASH2_G16).

WMMA and VALU do not overlap on RDNA4 (device/rdna4/prefill.md), so every per-score instruction of the tile loop costs time next to the matrix work.
FLASH2_G16 is a comma list, applied after flash2_peel.py (which leaves a hot loop over every key tile but the last, plus the last tile):
  hot   the hot loop is split: tile 0 keeps the masks (a sliding layer's key range starts at the first query's window, so the keys that
        some of the 16 queries may not see are its first 15), every later tile holds only written, visible keys and drops the key
        validity test, the causal / window compares and both selects. Same results, bit for bit.
  lazy  the O^T rescale runs only when a query column's running max changed (flash2_trim.lazy; same results, bit for bit).
  x2    the scores stay unscaled and one fused multiply-add per score feeds a base-2 exponential: exp2(s c - max c), c = log2(e) / sqrt(head_dim)
        (three instructions fewer per score; moves the last bit of the weights, so the partial kernel must take it too: it does).
"""
import math
import re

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


def trim(text, spec, dim):
    opts = [o.strip() for o in spec.split(",") if o.strip()]
    assert set(opts) <= {"hot", "lazy", "x2"}, spec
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
    if "x2" in opts:
        text = exp2(text, dim)
    return text
