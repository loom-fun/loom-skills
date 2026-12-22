#!/usr/bin/env python3
"""gemm_g15 kbench suite: what bounds the q4_k f16 prefill GEMMs on the R9700, and what an 8-bit GEMM of Q4_K weights could reach (Muse-Glimmer-1.5-30B shapes).

usage: gen_bench.py ROOT OUTDIR [VARIANT ...]; timing only (random or zero operands), no result is checked.
  base     the f16 q4_k m256 twins as the models build them, chunk 1024 / 1536 / 2048, plus register-only WMMA peaks with constant and random operands (f16, fp8, int8)
  zero     the same GEMMs with zero activations and zero weight codes (toggle power)
  i8       int8 x int8 on the fp8 kernel's structure, one int32 accumulation over the whole K (the rate an int8 GEMM without block scales reaches)
  i8fl     the same with 8 accumulators per wave and an f32 flush (convert, row scale, column scale) every 256 K values: per-superblock scales on both operands"""
import os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(sys.argv[1])
sys.path[:0] = [os.path.join(ROOT, "skills", "loom-port-llm", "starter"), os.path.join(HERE, "..", "gemm_r9700"), os.path.join(HERE, "..", "gemm_mxfp4s")]
import gen_gemm_bench as F
import gen_mxfp4s as M
F.ROOT = ROOT
FP8 = open(os.path.join(HERE, "..", "gemm_mxfp4s", "gen_bench.py")).read()
PEAK8R = eval('"""' + FP8.split('PEAK8R = """')[1].split('"""   #')[0] + '"""')
SHAPES = [("swiglu", 6656, 19968), ("store", 19968, 6656)]


def f16_cases(zero):
    out = []
    for mode, K, N in SHAPES:
        for rows in (1024, 1536, 2048):
            t = F.gen_kernels(f"q4_k:{mode}")[f"g_gemm_q4_k_{mode}_m256_rdna4"]
            kn = f"k_{mode}_{rows}"
            old = f"g_gemm_q4_k_{mode}_m256_rdna4"
            out.append(t.replace(f'export("{old}") @{old}(', f'export("{kn}") @{kn}('))
            wb = N * K // 256 * 144
            ws = ["w", "u"][:2 if mode == "swiglu" else 1]
            gen = (lambda ty: f"check.generate.fill value(0) : tensor<{ty}>") if zero else (lambda ty: f"check.generate.random.uniform seed(%seed) range(-128 to 127) : tensor<{ty}>")
            x = f"check.generate.fill value(0.0) : tensor<{rows}x{K}xf16>" if zero else f"check.generate.random.uniform seed(%seed) range(-1.0 to 1.0) : tensor<{rows}x{K}xf16>"
            out.append(case(kn, rows, K, N, f"  %x = {x}\n" + "".join(f"  %{w} = {gen(f'{wb}xi8')}\n" for w in ws), f"tensor<{rows}x{K}xf16>",
                            ", ".join("%" + w for w in ws), ", ".join([f"tensor<{wb}xi8>"] * len(ws))))
    return out


def case(kn, rows, K, N, decl, xt, wargs, wtys):
    return f"""check.case public @{kn}_case {{
  %seed = check.literal value(12345) : i64
  %rows = check.literal value({rows}) : index
  %k = check.literal value({K}) : index
  %n = check.literal value({N}) : index
  %s = check.generate.fill value(1.0) : tensor<{rows}x2xf32>
{decl}  %y = check.generate.fill value(0.0) : tensor<{rows}x{N}xf32>
  kernel.launch @{kn}[%rows, %n](%rows, %k, %n, %x, %s, {wargs}, %y) : [index, index](index, index, index, {xt}, tensor<{rows}x2xf32>, {wtys}, tensor<{rows}x{N}xf32>)
  check.return
}}
check.benchmark<@{kn}_case> @{kn}_bm
"""


def to_i8(t):
    t = t.replace("element_format=f8e4m3", "element_format=i8").replace("element_format=f8e5m2", "element_format=i8").replace("xf8E4M3", "xi8").replace("xf8E5M2", "xi8")
    return re.sub(r"(= vector\.mma [^\n]*)vector<8xf32>$", r"\1vector<8xi32>", t, flags=re.M)


ZI = "  %zi = vector.splati 0 : vector<8xi32>\n  %iinit = vector.fragment<init> %zi shape [%c16, %c16] : vector<8xi32>\n"


def i8_kernel(mode, flush):
    two = mode == "swiglu"
    t = M.gemm_mxfp4s_f8_m256(mode, order="split16", **(dict(rf=2, cf=2 if two else 4, kmult=2) if flush else {}))
    t = to_i8(t)
    init = "  %init = vector.fragment<init> %zero8 shape [%c16, %c16] : vector<8xf32>\n"
    assert init in t
    t = t.replace(init, init + ZI, 1)
    accs = re.findall(r"%i(\d+r\d+c\d+) = %init : vector<8xf32>", t)
    m = re.search(r"^  [^\n]* = scf\.for %step = [^\n]*$", t, re.M)
    h0 = m.group(0)
    if not flush:
        h = re.sub(r"(%i\d+r\d+c\d+) = %init : vector<8xf32>", r"\1 = %iinit : vector<8xi32>", h0)
        a, b = h.split(") -> (")
        h = a + ") -> (" + b.replace("vector<8xf32>", "vector<8xi32>")
        t = t.replace(h0, h, 1)
        y = re.search(r"^    scf\.yield [^\n]*$", t[t.index(h):], re.M).group(0)
        t = t.replace(y, y.replace("vector<8xf32>", "vector<8xi32>"), 1)
        names = "\n".join(f"  %of{a} = vector.sitofp %o{a} : vector<8xi32> to vector<8xf32>" for a in accs)
        head, tail = t.split("  %inv_view = ", 1)
        tail = re.sub(r"%o(\d+r\d+c\d+)\b", r"%of\1", tail)
        return head + names + "\n  %inv_view = " + tail
    # flush: the loop carries f32 totals, the int32 accumulators start from zero every step (256 K values)
    s = t.index(h0) + len(h0)
    e = s + re.search(r"^    scf\.yield [^\n]*$", t[s:], re.M).start()
    body = t[s:e]
    y = re.search(r"^    scf\.yield [^\n]*$", t[s:], re.M).group(0)
    for a in accs:
        body = body.replace(f"%i{a} :", "%iinit :")
    last = re.findall(r"%m\w+", y)
    assert len(last) == len(accs)
    fl = ["    %fst = index.mul %step, %c8 : index", "    %fsr = index.rem %fst, %c512f : index"]
    for r in sorted({re.search(r"r(\d+)c", a).group(1) for a in accs}):
        fl += [f"    %fra{r} = index.add %fsr, %cfr{r} : index", f"    %sa{r} = vector.load %scr[%fra{r}] : view<1024xf32> -> vector<8xf32>"]
    for c in sorted({re.match(r"(\d+)r\d+(c\d+)", a).groups() for a in accs}):
        n = "".join(c)
        fl += [f"    %fca{n} = index.add %fsr, %cfr0 : index", f"    %sw{n}s = view.load %scr[%fca{n}] : view<1024xf32> -> f32", f"    %sw{n} = vector.splat %sw{n}s : vector<8xf32>"]
    ny = y
    for a, l in zip(accs, last):
        w, r, c = re.match(r"(\d+)r(\d+)(c\d+)", a).groups()
        fl += [f"    %fc{a} = vector.sitofp {l} : vector<8xi32> to vector<8xf32>", f"    %fp{a} = vector.mulf %fc{a}, %sw{w}{c} : vector<8xf32>",
               f"    %ft{a} = vector.fmaf %fp{a}, %sa{r}, %i{a} : vector<8xf32>"]
        ny = ny.replace(l + ",", f"%ft{a},", 1)
    pre = ("  %scr = buffer.view %scales[%origin] : buffer -> view<1024xf32>\n  %c512f = index.constant 512 : index\n" +
           "".join(f"  %cfr{r} = index.constant {8 * r + 16} : index\n" for r in range(4)))
    body = body + "\n".join(fl) + "\n"
    t = t[:s] + body + t[e:].replace(y, ny, 1)
    return t.replace(ZI, ZI + pre, 1)


def i8_cases(flush):
    out = []
    for mode, K, N in SHAPES:
        rows = 1024
        kn, old = f"k_{mode}_{rows}", f"g_gemm_mxfp4s_{mode}_f8_m256_rdna4"
        out.append(i8_kernel(mode, flush).replace(f'export("{old}") @{old}(', f'export("{kn}") @{kn}('))
        ps = ["w", "u"][:2 if mode == "swiglu" else 1]
        r = "check.generate.random.uniform seed(%seed)"
        decl = f"  %x = {r} range(-100 to 100) : tensor<{rows}x{K}xi8>\n" + "".join(
            f"  %{p} = {r} range(-128 to 127) : tensor<{N * K // 2}xi8>\n  %{p}s = {r} range(116 to 126) : tensor<{N * K // 32}xi8>\n" for p in ps)
        out.append(case(kn, rows, K, N, decl, f"tensor<{rows}x{K}xi8>", ", ".join(f"%{p}, %{p}s" for p in ps),
                        ", ".join(f"tensor<{N * K // 2}xi8>, tensor<{N * K // 32}xi8>" for _ in ps)))
    return out


def peaks():
    p16 = F.PEAK
    # random f16 operands: every lane its own values
    r16 = p16.replace("k_peak", "k_peak16r").replace("  %x = check.generate.fill value(0.01) : tensor<256x8xf16>",
                                                       "  %seed = check.literal value(5) : i64\n  %x = check.generate.random.uniform seed(%seed) range(-1.0 to 1.0) : tensor<256x8xf16>")
    b = PEAK8R.replace("k_peak8r", "k_peaki8r").replace("element_format=f8e4m3", "element_format=i8").replace("element_format=f8e5m2", "element_format=i8").replace("xf8E4M3", "xi8").replace("xf8E5M2", "xi8")
    b = b.replace("vector.splatf 0.0 : vector<8xf32>", "vector.splati 0 : vector<8xi32>")
    a, z = b.split("  %s01 = ")
    z, y = ("  %s01 = " + z).split("  vector.store %sum")
    b = a.replace("vector<8xf32>", "vector<8xi32>") + z.replace("vector.addf", "vector.addi").replace("vector<8xf32>", "vector<8xi32>") + \
        "  %sumf = vector.sitofp %sum : vector<8xi32> to vector<8xf32>\n  vector.store %sumf" + y
    return [p16, r16, PEAK8R, b]


if __name__ == "__main__":
    d = sys.argv[2]
    os.makedirs(d, exist_ok=True)
    for v in sys.argv[3:] or ["base"]:
        body = {"base": lambda: f16_cases(False) + peaks(), "zero": lambda: f16_cases(True), "i8": lambda: i8_cases(False), "i8fl": lambda: i8_cases(True)}[v]()
        open(os.path.join(d, "bench%s.loom" % ("" if v == "base" else "_" + v)), "w").write(F.HEAD + "\n".join(body))
