"""Horizontal fusion of two independent kernels into one launch (macropipeline co-residency, lane macropipe).

hfuse(text_a, text_b, name) takes two generated `kernel.def export(...)` texts with the same 1-D workgroup size and 2-D grids
(x, y) and returns one kernel whose grid is (max(ax, bx), ay + by). Workgroup rows are interleaved evenly (Bresenham): row y
is a B row when floor((y + 1) * by / (ay + by)) > floor(y * by / (ay + by)), so the hardware dispatcher hands out A and B
workgroups mixed in time and both stay co-resident on the SIMDs (back-to-back launches, even under command.concurrent, only
overlap in the first kernel's tail on gfx1151: lanes/macropipe microbench). Each body runs unchanged under its branch: its
SSA names get a prefix, its `kernel.workgroup.id<x|y>` become the remapped ids, and workgroups with x >= its own grid x return.
The launch arguments are A's followed by B's. Values are bit-identical to the two launches (no shared state, same per-workgroup
code); only scheduling changes.

Measured (gfx1151, 2026-12-05, T=2048, loom-benchmark): wsgu q4_k + gemm q6_k m256 8.80 ms vs 5.83 serial, wsdn q6_k + gemm 5.49 vs
5.00: a loss, because the fused kernel reserves the larger LDS and VGPR footprint (4 waves/SIMD instead of the expert kernel's 9).
Kept as a tool for partners whose footprints match; not wired into any generator default.
"""
import re


def _parts(text):
    m = re.match(r'kernel\.def export\("(\w+)"\) @\w+\((.*?)\) \{\n(.*?)\n\} launch\((.*?)\) \{\n(.*)', text, re.S)
    assert m, text[:200]
    name, cparams, cfg, lparams, body = m.groups()
    assert body.rstrip().endswith("kernel.return\n}") or body.rstrip().endswith("kernel.return\n}".strip()), body[-80:]
    body = body[:body.rindex("kernel.return")]
    mc = re.search(r"kernel\.launch\.config workgroups\((%\w+), (%\w+), (%\w+)\) workgroup_size\((%\w+), %\w+, %\w+\) : index", cfg)
    assert mc, cfg
    return dict(name=name, cparams=cparams, cfg=cfg[:mc.start()], gx=mc.group(1), gy=mc.group(2), gz=mc.group(3), wgs=mc.group(4),
                lparams=lparams, body=body)


def _pfx(s, p):
    return re.sub(r"%(\w+)", lambda m: f"%{p}{m.group(1)}", s)


def hfuse(text_a, text_b, name):
    """Returns (kernel text, launch order note). The fused kernel's config params are A's then B's (prefixed a_/b_), its launch
    params A's launch params, B's launch params, then A's and B's config params again (the body recomputes both grids)."""
    A, B = _parts(text_a), _parts(text_b)
    cps = {"a_": [x.strip() for x in A["cparams"].split(",") if x.strip()], "b_": [x.strip() for x in B["cparams"].split(",") if x.strip()]}
    cp = [_pfx(x, "a_") for x in cps["a_"]] + [_pfx(x, "b_") for x in cps["b_"]]
    kp = [_pfx(x, "ka_").replace(":", "_in:", 1) for x in cps["a_"]] + [_pfx(x, "kb_").replace(":", "_in:", 1) for x in cps["b_"]]
    kas = [f"  {v} = index.assume {v}_in [range({v}_in, 0, 1048575)] : index" for v in (x.split(":")[0].strip() for x in
           [_pfx(y, "ka_") for y in cps["a_"]] + [_pfx(y, "kb_") for y in cps["b_"]])]
    lp = [_pfx(x.strip(), "a_") for x in A["lparams"].split(",")] + [_pfx(x.strip(), "b_") for x in B["lparams"].split(",")] + kp
    g = {p: {k: "%" + p + P[k][1:] for k in ("gx", "gy", "wgs")} for P, p in ((A, "a_"), (B, "b_"))}
    k = {p: {kk: "%" + p + P[kk][1:] for kk in ("gx", "gy")} for P, p in ((A, "ka_"), (B, "kb_"))}
    out = [f'kernel.def export("{name}") @{name}({", ".join(cp)}) {{', _pfx(A["cfg"], "a_").rstrip("\n"), _pfx(B["cfg"], "b_").rstrip("\n"),
           f"  %hf_gx_lt = index.cmp ult, {g['a_']['gx']}, {g['b_']['gx']} : index",
           f"  %hf_gx = scf.select %hf_gx_lt, {g['b_']['gx']}, {g['a_']['gx']} : index",
           f"  %hf_gy = index.add {g['a_']['gy']}, {g['b_']['gy']} : index",
           "  %hf_one = index.constant 1 : index",
           f"  kernel.launch.config workgroups(%hf_gx, %hf_gy, %hf_one) workgroup_size({g['a_']['wgs']}, %hf_one, %hf_one) : index",
           f"}} launch({', '.join(lp)}) {{",
           *kas,
           _pfx(A["cfg"], "ka_").rstrip("\n"), _pfx(B["cfg"], "kb_").rstrip("\n"),
           "  %hf_one = index.constant 1 : index",
           "  %hf_x = kernel.workgroup.id<x> : index",
           "  %hf_y = kernel.workgroup.id<y> : index",
           f"  %hf_tot0 = index.add {k['ka_']['gy']}, {k['kb_']['gy']} : index",
           "  %hf_tot = index.assume %hf_tot0 [range(%hf_tot0, 1, 2097151)] : index",
           "  %hf_y1 = index.add %hf_y, %hf_one : index",
           f"  %hf_n0 = index.mul %hf_y, {k['kb_']['gy']} : index",
           f"  %hf_n1 = index.mul %hf_y1, {k['kb_']['gy']} : index",
           "  %hf_jb = index.div %hf_n0, %hf_tot : index",
           "  %hf_jb1 = index.div %hf_n1, %hf_tot : index",
           "  %hf_isb = index.cmp ugt, %hf_jb1, %hf_jb : index",
           "  %hf_isa = index.cmp ule, %hf_jb1, %hf_jb : index",
           "  %hf_ja = index.sub %hf_y, %hf_jb : index"]
    # Workgroup memory: A and B never run in the same workgroup, so each A allocation aliases a B allocation at least as large
    # (B's allocations move to the prologue); the kernel reserves max(A, B) instead of A + B.
    bodies = {"a_": _pfx(A["body"], "a_"), "b_": _pfx(B["body"], "b_")}
    al = re.compile(r"(?m)^ *(%\w+) = buffer\.alloca<workgroup> align\(\d+\) (%\w+) : buffer\n")
    def allocs(b):
        res = []
        for m in al.finditer(b):
            mc = re.search(r"(?m)^ *" + re.escape(m.group(2)) + r" = index\.constant (\d+) : offset\n", b)
            if mc:
                res.append((m.group(1), m.group(2), int(mc.group(1)), m.group(0), mc.group(0)))
        return res
    ab, bb = allocs(bodies["a_"]), allocs(bodies["b_"])
    free = sorted(bb, key=lambda r: r[2])
    for name, _sz, size, line, _c in sorted(ab, key=lambda r: -r[2]):
        fit = next((r for r in free if r[2] >= size), None)
        if fit is None:
            continue
        free.remove(fit)
        bodies["a_"] = bodies["a_"].replace(line, "")
        bodies["a_"] = re.sub(re.escape(name) + r"\b", fit[0], bodies["a_"])
    for name, szv, size, line, cline in bb:
        bodies["b_"] = bodies["b_"].replace(line, "")
        out.append(cline.rstrip("\n").replace(szv, szv + "_hf", 1))
        out.append(line.rstrip("\n").replace(szv, szv + "_hf"))
    for P, p, kk, jy, cond in ((A, "a_", k["ka_"], "%hf_ja", "%hf_isa"), (B, "b_", k["kb_"], "%hf_jb", "%hf_isb")):
        body = bodies[p]
        def wid(m, ax):
            v, src, bound = m.group(1), ("%hf_x" if ax == "x" else jy), kk["g" + ax]
            return (f"{m.group(0)[:m.start(1) - m.start(0)]}{v}_hf = index.add {src}, %hf_zero_{p} : index\n"
                    f"{m.group(0)[:m.start(1) - m.start(0)]}{v} = index.assume {v}_hf [range({v}_hf, 0, 1048575), lt({v}_hf, {bound})] : index")
        body = re.sub(r"(?m)^ *(%\w+) = kernel\.workgroup\.id<x> : index", lambda m: wid(m, "x"), body)
        body = re.sub(r"(?m)^ *(%\w+) = kernel\.workgroup\.id<y> : index", lambda m: wid(m, "y"), body)
        assert "kernel.workgroup.id" not in body
        out += [f"  %hf_xin_{p} = index.cmp ult, %hf_x, {kk['gx']} : index",
                f"  %hf_run_{p} = scalar.andi {cond}, %hf_xin_{p} : i1",
                f"  scf.if %hf_run_{p} {{",
                f"  %hf_zero_{p} = index.constant 0 : index",
                body.rstrip("\n"),
                "  }"]
    out += ["  kernel.return", "}"]
    return "\n".join(out) + "\n"
