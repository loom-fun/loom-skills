"""MV_CAT (choice decode.mv.cat): a layer's decode matrix-vector launches that read the same input with the same kernel (the gated
delta-net in_proj qkv | z | alpha | beta, attention q | k | v) become ONE launch of a row-concatenated twin of that kernel.

The twin (`<kernel>_c<n0>_<n1>_...`) has one weight and one output buffer per projection; workgroup row group g runs projection p's
rows when g lies in p's range, with the original kernel's body (same loads, same reduction order, same row rounding), so every
output value is bit-identical to the separate launches. Only the 1-token (`_r<R>`) and the 2..63-token (`_t4_r<R>`) launches are
merged; GEMM epochs keep their launches. A merged launch sits at the first member's place: the members only read the layer input.
"""
import re

LAUNCH = re.compile(r"^(?P<ind> *)kernel\.launch @(?P<k>g_mv_\w+?_(?:t4_)?r\d+)\[(?P<n>%\w+), %t\]\((?P=n), %t, %zero_i32, "
                    r"(?P<x>%\w+), (?P<w>%\w+), (?P<y>%\w+)\) : \[index, index\]\(index, index, i32, buffer, "
                    r"(?P<wt>view<\d+xi8>), buffer\)$", re.M)


def _consts(cmd):
    return {m.group(1): int(m.group(2)) for m in re.finditer(r"^ *(%\w+) = index\.constant (\d+) : index$", cmd, re.M)}


def _kernel_text(text, name):
    a = text.index(f'kernel.def export("{name}") @{name}(')
    b = text.index("  kernel.return\n}\n", a) + len("  kernel.return\n}\n")
    return text[a:b]


def cat_kernel(base, name, ns):
    """The row-concatenated twin of kernel text `base` (one weight %w and one output %y) for projections of ns rows."""
    head_end = base.index("} launch(")
    head = base[:head_end].replace(f'"{base.split(chr(34))[1]}"', f'"{name}"', 1)
    head = re.sub(r"@\w+\(%n: index", f"@{name}(%n: index", head, count=1)
    sig_end = base.index(") {\n", head_end) + len(") {\n")
    sig = base[head_end:sig_end]
    assert sig.endswith("%x: buffer, %w: buffer, %y: buffer) {\n"), sig
    k = len(ns)
    sig = sig.replace("%w: buffer, %y: buffer", ", ".join(f"%w{i}: buffer" for i in range(k)) + ", " + ", ".join(f"%y{i}: buffer" for i in range(k)))
    body = base[sig_end:base.rindex("  kernel.return\n}\n")]
    R = int(re.search(r"^  %rows_per = index\.constant (\d+) : index$", body, re.M).group(1))
    assert all(n % R == 0 for n in ns), (name, ns, R)
    lines = body.split("\n")
    keep = [l for l in lines if l.startswith("  %tokens = index.assume ")]
    rest = [l for l in lines if not (l.startswith("  %n = index.assume %n_arg") or l.startswith("  %tokens = index.assume ")
                                     or l.startswith("  %group_id = kernel.workgroup.id<y>"))]
    assert len(keep) == 1 and len(rest) == len(lines) - 3, name
    rest = "\n".join(rest)
    out = [keep[0], "  %cat_gid = kernel.workgroup.id<y> : index"]
    off, depth = 0, 0
    for i, n in enumerate(ns):
        g = n // R
        sub = re.sub(r"%w\b", f"%w{i}", re.sub(r"%y\b", f"%y{i}", rest))
        pre = (f"  %n = index.constant {n} : index\n  %cat_off{i} = index.constant {off} : index\n"
               f"  %cat_rel{i} = index.sub %cat_gid, %cat_off{i} : index\n"
               f"  %group_id = index.assume %cat_rel{i} [range(%cat_rel{i}, 0, {g - 1})] : index\n")
        if i < k - 1:
            out.append(f"  %cat_end{i} = index.constant {off + g} : index\n  %cat_in{i} = index.cmp ult, %cat_gid, %cat_end{i} : index\n"
                       f"  scf.if %cat_in{i} {{\n{pre}{sub}\n  }} else {{")
            depth += 1
        else:
            out.append(pre + sub)
        off += g
    out.append("  }" * depth)
    return head + sig + "\n".join(out) + "\n  kernel.return\n}\n"


def fuse(text):
    """Merge the same-input matvec launches of every layer; returns (text, merged launch count)."""
    a = text.index("command.def ")
    a = text.rfind("\n", 0, a) + 1
    kernels, progs = text[:a], text[a:]
    made, merged = {}, 0
    out = []
    for cmd in re.split(r"(?=^command\.def )", progs, flags=re.M):
        consts = _consts(cmd)
        chunks = re.split(r"(?=^  // ---- layer )", cmd, flags=re.M)
        for ci, ch in enumerate(chunks):
            groups = {}
            for m in LAUNCH.finditer(ch):
                prev = ch[:m.start()].rstrip("\n").rsplit("\n", 1)[-1].strip()
                t4 = "_t4_" in m.group("k")
                if prev != ("} else {" if t4 else "scf.if %single {") or m.group("n") not in consts:
                    continue
                groups.setdefault((m.group("k"), m.group("x")), []).append(m)
            edits = []
            for (kname, x), ms in groups.items():
                if len(ms) < 2:
                    continue
                ns = [consts[m.group("n")] for m in ms]
                cname = f"{kname}_c" + "_".join(map(str, ns))
                if cname not in made:
                    made[cname] = cat_kernel(_kernel_text(kernels, kname), cname, ns)
                tot = sum(ns)
                ind = ms[0].group("ind")
                ws = ", ".join(m.group("w") for m in ms)
                ys = ", ".join(m.group("y") for m in ms)
                wts = ", ".join(m.group("wt") for m in ms)
                yts = ", ".join("buffer" for _ in ms)
                line = (f"{ind}%ncat_{ci}_{len(edits)} = index.constant {tot} : index\n"
                        f"{ind}kernel.launch @{cname}[%ncat_{ci}_{len(edits)}, %t](%ncat_{ci}_{len(edits)}, %t, %zero_i32, {x}, {ws}, {ys}) : "
                        f"[index, index](index, index, i32, buffer, {wts}, {yts})")
                edits.append((ms[0].start(), ms[0].end(), line))
                edits += [(m.start(), m.end() + 1, None) for m in ms[1:]]
                merged += len(ms) - 1
            for s, e, line in sorted(edits, reverse=True):
                ch = ch[:s] + (line if line is not None else "") + ch[e:]
            chunks[ci] = ch
        out.append("".join(chunks))
    kernels += "".join("\n" + made[c] for c in sorted(made))
    return kernels + "".join(out), merged
