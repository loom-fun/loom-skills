"""view_lint.py: static check that kernels read a shared buffer with the record layout its writers use (no GPU, seconds).

Rung 1 of the kernel debugging ladder (loom-kb topic/kernel-debug.md). A command program passes one buffer to many
kernels and each kernel declares its own `buffer.view` of it. The compiler checks each kernel alone, so a kernel that
reads [tokens]x2 records from a buffer its producer writes as [tokens]x4 records compiles, runs, and reads the wrong
rows (that bug was found the slow way, by an in-model A/B with dead rows).

The lint maps every kernel.launch argument of every command program to the kernel's parameter and collects the
record views each kernel takes of it: zero-offset views whose leading dim is dynamic ([%n]x...) and that have at least
one more dim (1-d views are flat and carry no record structure). A view is a writer if a store or atomic goes through
it. It reports every reader whose record size (bytes per leading index) matches no writer of that buffer in the same
command program. Buffers no kernel in the program writes are checked reader against reader with --strict.

usage: python view_lint.py PROGRAM.loom [--strict] [--all]   (exit 1 on a finding)
"""
import argparse
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loom_interp as LI  # noqa: E402

_ES = {"f32": 4, "f16": 2, "bf16": 2, "f64": 8, "i8": 1, "i16": 2, "i32": 4, "i64": 8, "u8": 1, "u32": 4}
_STORES = ("view.store", "vector.store", "view.atomic.rmw", "vector.fragment.store")


def record_bytes(dims, et):
    if len(dims) < 2 or not dims[0].startswith("%") or et not in _ES:
        return None
    n = _ES[et]
    for d in dims[1:]:
        if d.startswith("%"):
            return None
        n *= int(d)
    return n


def kernel_views(kop):
    """(params, {param: [(record bytes, view text, line, is_write)]}) for a kernel's zero-offset record views."""
    params = [p.split(":")[0].strip() for p in LI.split_top(re.match(r"\}\s*launch\((.*)\)\s*\{", kop.headers[1]).group(1))]
    zeros, views, written = set(), {}, set()

    def walk(ops):
        for o in ops:
            if o.name == "index.constant" and o.res and re.match(r"0\s*:\s*offset", o.rest.strip()):
                zeros.add(o.res[0])
            elif o.name == "buffer.view" and o.res:
                m = re.match(r"(%\S+)\[(\S+)\]\s*:\s*buffer\s*->\s*(view<.*>)\s*$", o.rest)
                if m and m.group(1) in params:
                    try:
                        dims, et = LI.split_view_type(m.group(3))
                    except LI.Unsupported:
                        dims = None
                    if dims is not None:
                        views[o.res[0]] = (m.group(1), m.group(2), dims, et, m.group(3), o.line)
            elif o.name in _STORES:
                m = re.search(r",\s*(%[\w.$-]+)\[", o.rest)
                if m:
                    written.add(m.group(1))
            for r in o.regions:
                walk(r)
    if len(kop.regions) > 1:
        walk(kop.regions[1])
    out = defaultdict(list)
    for name, (param, off, dims, et, text, line) in views.items():
        rb = record_bytes(dims, et)
        if off in zeros and rb is not None:
            out[param].append((rb, text, line, name in written))
    return params, out


def lint(text):
    mod = LI.Module(text)
    kinfo = {n: kernel_views(k) for n, k in mod.kernels.items() if len(k.regions) > 1}
    uses = defaultdict(list)   # (command, buffer) -> [(record bytes, kernel, view, line, is_write)]
    top = LI.parse_ops(mod_logical(text) + [(0, "}")], 0, 10 ** 9)[0]
    for op in top:
        if op.name != "command.def":
            continue
        cname = re.search(r"@([\w.$-]+)", op.rest).group(1)

        def walk(ops):
            for o in ops:
                if o.name == "kernel.launch":
                    m = re.match(r"@([\w.$-]+)\[(.*?)\]\((.*?)\)", o.rest)
                    if m and m.group(1) in kinfo:
                        params, views = kinfo[m.group(1)]
                        for arg, p in zip(LI.split_top(m.group(3)), params):
                            for rb, v, line, w in views.get(p, []):
                                uses[(cname, arg)].append((rb, m.group(1), v, line, w))
                for r in o.regions:
                    walk(r)
        walk(op.regions[0] if op.regions else [])
    return uses


def mod_logical(text):
    logical, cur, depth = [], None, 0
    for n, raw in enumerate(text.splitlines(), 1):
        t = LI._strip_comment(raw).rstrip()
        cur = (n, t) if cur is None else (cur[0], cur[1] + " " + t.strip())
        depth += t.count("(") - t.count(")")
        if depth <= 0:
            logical.append(cur)
            cur, depth = None, 0
    return logical


def findings(uses, strict=False):
    """[(command, buffer, message lines)] for readers whose record size matches no writer."""
    out, seen = [], set()
    for (cmd, buf), us in sorted(uses.items()):
        wsizes = {u[0] for u in us if u[4]}
        if wsizes:
            bad = [u for u in us if not u[4] and u[0] not in wsizes]
            ref = [u for u in us if u[4]]
        elif strict:
            sizes = defaultdict(list)
            for u in us:
                sizes[u[0]].append(u)
            if len(sizes) < 2:
                continue
            major = max(sizes, key=lambda s: len(sizes[s]))
            bad = [u for u in us if u[0] != major]
            ref = sizes[major]
        else:
            continue
        if not bad:
            continue
        key = (buf, tuple(sorted({(u[0], u[1]) for u in bad})))
        if key in seen:
            continue
        seen.add(key)
        lines = [f"MISMATCH {buf} (command @{cmd}): read as {sorted({u[0] for u in bad})} B records, "
                 f"{'written' if wsizes else 'read by most kernels'} as {sorted({u[0] for u in ref})} B records"]
        for rb, k, v, line, w in sorted(set(bad))[:6]:
            lines.append(f"  reader  {rb:>7} B  @{k}  {v}  (line {line})")
        for rb, k, v, line, w in sorted(set(ref))[:4]:
            lines.append(f"  {'writer' if w else 'reader'}  {rb:>7} B  @{k}  {v}  (line {line})")
        out.append((cmd, buf, lines))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("program")
    ap.add_argument("--strict", action="store_true", help="also compare readers of buffers no kernel in the program writes")
    ap.add_argument("--all", action="store_true", help="list every checked buffer")
    a = ap.parse_args(argv)
    uses = lint(open(a.program).read())
    fs = findings(uses, a.strict)
    for _, _, lines in fs:
        print("\n".join(lines))
    if a.all:
        for (cmd, buf), us in sorted(uses.items()):
            print(f"checked {buf} (@{cmd}): {sorted({u[0] for u in us})} B, {len(us)} views")
    print(f"{len(fs)} finding(s) over {len(uses)} buffer uses with record views")
    return 1 if fs else 0


if __name__ == "__main__":
    sys.exit(main())
