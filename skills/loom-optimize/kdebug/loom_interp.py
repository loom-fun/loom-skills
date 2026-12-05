"""loom_interp.py: run Loom IR kernels on the host (numpy, no GPU) with memory checks.

Rung 2 of the kernel debugging ladder (loom-kb topic/kernel-debug.md). It executes the SAME kernel text the
generator emits, every lane of every workgroup in lockstep, in the IR's own operation order and dtypes, and records
every memory access. On top of plain execution it reports:
  - races: two lanes touching the same byte, at least one writing, with no workgroup barrier (same workgroup) or grid
    barrier (atomic arrive/acquire-wait, different workgroups) between them;
  - out-of-bounds view accesses (index outside the view's dims, or bytes outside the buffer);
  - violated `index.assume` / `scalar.assume` facts (the compiler optimizes on them; a false fact is undefined behavior);
  - coverage of every buffer a kernel writes: bytes written 0 / 1 / >1 times (an output tile nobody writes, or two
    workgroups writing the same row);
  - spin loops that never finish (grid barrier counts that do not add up).
It also runs check.case records (check.literal / check.file.read.npy / check.generate.fill|iota / kernel.launch /
check.expect.approximate|bitwise / check.file.write.npy), so the kernel tests that loom-test runs on the GPU run here
unchanged, and it can dump any SSA value of a launch (--dump %name) for stage bisection.

Numerics: f32/f16 arithmetic is IEEE in numpy, in IR order. Differences from the GPU: approximate (<afn>) math is
computed exactly, subgroup/workgroup reductions use a butterfly tree, fma is computed in f64 then rounded. With
--promote f64 all float arithmetic runs in f64 and only stores round to the buffer's type: a difference between two
kernel variants that survives --promote is math (a lost or changed term), one that vanishes is rounding/order.

Not supported (raises Unsupported naming the op): WMMA fragments (vector.mma, vector.fragment*), strided-layout views.

usage:
  python loom_interp.py test FILE.loom [--case @name] [--promote f64] [--subgroup 32] [--dump-dir DIR] [--json OUT]
  python loom_interp.py ops FILE.loom            # which ops the file uses that the interpreter does not support
"""
import argparse
import json
import os
import re
import sys

import numpy as np

SUBGROUP = 32
MAX_SPIN = 4096


class Unsupported(Exception):
    pass


class KernelFault(Exception):
    pass


# ----------------------------------------------------------------------------------------------------------- parsing
class Op:
    __slots__ = ("res", "name", "attr", "rest", "regions", "line", "headers", "end")

    def __init__(self, res, name, attr, rest, line):
        self.res, self.name, self.attr, self.rest, self.line = res, name, attr, rest, line
        self.regions, self.headers, self.end = [], [], line

    def __repr__(self):
        return f"Op({self.name} line {self.line})"


_OP_RE = re.compile(r"^(?:(%[\w.$-]+(?:\s*,\s*%[\w.$-]+)*)\s*=\s*)?([a-z_][\w]*(?:\.[a-z_][\w]*)+)(<[^>]*>)?\s*(.*)$")


def _strip_comment(s):
    i = s.find("//")
    return s if i < 0 else s[:i]


def parse_ops(lines, i, n):
    """Parse statements until a closing brace line; returns (ops, index of the closing line)."""
    ops = []
    while i < n:
        ln, raw = lines[i]
        raw = _strip_comment(raw).strip()
        if not raw:
            i += 1
            continue
        if raw.startswith("}"):
            return ops, i
        m = _OP_RE.match(raw)
        if not m:
            m = re.match(r"^()()()(.*)$", raw)
        res = [r.strip() for r in m.group(1).split(",")] if m.group(1) else []
        op = Op(res, m.group(2) or "?", (m.group(3) or "")[1:-1], m.group(4), ln)
        i += 1
        if raw.endswith("{"):
            op.headers.append(raw)
            while True:
                body, j = parse_ops(lines, i, n)
                op.regions.append(body)
                close = _strip_comment(lines[j][1]).strip()
                i = j + 1
                op.end = lines[j][0]
                if close.endswith("{") and close != "}":
                    op.headers.append(close)
                    continue
                break
        ops.append(op)
    return ops, i


class Module:
    def __init__(self, text):
        logical, cur, depth = [], None, 0
        for n, raw in enumerate(text.splitlines(), 1):   # join statements whose parentheses span lines
            t = _strip_comment(raw).rstrip()
            if cur is None:
                cur = (n, t)
            else:
                cur = (cur[0], cur[1] + " " + t.strip())
            depth += t.count("(") - t.count(")")
            if depth <= 0:
                logical.append(cur)
                cur, depth = None, 0
        if cur is not None:
            logical.append(cur)
        top, _ = parse_ops(logical + [(0, "}")], 0, len(logical) + 1)
        self.kernels, self.funcs, self.cases = {}, {}, {}
        for op in top:
            sym = re.search(r"@([\w.$-]+)", op.rest)
            if op.name == "kernel.def":
                self.kernels[sym.group(1)] = op
            elif op.name == "func.def":
                self.funcs[sym.group(1)] = op
            elif op.name == "check.case":
                self.cases[sym.group(1)] = op


# ------------------------------------------------------------------------------------------------------------- types
_DT = {"f32": np.float32, "f16": np.float16, "f64": np.float64, "bf16": None, "i1": np.bool_, "i8": np.int8,
       "i16": np.int16, "i32": np.int32, "i64": np.int64, "index": np.int64, "offset": np.int64, "u8": np.uint8,
       "u32": np.uint32}


def scalar_dtype(t):
    t = t.strip()
    if t not in _DT or _DT[t] is None:
        raise Unsupported(f"type {t}")
    return _DT[t]


def parse_vec(t):
    """'vector<8xf32>' -> (8, 'f32'); 'vector<4x4xi32>' -> (16, 'i32') (row-major, flat); 'f32' -> (None, 'f32')."""
    t = t.strip()
    m = re.match(r"vector<((?:\d+x)+)(\w+)>$", t)
    if m:
        return int(np.prod([int(d) for d in m.group(1).rstrip("x").split("x")])), m.group(2)
    return None, t


def split_top(s, sep=","):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "<([{":
            depth += 1
        elif ch in ">)]}":
            depth -= 1
        if ch == sep and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def split_view_type(t):
    """'view<[%tokens]x8256xf16>' -> (['%tokens', '8256'], 'f16')."""
    m = re.match(r"view<(.*)>$", t.strip())
    if not m:
        raise Unsupported(f"view type {t}")
    body = m.group(1)
    if "," in body:
        raise Unsupported(f"strided/encoded view type {t}")
    parts, cur, depth = [], "", 0
    for ch in body:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        if ch == "x" and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    return [p.strip("[]") for p in parts[:-1]], parts[-1]


# ------------------------------------------------------------------------------------------------------------ memory
class Buffer:
    __slots__ = ("name", "data", "kind", "id", "shape", "et")

    def __init__(self, name, data, kind="global"):
        self.name, self.data, self.kind = name, data, kind


class BufRef:
    """A buffer value: the buffer plus a per-lane byte base (workgroup allocas give each workgroup its own slice)."""
    __slots__ = ("buf", "base")

    def __init__(self, buf, base):
        self.buf, self.base = buf, base


class View:
    __slots__ = ("buf", "off", "dims", "dt", "tname", "line")

    def __init__(self, buf, off, dims, tname, line):
        self.buf, self.off, self.dims, self.tname, self.line = buf, off, dims, tname, line
        self.dt = scalar_dtype(tname)


class Report:
    def __init__(self, limit=20):
        self.limit = limit
        self.items = {}

    def add(self, kind, msg):
        lst = self.items.setdefault(kind, [])
        if len(lst) < self.limit:
            lst.append(msg)
        self.items.setdefault("_counts", {}).setdefault(kind, 0)
        self.items["_counts"][kind] += 1

    def count(self, kind):
        return self.items.get("_counts", {}).get(kind, 0)


# --------------------------------------------------------------------------------------------------------- execution
class Launch:
    """One kernel launch: every lane of every workgroup as one numpy lane axis."""

    def __init__(self, mod, kop, args, report, promote=None, subgroup=SUBGROUP, dumps=None, tag=""):
        self.mod, self.kop, self.report, self.promote, self.sg, self.tag = mod, kop, report, promote, subgroup, tag
        self.dumps, self.dumped = set(dumps or ()), {}
        hdr = kop.headers[0]
        dparams = re.match(r"kernel\.def[^@]*@[\w.$-]+\((.*?)\)\s*\{", hdr).group(1)
        lparams = re.match(r"\}\s*launch\((.*)\)\s*\{", kop.headers[1]).group(1)
        self.dnames = [p.split(":")[0].strip() for p in split_top(dparams)] if dparams.strip() else []
        self.lnames = [p.split(":")[0].strip() for p in split_top(lparams)]
        self.ltypes = [p.split(":", 1)[1].strip() for p in split_top(lparams)]
        self.args = args
        self.writes_seen = set()
        self.access = []   # (buf, byte0 [n], nbytes, lanes [n], write, bar [n], arr [n], wait [n], line)

    # -- grid
    def grid(self, dvals):
        env = dict(zip(self.dnames, [np.array([v], np.int64) for v in dvals]))
        self.N, self.wg_size, self.nwg = 1, 1, 1
        self.mask = np.ones(1, bool)
        self.lane = np.zeros(1, np.int64)
        for op in self.kop.regions[0]:
            if op.name == "kernel.launch.config":
                m = re.match(r"workgroups\((.*?)\)\s*workgroup_size\((.*?)\)", op.rest)
                wg = [int(env[a.strip()][0]) for a in m.group(1).split(",")]
                ws = [int(env[a.strip()][0]) for a in m.group(2).split(",")]
                self.wg_dims, self.ws_dims = wg, ws
                return wg[0] * wg[1] * wg[2], ws[0] * ws[1] * ws[2]
            self.exec_op(op, env)
        raise KernelFault("no kernel.launch.config")

    def run(self, dvals, lvals):
        nwg, ws = self.grid(dvals)
        self.nwg, self.wg_size, self.N = nwg, ws, nwg * ws
        n = self.N
        self.lane = np.arange(n, dtype=np.int64)
        self.wg = self.lane // ws
        self.bar = np.zeros(n, np.int64)
        self.arr_wg = np.zeros(nwg, np.int64)      # release-arrives each workgroup has done
        self.H = [np.zeros(nwg, np.int64)]          # vector clocks: row r = the arrive count of every workgroup it acquired
        self.vrow = np.zeros(n, np.int64)           # per lane: its workgroup's current vector-clock row
        self.sync_hist = {}                         # atomic location -> [(value after, workgroup, its arrive count)]
        self.load_override = None
        self.acq = {}                               # lane -> (location, value) of its last acquire load
        env = {}
        for nm, ty, v in zip(self.lnames, self.ltypes, lvals):
            if isinstance(v, Buffer) and ty.startswith("view<"):
                dims, et = split_view_type(ty)
                env[nm] = View(v, np.zeros(1, np.int64), [int(d) for d in dims], et, 0)
            elif isinstance(v, Buffer):
                env[nm] = BufRef(v, np.zeros(1, np.int64))
            else:
                env[nm] = np.array([v], scalar_dtype(ty) if ty in _DT else np.int64)
        self.exec_region(self.kop.regions[1], env, np.ones(n, bool))
        return env

    # -- helpers
    def val(self, tok, env, ty=None):
        tok = tok.strip()
        if tok.startswith("%"):
            if tok not in env:
                raise KernelFault(f"undefined {tok}")
            return env[tok]
        if ty is None:
            ty = "index"
        dt = scalar_dtype(ty)
        if tok in ("true", "false"):
            return np.array([tok == "true"])
        return np.array([float(tok) if dt in (np.float32, np.float16, np.float64) else int(tok)], dt)

    def fdt(self, t):
        dt = scalar_dtype(t)
        if self.promote and dt in (np.float32, np.float16):
            return np.float64
        return dt

    def cast(self, a, t):
        return np.asarray(a).astype(self.fdt(t))

    def bind(self, op, env, vals):
        if len(vals) != len(op.res):
            raise KernelFault(f"line {op.line}: {op.name} gives {len(vals)} results for {len(op.res)}")
        for r, v in zip(op.res, vals):
            env[r] = v
            if r in self.dumps:
                self.dumped[r] = self.full(v)

    def full(self, v):
        if isinstance(v, np.ndarray):
            return np.broadcast_to(v, (self.N,) + v.shape[1:]).copy() if v.shape[0] == 1 else v.copy()
        return v

    def merge(self, cond, a, b):
        if isinstance(a, (View, BufRef)):
            return a
        c = cond if np.ndim(a) <= 1 and np.ndim(b) <= 1 else cond[:, None]
        return np.where(c, a, b).astype(np.result_type(a, b))

    # -- regions
    def exec_region(self, ops, env, mask):
        for op in ops:
            if op.name in ("scf.yield", "scf.condition", "func.return", "kernel.return"):
                return op
            self.exec_op(op, env, mask)
        return None

    def yields(self, term, env):
        if term is None or not term.rest.strip():
            return []
        vals = term.rest.split(":")[0]
        return [self.val(v, env) for v in split_top(vals)]

    def exec_op(self, op, env, mask=None):
        if mask is None:
            mask = self.mask
        fn = getattr(self, "op_" + op.name.replace(".", "_"), None)
        if fn is None:
            raise Unsupported(f"line {op.line}: {op.name}")
        try:
            fn(op, env, mask)
        except (Unsupported, KernelFault):
            raise
        except Exception as e:   # noqa: BLE001
            raise KernelFault(f"line {op.line} ({op.name}): {type(e).__name__}: {e}") from e

    # -- control flow
    def op_scf_if(self, op, env, mask):
        cond = np.broadcast_to(self.val(op.rest.split()[0], env), mask.shape)
        branches = [(op.regions[0], mask & cond)] + ([(op.regions[1], mask & ~cond)] if len(op.regions) > 1 else [])
        ys = []
        for region, m in branches:
            if m.any() or (op.res and not ys and region is branches[-1][0]):
                e = dict(env)
                ys.append((m, self.yields(self.exec_region(region, e, m), e)))
        if op.res:
            if len(ys) == 1:
                self.bind(op, env, ys[0][1])
            else:
                self.bind(op, env, [self.merge(cond, a, b) for a, b in zip(ys[0][1], ys[1][1])])

    def op_scf_select(self, op, env, mask):
        c, x, y = (self.val(t, env) for t in split_top(op.rest.rsplit(":", 1)[0]))
        self.bind(op, env, [self.merge(c, x, y)])

    def op_scf_for(self, op, env, mask):
        m = re.match(r"(%[\w.$-]+)\s*=\s*\[(\S+)\s+to\s+(\S+)\s+step\s+(\S+)\]\s*(?:\((.*?)\))?\s*(?:->.*)?\{$", op.headers[0].split("scf.for", 1)[1].strip())
        if not m:
            raise Unsupported(f"line {op.line}: scf.for form")
        iv, lb, ub, st = m.group(1), self.val(m.group(2), env), self.val(m.group(3), env), self.val(m.group(4), env)
        carried = []
        if m.group(5):
            for p in split_top(m.group(5)):
                nm, rhs = p.split("=", 1)
                carried.append((nm.strip(), self.full(self.val(rhs.split(":")[0], env))))
        cur = np.broadcast_to(lb, mask.shape).astype(np.int64).copy()
        vals = [c for _, c in carried]
        it = 0
        while True:
            active = mask & (cur < ub)
            if not active.any():
                break
            e = dict(env)
            e[iv] = cur.copy()
            for (nm, _), v in zip(carried, vals):
                e[nm] = v
            term = self.exec_region(op.regions[0], e, active)
            ys = self.yields(term, e)
            vals = [self.merge(active, y, v) for y, v in zip(ys, vals)]
            cur = np.where(active, cur + st, cur)
            it += 1
            if it > 1 << 20:
                raise KernelFault(f"line {op.line}: loop does not terminate")
        self.bind(op, env, vals)

    def op_scf_while(self, op, env, mask):
        m = re.match(r"scf\.while\((.*?)\)", op.headers[0].split("=", 1)[1].strip())
        inits = []
        for p in split_top(m.group(1)):
            nm, rhs = p.split("=", 1)
            inits.append((nm.strip(), self.full(self.val(rhs.split(":")[0], env))))
        dm = re.search(r"do\((.*?)\)", op.headers[1])
        dnames = [p.split(":")[0].strip() for p in split_top(dm.group(1))] if dm and dm.group(1).strip() else []
        vals = [v for _, v in inits]
        active = mask.copy()
        out = None
        spin = any(o.name == "view.atomic.load" for o in op.regions[0])
        for it in range(MAX_SPIN if spin else 1 << 20):
            e = dict(env)
            for (nm, _), v in zip(inits, vals):
                e[nm] = v
            term = self.exec_region(op.regions[0], e, active)
            parts = split_top(term.rest.split(":")[0])
            c = np.broadcast_to(self.val(parts[0], e), active.shape)
            fwd = [self.full(self.val(p, e)) for p in parts[1:]]
            out = fwd if out is None else [self.merge(active, f, o) for f, o in zip(fwd, out)]
            active = active & c
            if not active.any():
                break
            e2 = dict(env)
            for nm, v in zip(dnames, fwd):
                e2[nm] = v
            ys = self.yields(self.exec_region(op.regions[1], e2, active), e2)
            vals = [self.merge(active, y, v) for y, v in zip(ys, vals)]
        else:
            lanes = np.nonzero(active)[0]
            self.report.add("deadlock", f"{self.tag} line {op.line}: spin loop still waiting after {MAX_SPIN} rounds in "
                                        f"{len(lanes)} lanes (workgroups {sorted(set((lanes // self.wg_size).tolist()))[:8]})")
            raise KernelFault(f"line {op.line}: spin loop never finished (grid barrier never released)")
        if spin:
            self._spin_acquire(op, env, mask, inits, vals)
        self.bind(op, env, out)

    def op_func_call(self, op, env, mask):
        m = re.match(r"@([\w.$-]+)\((.*?)\)", op.rest)
        f = self.mod.funcs.get(m.group(1))
        if f is None:
            raise KernelFault(f"line {op.line}: no func @{m.group(1)}")
        pm = re.match(r"func\.def[^@]*@[\w.$-]+\((.*?)\)", f.headers[0])
        names = [p.split(":")[0].strip() for p in split_top(pm.group(1))]
        e = {k: v for k, v in env.items() if not k.startswith("%")}
        for nm, a in zip(names, split_top(m.group(2))):
            e[nm] = self.val(a, env)
        term = self.exec_region(f.regions[0], e, mask)
        self.bind(op, env, self.yields(term, e))

    # -- constants, ids, assumptions
    def op_index_constant(self, op, env, mask):
        v, t = op.rest.rsplit(":", 1)
        self.bind(op, env, [np.array([int(v)], np.int64)])

    def op_scalar_constant(self, op, env, mask):
        v, t = op.rest.rsplit(":", 1)
        t = t.strip()
        dt = self.fdt(t)
        x = float(v) if dt in (np.float32, np.float16, np.float64) else (v.strip() == "true" if dt == np.bool_ else int(v))
        self.bind(op, env, [np.array([x], dt)])

    def _splat(self, op, env, mask):
        v, t = op.rest.rsplit(":", 1)
        n, et = parse_vec(t)
        src = v.strip()
        x = self.val(src, env) if src.startswith("%") else np.array([float(src) if "f" in et else int(src)], self.fdt(et))
        self.bind(op, env, [np.repeat(np.asarray(x).astype(self.fdt(et))[:, None], n, 1)])

    op_vector_splat = op_vector_splatf = op_vector_splati = _splat

    def _axis(self, flat, dims, attr):
        x = flat % dims[0]
        if attr == "x":
            return x
        y = (flat // dims[0]) % dims[1]
        return y if attr == "y" else flat // (dims[0] * dims[1])

    def op_kernel_workgroup_id(self, op, env, mask):
        self.bind(op, env, [self._axis(self.wg, self.wg_dims, op.attr or "x")])

    def op_kernel_workitem_id(self, op, env, mask):
        self.bind(op, env, [self._axis(self.lane % self.wg_size, self.ws_dims, op.attr or "x")])

    def op_kernel_subgroup_id(self, op, env, mask):
        self.bind(op, env, [(self.lane % self.wg_size) // self.sg])

    def op_kernel_subgroup_lane_id(self, op, env, mask):
        self.bind(op, env, [self.lane % self.sg])

    def _assume(self, op, env, mask):
        src = op.rest.split()[0]
        v = self.val(src, env)
        facts = re.search(r"\[(.*)\]", op.rest).group(1)
        vv = np.broadcast_to(v, mask.shape)
        for f in split_top(facts):
            fm = re.match(r"(\w+)\((.*)\)", f.strip())
            kind, a = fm.group(1), split_top(fm.group(2))
            if kind == "range":
                lo, hi = self.val(a[1], env), self.val(a[2], env)
                bad = mask & ((vv < lo) | (vv > hi))
            elif kind == "lt":
                bad = mask & ~(vv < self.val(a[1], env))
            elif kind == "multiple_of":
                bad = mask & (vv % self.val(a[1], env) != 0)
            else:
                continue
            if bad.any():
                i = int(np.nonzero(bad)[0][0])
                self.report.add("assume", f"{self.tag} line {op.line}: {f.strip()} false in {int(bad.sum())} lanes "
                                          f"(first: workgroup {i // self.wg_size} lane {i % self.wg_size}, value {int(vv[i])})")
        self.bind(op, env, [v])

    op_index_assume = op_scalar_assume = _assume

    # -- index / integer arithmetic
    def _bin(self, f):
        def run(op, env, mask):
            a = split_top(op.rest.rsplit(":", 1)[0])
            t = op.rest.rsplit(":", 1)[1].strip()
            x, y = self.val(a[0], env, t), self.val(a[1], env, t)
            self.bind(op, env, [f(x, y, t)])
        return run

    def __getattr__(self, name):
        table = {
            "index_add": lambda x, y, t: x + y, "index_sub": lambda x, y, t: x - y, "index_mul": lambda x, y, t: x * y,
            "index_div": lambda x, y, t: x // y, "index_rem": lambda x, y, t: x % y,
            "index_min": lambda x, y, t: np.minimum(x, y), "index_max": lambda x, y, t: np.maximum(x, y),
            "scalar_addi": lambda x, y, t: self._wrap(x + y, t), "scalar_subi": lambda x, y, t: self._wrap(x - y, t),
            "scalar_muli": lambda x, y, t: self._wrap(x.astype(np.int64) * y, t),
            "scalar_divsi": lambda x, y, t: (np.trunc(x / y)).astype(x.dtype),
            "scalar_divui": lambda x, y, t: (self._u(x, t) // self._u(y, t)).astype(x.dtype),
            "scalar_remui": lambda x, y, t: (self._u(x, t) % self._u(y, t)).astype(x.dtype),
            "scalar_remsi": lambda x, y, t: np.fmod(x, y).astype(x.dtype),
            "scalar_andi": lambda x, y, t: x & y, "scalar_ori": lambda x, y, t: x | y, "scalar_xori": lambda x, y, t: x ^ y,
            "scalar_shli": lambda x, y, t: self._wrap(x.astype(np.int64) << y.astype(np.int64), t),
            "scalar_shrui": lambda x, y, t: (x.astype(np.int64) & ((1 << (8 * np.dtype(scalar_dtype(t)).itemsize)) - 1)) >> y.astype(np.int64),
            "scalar_maxsi": lambda x, y, t: np.maximum(x, y), "scalar_minsi": lambda x, y, t: np.minimum(x, y),
            "scalar_minui": lambda x, y, t: np.minimum(x.astype(np.uint64), y.astype(np.uint64)).astype(x.dtype),
            "scalar_addf": lambda x, y, t: (x + y).astype(self.fdt(t)), "scalar_subf": lambda x, y, t: (x - y).astype(self.fdt(t)),
            "scalar_mulf": lambda x, y, t: (x * y).astype(self.fdt(t)), "scalar_divf": lambda x, y, t: (x / y).astype(self.fdt(t)),
            "scalar_maxnumf": lambda x, y, t: np.fmax(x, y), "scalar_minnumf": lambda x, y, t: np.fmin(x, y),
        }
        if name.startswith("op_") and name[3:] in table:
            return self._bin(table[name[3:]])
        vec = {"vector_addf": np.add, "vector_subf": np.subtract, "vector_mulf": np.multiply, "vector_divf": np.divide,
               "vector_andi": np.bitwise_and, "vector_ori": np.bitwise_or, "vector_addi": np.add, "vector_subi": np.subtract,
               "vector_shli": np.left_shift, "vector_shrui": None, "vector_maxnumf": np.fmax, "vector_minnumf": np.fmin}
        if name.startswith("op_") and name[3:] in vec:
            f = vec[name[3:]]

            def run(op, env, mask, f=f, nm=name[3:]):
                a = split_top(op.rest.rsplit(":", 1)[0])
                t = op.rest.rsplit(":", 1)[1].strip()
                n, et = parse_vec(t)
                x, y = self.val(a[0], env), self.val(a[1], env)
                if nm == "vector_shrui":
                    bits = 8 * np.dtype(scalar_dtype(et)).itemsize
                    r = (x.astype(np.int64) & ((1 << bits) - 1)) >> y.astype(np.int64)
                else:
                    r = f(x, y)
                self.bind(op, env, [np.asarray(r).astype(self.fdt(et))])
            return run
        un = {"scalar_negf": np.negative, "scalar_absf": np.abs, "vector_absf": np.abs, "scalar_expf": np.exp,
              "vector_expf": np.exp, "scalar_sqrtf": np.sqrt, "scalar_logf": np.log, "scalar_sinf": np.sin,
              "scalar_cosf": np.cos, "scalar_rsqrtf": lambda x: 1.0 / np.sqrt(x),
              "scalar_logisticf": lambda x: 1.0 / (1.0 + np.exp(-x)), "vector_logisticf": lambda x: 1.0 / (1.0 + np.exp(-x)),
              "scalar_siluf": lambda x: x / (1.0 + np.exp(-x)), "vector_siluf": lambda x: x / (1.0 + np.exp(-x)),
              "scalar_softplusf": lambda x: np.logaddexp(0.0, x),
              "scalar_roundf": np.round, "vector_roundf": np.round}
        if name.startswith("op_") and name[3:] in un:
            f = un[name[3:]]

            def run(op, env, mask, f=f):
                src, t = op.rest.rsplit(":", 1)
                n, et = parse_vec(t)
                x = self.val(src.split()[0], env)
                with np.errstate(all="ignore"):
                    r = f(x.astype(np.float64)) if self.fdt(et) == np.float64 or et != "f16" else f(x.astype(np.float32))
                self.bind(op, env, [np.asarray(r).astype(self.fdt(et))])
            return run
        raise AttributeError(name)

    def _u(self, x, t):
        bits = 8 * np.dtype(scalar_dtype(t)).itemsize
        return x.astype(np.int64) & ((1 << bits) - 1) if bits < 64 else x.astype(np.uint64)

    def _wrap(self, x, t):
        dt = scalar_dtype(t)
        if dt == np.int64:
            return x.astype(np.int64)
        return x.astype(np.int64).astype(dt)

    def op_index_madd(self, op, env, mask):
        a = split_top(op.rest.rsplit(":", 1)[0])
        x, y, z = (self.val(t, env) for t in a)
        self.bind(op, env, [x * y + z])

    def op_index_scale(self, op, env, mask):
        a = split_top(op.rest.split(":")[0])
        self.bind(op, env, [self.val(a[0], env) * self.val(a[1], env)])

    def op_index_cast(self, op, env, mask):
        m = re.match(r"(%\S+)\s*:\s*(\w+)\s+to\s+(\w+)", op.rest)
        x = self.val(m.group(1), env)
        self.bind(op, env, [x.astype(scalar_dtype(m.group(3)))])

    def _cmp(self, x, y, pred):
        return {"eq": x == y, "ne": x != y, "slt": x < y, "sle": x <= y, "sgt": x > y, "sge": x >= y,
                "ult": x < y, "ule": x <= y, "ugt": x > y, "uge": x >= y,
                "oeq": x == y, "one": (x != y) & ~np.isnan(x) & ~np.isnan(y), "olt": x < y, "ole": x <= y,
                "ogt": x > y, "oge": x >= y, "une": x != y, "ueq": x == y, "ord": ~np.isnan(x) & ~np.isnan(y),
                "uno": np.isnan(x) | np.isnan(y)}[pred]

    def _cmpop(self, op, env, mask):
        pred, rest = op.rest.split(None, 1)
        a = split_top(rest.split(":")[0])
        t = rest.split(":")[1].split("->")[0].strip()
        n, et = parse_vec(t)
        self.bind(op, env, [self._cmp(self.val(a[0], env, et), self.val(a[1], env, et), pred.rstrip(","))])

    op_index_cmp = op_scalar_cmpi = op_scalar_cmpf = op_vector_cmpi = op_vector_cmpf = _cmpop

    # -- float conversions
    def _conv(self, op, env, mask):
        m = re.match(r"(%\S+)\s*:\s*(\S+)\s+to\s+(\S+)", op.rest)
        x = self.val(m.group(1), env)
        n, src = parse_vec(m.group(2))
        n2, dst = parse_vec(m.group(3))
        nm = op.name.split(".")[1]
        if nm in ("fptrunc",):
            r = x.astype(scalar_dtype(dst))
            if self.promote:
                r = r.astype(np.float64)
        elif nm in ("extf",):
            r = x.astype(self.fdt(dst))
        elif nm in ("sitofp",):
            r = x.astype(self.fdt(dst))
        elif nm == "uitofp":
            bits = 8 * np.dtype(scalar_dtype(src)).itemsize
            r = (x.astype(np.int64) & ((1 << bits) - 1)).astype(self.fdt(dst))
        elif nm == "fptosi":
            with np.errstate(all="ignore"):
                r = np.trunc(x).astype(scalar_dtype(dst))
        elif nm in ("extui",):
            bits = 8 * np.dtype(scalar_dtype(src)).itemsize
            r = (x.astype(np.int64) & ((1 << bits) - 1)).astype(scalar_dtype(dst))
        elif nm == "trunci":
            r = x.astype(np.int64).astype(scalar_dtype(dst))
        else:
            raise Unsupported(op.name)
        self.bind(op, env, [r])

    op_scalar_fptrunc = op_vector_fptrunc = op_scalar_extf = op_vector_extf = op_scalar_sitofp = op_vector_sitofp = _conv
    op_scalar_uitofp = op_vector_uitofp = op_scalar_fptosi = op_vector_fptosi = op_scalar_extui = op_scalar_trunci = _conv

    def _bitcast(self, op, env, mask):
        m = re.match(r"(%\S+)\s*:\s*(\S+)\s+to\s+(\S+)", op.rest)
        x = self.full(self.val(m.group(1), env))
        n, src = parse_vec(m.group(2))
        n2, dst = parse_vec(m.group(3))
        sd = scalar_dtype(src)
        raw = np.ascontiguousarray(x.astype(sd) if not self.promote or sd not in (np.float32, np.float16) else x.astype(sd))
        r = raw.view(scalar_dtype(dst))
        if n2 is None and r.ndim == 2:
            r = r[:, 0]
        if self.promote and scalar_dtype(dst) in (np.float32, np.float16):
            r = r.astype(np.float64)
        self.bind(op, env, [r])

    op_vector_bitcast = op_scalar_bitcast = _bitcast

    def op_scalar_fmaf(self, op, env, mask):
        a = split_top(op.rest.rsplit(":", 1)[0])
        t = op.rest.rsplit(":", 1)[1].strip()
        x, y, z = (self.val(v, env).astype(np.float64) for v in a)
        self.bind(op, env, [(x * y + z).astype(self.fdt(t))])

    def op_vector_fmaf(self, op, env, mask):
        a = split_top(op.rest.rsplit(":", 1)[0])
        n, et = parse_vec(op.rest.rsplit(":", 1)[1])
        x, y, z = (self.val(v, env).astype(np.float64) for v in a)
        self.bind(op, env, [(x * y + z).astype(self.fdt(et))])

    # -- vectors
    def op_vector_slice(self, op, env, mask):
        m = re.match(r"(%\S+)\[(\d+)\]\s*:\s*(\S+)\s*->\s*(\S+)", op.rest)
        x = self.val(m.group(1), env)
        k, _ = parse_vec(m.group(4))
        s = int(m.group(2))
        self.bind(op, env, [x[:, s:s + k]])

    def op_vector_extract(self, op, env, mask):
        m = re.match(r"(%\S+)\[(\S+?)\]\s*:.*->\s*(\S+)\s*$", op.rest)
        x = self.full(self.val(m.group(1), env))
        k, _ = parse_vec(m.group(3))
        k = k or 1
        idx = np.broadcast_to(self.val(m.group(2), env, "index"), (x.shape[0],)).astype(np.int64) * k
        r = x[np.arange(x.shape[0])[:, None], idx[:, None] + np.arange(k)]
        self.bind(op, env, [r if parse_vec(m.group(3))[0] else r[:, 0]])

    def op_vector_insert(self, op, env, mask):
        m = re.match(r"(%\S+)\s+into\s+(%\S+)\[(\S+?)\]\s*:\s*(\S+),\s*(\S+)\s*$", op.rest)
        v = self.full(self.val(m.group(1), env))
        acc = self.full(self.val(m.group(2), env)).copy()
        k = parse_vec(m.group(4))[0] or 1
        idx = np.broadcast_to(self.val(m.group(3), env, "index"), (acc.shape[0],)).astype(np.int64) * k
        acc[np.arange(acc.shape[0])[:, None], idx[:, None] + np.arange(k)] = v.reshape(acc.shape[0], k).astype(acc.dtype)
        self.bind(op, env, [acc])

    def op_scf_schedule_fence(self, op, env, mask):
        pass

    def op_vector_from_elements(self, op, env, mask):
        a = split_top(op.rest.rsplit(":", 1)[0])
        vs = [self.val(v, env) for v in a]
        n = max(len(v) for v in vs)
        self.bind(op, env, [np.stack([np.broadcast_to(v, (n,)) for v in vs], 1)])

    def op_vector_concat(self, op, env, mask):
        a = split_top(op.rest.split(":")[0])
        vs = [self.val(v, env) for v in a]
        n = max(v.shape[0] for v in vs)
        self.bind(op, env, [np.concatenate([np.broadcast_to(v, (n,) + v.shape[1:]) for v in vs], 1)])

    def op_vector_interleave(self, op, env, mask):
        a = split_top(op.rest.split(":")[0])
        x, y = (self.val(v, env) for v in a)
        n = max(x.shape[0], y.shape[0])
        x, y = np.broadcast_to(x, (n,) + x.shape[1:]), np.broadcast_to(y, (n,) + y.shape[1:])
        r = np.empty((n, x.shape[1] * 2), x.dtype)
        r[:, 0::2], r[:, 1::2] = x, y
        self.bind(op, env, [r])

    def op_vector_iota(self, op, env, mask):
        m = re.match(r"(%\S+)\s+step\s+(%\S+)\s*:\s*(\S+)", op.rest)
        b, s = self.val(m.group(1), env), self.val(m.group(2), env)
        n, et = parse_vec(m.group(3))
        self.bind(op, env, [(b[:, None] + s[:, None] * np.arange(n)).astype(scalar_dtype(et))])

    def op_vector_select(self, op, env, mask):
        a = split_top(op.rest.rsplit(":", 1)[0])
        c, x, y = (self.val(v, env) for v in a)
        self.bind(op, env, [np.where(c, x, y)])

    def op_vector_reduce(self, op, env, mask):
        a = split_top(op.rest.split(":")[0])
        x, init = self.val(a[0], env), self.val(a[1], env)
        t = op.rest.split(":")[1].split(",")[-1].strip()
        acc = init.astype(x.dtype)
        for j in range(x.shape[1]):   # sequential, IR element order
            acc = self._red(op.attr, acc, x[:, j])
        self.bind(op, env, [acc.astype(self.fdt(t))])

    def _red(self, kind, a, b):
        return {"addf": lambda: a + b, "addi": lambda: a + b, "maxnumf": lambda: np.fmax(a, b), "minnumf": lambda: np.fmin(a, b),
                "maxsi": lambda: np.maximum(a, b), "minsi": lambda: np.minimum(a, b), "ori": lambda: a | b,
                "andi": lambda: a & b, "mulf": lambda: a * b}[kind]()

    def op_vector_dot4i(self, op, env, mask):
        a = split_top(op.rest.split(":")[0])
        x, y, acc = (self.val(v, env) for v in a)
        n = max(x.shape[0], y.shape[0], acc.shape[0])
        k = acc.shape[1]
        sx, sy = (op.attr or "s8s8")[:2], (op.attr or "s8s8")[2:]
        xs = np.broadcast_to(x, (n, 4 * k)).astype(np.uint8 if sx == "u8" else np.int8).astype(np.int64).reshape(n, k, 4)
        ys = np.broadcast_to(y, (n, 4 * k)).astype(np.uint8 if sy == "u8" else np.int8).astype(np.int64).reshape(n, k, 4)
        self.bind(op, env, [(np.broadcast_to(acc, (n, k)).astype(np.int64) + (xs * ys).sum(-1)).astype(np.int32)])

    def op_vector_dotf(self, op, env, mask):
        a = split_top(op.rest.split(":")[0])
        x, y, acc = (self.val(v, env) for v in a)
        t = op.rest.split(":")[1].split(",")[-1].strip()
        dt = self.fdt(t)
        r = acc.astype(dt)
        p = (x * y).astype(dt)
        for j in range(p.shape[1]):
            r = (r + p[:, j]).astype(dt)
        self.bind(op, env, [r])

    # -- subgroup / workgroup collectives
    def _groups(self, v, size):
        v = self.full(v)
        return v.reshape((-1, size) + v.shape[1:])

    def op_kernel_subgroup_shuffle(self, op, env, mask):
        a = split_top(op.rest.split(":")[0])
        x, d = self.full(self.val(a[0], env)), self.val(a[1], env)
        w = int(self.val(a[2], env)[0]) if len(a) > 2 else self.sg
        if op.attr != "xor":
            raise Unsupported(f"line {op.line}: shuffle<{op.attr}>")
        d = np.broadcast_to(d, (self.N,)).astype(np.int64)
        src = self.lane ^ d
        ok = (src // w == self.lane // w) & (src // self.sg == self.lane // self.sg)
        src = np.where(ok, src, self.lane)
        if (mask & ~mask[src]).any():
            self.report.add("inactive_read", f"{self.tag} line {op.line}: shuffle reads an inactive lane")
        self.bind(op, env, [x[src], np.where(ok, 1, 0).astype(np.int32)])

    def _tree(self, x, kind, size, mask):
        g = self._groups(x, size).astype(x.dtype).copy()
        m = self._groups(mask, size)
        ident = {"addf": 0.0, "addi": 0, "maxnumf": -np.inf, "minnumf": np.inf, "maxsi": np.iinfo(np.int64).min,
                 "minsi": np.iinfo(np.int64).max, "ori": 0, "andi": -1}[kind]
        g = np.where(m, g, np.array(ident).astype(g.dtype))
        s = 1
        while s < size:
            idx = np.arange(size) ^ s
            g = self._red(kind, g, g[:, idx]).astype(g.dtype)
            s *= 2
        return g.reshape(-1)

    def op_kernel_subgroup_reduce(self, op, env, mask):
        x = self.full(self.val(op.rest.split(":")[0].split()[0], env))
        self.bind(op, env, [self._tree(x, op.attr, self.sg, mask)])

    def op_kernel_workgroup_reduce(self, op, env, mask):
        x = self.full(self.val(op.rest.split(":")[0].split()[0], env))
        self.bar += 1
        self.bind(op, env, [self._tree(x, op.attr, self.wg_size, mask)])

    def _scan(self, op, env, mask, size):
        x = self.full(self.val(op.rest.split()[0], env))
        incl = "inclusive" in op.rest
        rev = "reverse" in op.rest
        g = self._groups(np.where(mask, x, 0), size)
        if rev:
            g = g[:, ::-1]
        c = np.cumsum(g, 1)
        if not incl:
            c = c - g
        if rev:
            c = c[:, ::-1]
        self.bind(op, env, [c.reshape(-1).astype(x.dtype)])

    def op_kernel_subgroup_scan(self, op, env, mask):
        self._scan(op, env, mask, self.sg)

    def op_kernel_workgroup_scan(self, op, env, mask):
        self.bar += 1
        self._scan(op, env, mask, self.wg_size)

    def op_kernel_barrier(self, op, env, mask):
        self.bar += 1

    def op_buffer_fence(self, op, env, mask):
        pass

    def op_kernel_launch_config(self, op, env, mask):
        pass

    # -- memory
    def op_buffer_alloca(self, op, env, mask):
        m = re.match(r"(?:align\(\d+\)\s*)?(\S+)\s*:", op.rest)
        size = int(np.max(self.val(m.group(1), env)))
        if op.attr != "workgroup":
            b = Buffer(f"alloca@{op.line}", np.zeros(size, np.uint8), "global")
            self.bind(op, env, [BufRef(b, np.zeros(1, np.int64))])
            return
        b = Buffer(f"lds@{op.line}:{op.res[0]}", np.full(size * self.nwg, 0xCD, np.uint8), "lds")
        self.bind(op, env, [BufRef(b, self.wg * size)])

    def op_buffer_view(self, op, env, mask):
        m = re.match(r"(%\S+)\[(\S+)\]\s*:\s*buffer\s*->\s*(view<.*>)\s*$", op.rest)
        ref = self.val(m.group(1), env)
        off = self.val(m.group(2), env, "offset")
        dims, et = split_view_type(m.group(3))
        rd = []
        for d in dims:
            if d.startswith("%"):
                v = np.asarray(self.val(d, env))
                rd.append(int(v.max()))
            else:
                rd.append(int(d))
        self.bind(op, env, [View(ref.buf, ref.base + off, rd, et, op.line)])

    def _addr(self, v, idx_txt, env, mask, k, op):
        idx = [self.val(t, env) for t in split_top(idx_txt)]
        if len(idx) != len(v.dims):
            raise KernelFault(f"line {op.line}: {len(idx)} indices for a {len(v.dims)}-d view")
        lin = np.zeros(1, np.int64)
        bad = np.zeros(self.N, bool)
        for j, (i, d) in enumerate(zip(idx, v.dims)):
            i = np.asarray(i).astype(np.int64)
            ext = k if j == len(v.dims) - 1 else 1
            bad |= np.broadcast_to((i < 0) | (i + ext > d), (self.N,))
            lin = lin * d + i
        es = np.dtype(v.dt).itemsize
        byte = np.broadcast_to(v.off + lin * es, (self.N,))
        nbytes = k * es
        bad |= (byte < 0) | (byte + nbytes > v.buf.data.size)
        bad &= mask
        if bad.any():
            i = int(np.nonzero(bad)[0][0])
            self.report.add("oob", f"{self.tag} line {op.line}: {op.name} out of bounds in {int(bad.sum())} lanes (first: "
                                   f"workgroup {i // self.wg_size} lane {i % self.wg_size}, view dims {v.dims} of {v.buf.name}, "
                                   f"byte {int(byte[i])}+{nbytes} of {v.buf.data.size})")
        return byte, nbytes, mask & ~bad

    def _log(self, buf, byte, nbytes, live, write, line):
        lanes = np.nonzero(live)[0]
        if lanes.size:
            self.access.append((buf, byte[lanes], nbytes, lanes, write, self.bar[lanes].copy(),
                                self.arr_wg[self.wg[lanes]], self.vrow[lanes].copy(), line))

    def _gather(self, v, byte, nbytes, live, k):
        es = np.dtype(v.dt).itemsize
        safe = np.where(live, byte, 0)
        safe = np.clip(safe, 0, max(v.buf.data.size - nbytes, 0))
        rows = v.buf.data[safe[:, None] + np.arange(nbytes)]
        return np.ascontiguousarray(rows).view(v.dt).reshape(self.N, k)

    def _load(self, op, env, mask, vec):
        m = re.match(r"(%\S+)\[(.*)\]\s*:\s*(view<.*>)\s*->\s*(\S+)\s*$", op.rest)
        v = self.val(m.group(1), env)
        k, et = parse_vec(m.group(4))
        byte, nb, live = self._addr(v, m.group(2), env, mask, k or 1, op)
        self._log(v.buf, byte, nb, live, False, op.line)
        r = self._gather(v, byte, nb, live, k or 1)
        if v.dt in (np.float32, np.float16) and self.promote:
            r = r.astype(np.float64)
        self.bind(op, env, [r if k else r[:, 0]])

    def op_vector_load(self, op, env, mask):
        self._load(op, env, mask, True)

    def op_view_load(self, op, env, mask):
        self._load(op, env, mask, False)

    def _store(self, op, env, mask):
        m = re.match(r"(%\S+),\s*(%\S+)\[(.*)\]\s*:\s*(\S+),\s*(view<.*>)\s*$", op.rest)
        x = self.full(self.val(m.group(1), env))
        v = self.val(m.group(2), env)
        k, et = parse_vec(m.group(4))
        byte, nb, live = self._addr(v, m.group(3), env, mask, k or 1, op)
        self._log(v.buf, byte, nb, live, True, op.line)
        lanes = np.nonzero(live)[0]
        if lanes.size:
            data = np.ascontiguousarray(x[lanes].astype(v.dt).reshape(len(lanes), -1)).view(np.uint8)
            v.buf.data[(byte[lanes][:, None] + np.arange(nb)).reshape(-1)] = data.reshape(-1)
        self.writes_seen.add(v.buf)

    op_vector_store = op_view_store = _store

    def op_view_atomic_rmw(self, op, env, mask):
        m = re.match(r"(%\S+),\s*(%\S+)\[(.*?)\]\s*\{(.*?)\}", op.rest)
        x = self.full(self.val(m.group(1), env))
        v = self.val(m.group(2), env)
        byte, nb, live = self._addr(v, m.group(3), env, mask, 1, op)
        old = np.zeros(self.N, v.dt)
        rel = "release" in m.group(4) or "acq_rel" in m.group(4)
        acq = "acquire" in m.group(4) or "acq_rel" in m.group(4)
        for ln in np.nonzero(live)[0]:   # lane order: a serialization the hardware may also choose
            cur = v.buf.data[byte[ln]:byte[ln] + nb].view(v.dt)[0]
            old[ln] = cur
            new = self._red(op.attr, np.array(cur), np.array(x[ln]).astype(v.dt))
            v.buf.data[byte[ln]:byte[ln] + nb] = np.array([new], v.dt).view(np.uint8)
            key = (id(v.buf), int(byte[ln]))
            hist = self.sync_hist.setdefault(key, [])
            w = int(self.wg[ln])
            if acq:
                self._acquire(w, list(hist))
            if rel:   # an arrive: this workgroup's earlier writes are published to whoever acquires this update
                self.arr_wg[w] += 1
            hist.append((float(new), w, int(self.arr_wg[w]), float(cur)))
        self.writes_seen.add(v.buf)
        self.bind(op, env, [old])

    def op_view_atomic_load(self, op, env, mask):
        m = re.match(r"(%\S+)\[(.*?)\]", op.rest)
        v = self.val(m.group(1), env)
        byte, nb, live = self._addr(v, m.group(2), env, mask, 1, op)
        r = self._gather(v, byte, nb, live, 1)[:, 0]
        if self.load_override is not None:
            r = self.load_override.astype(r.dtype)
        if "acquire" in op.rest or "acq_rel" in op.rest:
            for ln in np.nonzero(live)[0]:
                self.acq[int(ln)] = ((id(v.buf), int(byte[ln])), float(r[ln]))
        self.bind(op, env, [r])

    def _spin_acquire(self, op, env, mask, inits, vals):
        """An acquire spin loop finished. Lockstep execution let it observe every arrive, but the program is only
        guaranteed the SMALLEST counter value that still ends the loop: re-evaluate the loop condition with the counter
        after k = 0, 1, ... updates and let each lane's workgroup acquire only the first k updates that suffice."""
        lanes = [ln for ln in np.nonzero(mask)[0] if int(ln) in self.acq]
        groups = {}
        for ln in lanes:
            groups.setdefault(self.acq.pop(int(ln))[0], []).append(int(ln))
        for key, lns in groups.items():
            hist = self.sync_hist.get(key, [])
            vals_k = [hist[0][3] if hist else None] + [e[0] for e in hist]
            kmin = {}
            sel = np.zeros(self.N, bool)
            sel[lns] = True
            for k, cv in enumerate(vals_k):
                if cv is None:
                    continue
                self.load_override = np.full(self.N, cv)
                e = dict(env)
                for (nm, _), v in zip(inits, vals):
                    e[nm] = v
                saved = (self.report, self.dumps)
                self.report, self.dumps = Report(), set()
                try:
                    term = self.exec_region(op.regions[0], e, sel)
                    c = np.broadcast_to(self.val(split_top(term.rest.split(":")[0])[0], e), (self.N,))
                finally:
                    self.load_override = None
                    self.report, self.dumps = saved
                for ln in lns:
                    if ln not in kmin and not c[ln]:
                        kmin[ln] = k
                if len(kmin) == len(lns):
                    break
            for ln in lns:
                self.acq.pop(ln, None)
                self._acquire(int(self.wg[ln]), hist[:kmin.get(ln, len(hist))])

    def _acquire(self, w, entries):
        if not entries:
            return
        row = self.H[int(self.vrow[w * self.wg_size])].copy()
        for _, a, k, _old in entries:
            row[a] = max(row[a], k)
        self.H.append(row)
        self.vrow[self.wg == w] = len(self.H) - 1

    def op_config_get(self, op, env, mask):
        raise Unsupported(f"line {op.line}: config.get (bind with --config, not implemented)")

    # -- race and coverage analysis
    def analyze(self, outputs=()):
        """Race check over this launch's access log, and coverage of every buffer it wrote: bytes written, and bytes
        written by more than one lane. Returns {buffer name: (written bytes, bytes written by >1 lane, size)}."""
        by_buf = {}
        for a in self.access:
            by_buf.setdefault(id(a[0]), []).append(a)
        cov = {}
        for accs in by_buf.values():
            buf = accs[0][0]
            if not any(a[4] for a in accs):
                continue
            cols = {k: [] for k in ("byte", "lane", "w", "bar", "arr", "wait", "line")}
            for (b, byte, nb, lanes, w, bar, arr, wait, line) in accs:
                cols["byte"].append((byte[:, None] + np.arange(nb)).reshape(-1))
                for key, arrv in (("lane", lanes), ("bar", bar), ("arr", arr), ("wait", wait)):
                    cols[key].append(np.repeat(arrv, nb))
                cols["w"].append(np.full(len(lanes) * nb, w))
                cols["line"].append(np.full(len(lanes) * nb, line))
            c = {k: np.concatenate(v) for k, v in cols.items()}
            wsel = c["w"]
            wl = np.unique(np.stack([c["byte"][wsel], c["lane"][wsel]], 1), axis=0)
            per_byte = np.bincount(wl[:, 0], minlength=buf.data.size)
            cov[buf.name] = (int((per_byte > 0).sum()), int((per_byte > 1).sum()), int(buf.data.size))
            if buf.kind != "lds":
                self.report.add("coverage", f"{self.tag}: {buf.name} {cov[buf.name][0]}/{cov[buf.name][2]} bytes written"
                                + (f", {cov[buf.name][1]} by more than one lane" if cov[buf.name][1] else ""))
            self._races(buf, c)
        for name in outputs:
            if name not in cov:
                self.report.add("coverage", f"{self.tag}: output {name} was never written")
        return cov

    def _races(self, buf, c, max_pairs=40_000_000):
        """Pairs (write, other access) on the same byte from different lanes with no barrier ordering them."""
        written = np.zeros(buf.data.size, bool)
        written[c["byte"][c["w"]]] = True
        keep = written[c["byte"]]
        c = {k: v[keep] for k, v in c.items()}
        order = np.argsort(c["byte"], kind="stable")
        c = {k: v[order] for k, v in c.items()}
        byte = c["byte"]
        starts = np.flatnonzero(np.r_[True, byte[1:] != byte[:-1]])
        size = np.diff(np.r_[starts, len(byte)])
        gid = np.repeat(np.arange(len(starts)), size)
        wi = np.flatnonzero(c["w"])
        cnt = size[gid[wi]]
        if cnt.sum() > max_pairs:   # sample writes to bound memory
            pick = np.random.default_rng(0).choice(len(wi), int(len(wi) * max_pairs / cnt.sum()) + 1, replace=False)
            wi, cnt = wi[pick], cnt[pick]
        i = np.repeat(wi, cnt)
        j = starts[gid[i]] + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))
        wg = c["lane"] // self.wg_size
        H = np.stack(self.H)
        m = c["lane"][i] != c["lane"][j]
        i, j = i[m], j[m]
        same = wg[i] == wg[j]
        ordered = np.where(same, c["bar"][i] != c["bar"][j],
                           (H[c["wait"][j], wg[i]] > c["arr"][i]) | (H[c["wait"][i], wg[j]] > c["arr"][j]))
        bad = np.flatnonzero(~ordered)
        if not bad.size:
            return
        seen = set()
        for k in bad:
            a, b = i[k], j[k]
            key = (int(c["line"][a]), int(c["line"][b]), bool(same[k]))
            if key in seen:
                continue
            seen.add(key)
            self.report.add("race", f"{self.tag}: {buf.name} byte {int(c['byte'][a])}: write line {int(c['line'][a])} "
                                    f"(wg {int(wg[a])} lane {int(c['lane'][a] % self.wg_size)}) vs "
                                    f"{'write' if c['w'][b] else 'read'} line {int(c['line'][b])} (wg {int(wg[b])} lane "
                                    f"{int(c['lane'][b] % self.wg_size)}), {'same workgroup, no workgroup barrier' if same[k] else 'no grid barrier'} between")
        self.report.add("race_bytes", f"{self.tag}: {buf.name}: {len(np.unique(c['byte'][i[bad]]))} racy bytes")


def launch(mod, kernel, dvals, lvals, report=None, promote=None, subgroup=SUBGROUP, dumps=None, tag=None, outputs=()):
    """Run kernel `kernel` of Module `mod`. dvals: kernel.def params (ints); lvals: launch params (ints or Buffer).
    Returns (Launch, coverage dict)."""
    report = report or Report()
    L = Launch(mod, mod.kernels[kernel], dvals, report, promote, subgroup, dumps, tag or kernel)
    L.run(dvals, lvals)
    cov = L.analyze(outputs)
    return L, cov


# ------------------------------------------------------------------------------------------------- check.case driver
def _tensor_type(t):
    m = re.match(r"tensor<(.*)>$", t.strip())
    parts = m.group(1).split("x")
    return [int(p) for p in parts[:-1]], parts[-1]


def run_case(mod, name, base_dir, report, promote=None, subgroup=SUBGROUP, dump_dir=None, dumps=None, log=print):
    case = mod.cases[name]
    env, results = {}, []
    for op in case.regions[0]:
        if op.name == "check.literal":
            env[op.res[0]] = int(re.search(r"value\((-?\d+)\)", op.rest).group(1))
        elif op.name == "check.file.read.npy":
            p = re.search(r'path\("(.*?)"\)', op.rest).group(1)
            shape, et = _tensor_type(op.rest.rsplit(":", 1)[1])
            a = np.load(p if os.path.isabs(p) else os.path.join(base_dir, p))
            a = np.ascontiguousarray(a.astype(scalar_dtype(et)).reshape(shape))
            env[op.res[0]] = Buffer(op.res[0], a.view(np.uint8).reshape(-1).copy())
            env[op.res[0]].shape, env[op.res[0]].et = shape, et
        elif op.name == "check.generate.fill":
            v = re.search(r"value\((.*?)\)", op.rest).group(1)
            shape, et = _tensor_type(op.rest.rsplit(":", 1)[1])
            a = np.full(shape, float(v) if "f" in et else int(float(v)), scalar_dtype(et))
            env[op.res[0]] = Buffer(op.res[0], a.view(np.uint8).reshape(-1).copy())
            env[op.res[0]].shape, env[op.res[0]].et = shape, et
        elif op.name == "check.generate.iota":
            off = float(re.search(r"offset\((.*?)\)", op.rest).group(1))
            st = float(re.search(r"step\((.*?)\)", op.rest).group(1))
            shape, et = _tensor_type(op.rest.rsplit(":", 1)[1])
            a = (off + st * np.arange(int(np.prod(shape)))).astype(scalar_dtype(et)).reshape(shape)
            env[op.res[0]] = Buffer(op.res[0], a.view(np.uint8).reshape(-1).copy())
            env[op.res[0]].shape, env[op.res[0]].et = shape, et
        elif op.name == "kernel.launch":
            m = re.match(r"@([\w.$-]+)\[(.*?)\]\((.*?)\)", op.rest)
            k, dargs, largs = m.group(1), split_top(m.group(2)), split_top(m.group(3))
            dv = [env[a] if a.startswith("%") else int(a) for a in dargs]
            lv = [env[a] if a.startswith("%") else int(a) for a in largs]
            outs = []
            import time
            t0 = time.time()
            L, cov = launch(mod, k, dv, lv, report, promote, subgroup, dumps, tag=f"{name}/{k}")
            for nm, arr in L.dumped.items():
                if dump_dir:
                    os.makedirs(dump_dir, exist_ok=True)
                    np.save(os.path.join(dump_dir, f"{name}.{k}.{nm.lstrip('%')}.npy"), arr)
            log(f"  launch {k} grid {L.nwg}x{L.wg_size}: {time.time() - t0:.1f} s")
        elif op.name in ("check.expect.approximate", "check.expect.bitwise"):
            a = re.search(r"actual\((%\S+?)\)", op.rest).group(1)
            e = re.search(r"expected\((%\S+?)\)", op.rest).group(1)
            A, E = env[a], env[e]
            av = A.data.view(scalar_dtype(A.et)).astype(np.float64)
            ev = E.data.view(scalar_dtype(E.et)).astype(np.float64)
            if op.name.endswith("bitwise"):
                bad = A.data != E.data
                ok = not bad.any()
                detail = "" if ok else f"{int(bad.sum())} bytes differ (first byte {int(np.nonzero(bad)[0][0])})"
            else:
                at = float(re.search(r"atol\((.*?)\)", op.rest).group(1))
                rt = float(re.search(r"rtol\((.*?)\)", op.rest).group(1))
                bad = ~(np.abs(av - ev) <= at + rt * np.abs(ev)) & ~(np.isnan(av) & np.isnan(ev))
                ok = not bad.any()
                detail = "" if ok else (f"{int(bad.sum())}/{bad.size} elements differ; first index {int(np.nonzero(bad)[0][0])}: "
                                        f"{av[np.nonzero(bad)[0][0]]} vs {ev[np.nonzero(bad)[0][0]]}")
            d = np.abs(av - ev)
            results.append({"expect": f"{a} vs {e}", "passed": bool(ok), "max_abs": float(np.nanmax(d)) if d.size else 0.0,
                            "detail": detail})
        elif op.name == "check.file.write.npy":
            v = re.search(r"value\((%\S+?)\)", op.rest).group(1)
            p = re.search(r'path\("(.*?)"\)', op.rest).group(1)
            if dump_dir:
                B = env[v]
                os.makedirs(dump_dir, exist_ok=True)
                np.save(os.path.join(dump_dir, p), B.data.view(scalar_dtype(B.et)).reshape(B.shape))
        elif op.name == "check.return":
            break
        else:
            raise Unsupported(f"case op {op.name}")
    return results


def slice_module(mod, text, cases):
    """The selected check.case records plus only the kernels they launch and the funcs those call: a small module
    loom-test compiles in seconds (it compiles every kernel of the file it is given)."""
    lines = text.splitlines()
    span = lambda op: "\n".join(lines[op.line - 1:op.end]) + "\n"
    kern, funcs, todo = set(), set(), []
    for c in cases:
        for o in _walk(mod.cases[c].regions[0]):
            if o.name == "kernel.launch":
                kern.add(re.match(r"@([\w.$-]+)", o.rest).group(1))
    for k in kern:
        todo.extend(_walk(mod.kernels[k].regions[-1]))
    while todo:
        o = todo.pop()
        if o.name == "func.call":
            f = re.match(r"@([\w.$-]+)", o.rest).group(1)
            if f not in funcs and f in mod.funcs:
                funcs.add(f)
                todo.extend(_walk(mod.funcs[f].regions[0]))
    return ("".join(span(mod.funcs[f]) for f in sorted(funcs)) + "".join(span(mod.kernels[k]) for k in sorted(kern))
            + "".join(span(mod.cases[c]) for c in cases))


def _walk(ops):
    for o in ops:
        yield o
        for r in o.regions:
            yield from _walk(r)


def unsupported_ops(mod):
    names = set()

    def walk(ops):
        for o in ops:
            names.add(o.name + (f"<{o.attr}>" if o.name == "vector.dot" else ""))
            for r in o.regions:
                walk(r)
    for k in mod.kernels.values():
        walk(k.regions[1] if len(k.regions) > 1 else [])
    for f in mod.funcs.values():
        walk(f.regions[0])
    probe = Launch.__new__(Launch)
    out = []
    for n in sorted(names):
        base = n.split("<")[0]
        try:
            getattr(probe, "op_" + base.replace(".", "_"))
        except AttributeError:
            out.append(n)
    out = [o for o in out if o not in ("scf.yield", "scf.condition", "func.return", "kernel.return")]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["test", "ops", "slice"])
    ap.add_argument("file")
    ap.add_argument("--case", action="append", default=[])
    ap.add_argument("--promote", choices=["f64"], default=None)
    ap.add_argument("--subgroup", type=int, default=SUBGROUP)
    ap.add_argument("--dump", action="append", default=[], help="SSA value to save from every launch (with --dump-dir)")
    ap.add_argument("--dump-dir", default=None)
    ap.add_argument("--json", default=None, help="test: write a JSON report here; slice: the output module path")
    a = ap.parse_args(argv)
    mod = Module(open(a.file).read())
    if a.cmd == "slice":
        text = slice_module(mod, open(a.file).read(), [c.lstrip("@") for c in a.case] or list(mod.cases))
        dst = a.json or a.file.rsplit(".", 1)[0] + ".slice.loom"
        open(dst, "w").write(text)
        print(f"wrote {dst}: {len(text)} bytes ({len(text) * 100 // max(len(open(a.file).read()), 1)} % of the input)")
        return 0
    if a.cmd == "ops":
        u = unsupported_ops(mod)
        print("unsupported:", ", ".join(u) if u else "none")
        return 0
    names = [c.lstrip("@") for c in a.case] or list(mod.cases)
    out, rc = {"cases": {}}, 0
    for n in names:
        rep = Report()
        print(f"case @{n}")
        try:
            res = run_case(mod, n, os.path.dirname(os.path.abspath(a.file)), rep, a.promote, a.subgroup, a.dump_dir, a.dump)
        except (Unsupported, KernelFault) as e:
            res = [{"expect": "execution", "passed": False, "detail": f"{type(e).__name__}: {e}"}]
        for r in res:
            print(f"  {'PASS' if r['passed'] else 'FAIL'} {r['expect']} max_abs {r.get('max_abs', '-')} {r['detail']}")
        for kind, msgs in rep.items.items():
            if kind == "_counts":
                continue
            for msg in msgs:
                print(f"  {kind.upper()}: {msg}")
        bad = [k for k in ("race", "oob", "assume", "deadlock") if rep.count(k)]
        if bad or not all(r["passed"] for r in res):
            rc = 1
        out["cases"][n] = {"expects": res, "findings": {k: v for k, v in rep.items.items()}}
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1, default=str)
    return rc


if __name__ == "__main__":
    sys.exit(main())
