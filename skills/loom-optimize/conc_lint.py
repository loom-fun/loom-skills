#!/usr/bin/env python3
"""Static race check for `command.concurrent` regions in a built Loom package (any model).

usage: python conc_lint.py PKG_DIR | FILE.loom [FILE.loom ...] [--command NAME] [--json OUT.json] [--allow-unknown]
                                                [--structure]

Why: `command.concurrent` adds no ordering edge between ANY two launches in its region. `scf.if` bodies flatten into
the region, so two launches in one `scf.if` arm are as unordered as two direct children. Only launches inside one
`command.serial` keep their order. A kernel that reads a buffer while another kernel of the same region writes it is a
race: the output then depends on epoch timing (server history, prefix-cache work, other requests). Output tests catch
it only by luck, so it is checked statically here. Example: a conv-state `stat` kernel (reads the state) and its
`commit` kernel (overwrites it) placed in one `scf.if` arm of a concurrent region; fixed by `command.serial { stat;
commit }`.

What it does:
  * every kernel.def / func.def / template.def: which buffer/view parameters it writes (view.store, vector.store,
    vector.fragment.store, atomics, scatter, fill, copy destination) and reads (loads, atomics, calls), following
    buffer.view / buffer.subspan / scf.select aliases and func.call / template.apply into their callees;
  * every command.def: each launch (kernel.launch, template.apply) with its frames (concurrent / serial / scf.if arm);
  * two launches are unordered when their deepest common concurrent-or-serial frame is a concurrent one and they are
    not in different arms of one scf.if;
  * an unordered pair where one launch only reads a buffer that the other writes (RAW/WAR) is an ERROR.
  * an unordered pair that both write it is a WARNING (WAW, or RMW when either also reads it): packages commonly
    partition one buffer (an arena, an output) between launches by offset or row range, which this check cannot see.
    Confirm the regions are disjoint, or order the pair.
  * a pair that touches the same root buffer only through different buffer.view sub-ranges is a WARNING (may alias).

Exit: 0 no error; 1 at least one RAW/WAR error; 2 cannot analyse (a launch in a concurrent region calls a kernel or
template this file set does not define; --allow-unknown reports it and goes on).
--structure also lists concurrent regions where one arm holds several unordered launches (not an error: often intended,
but worth a look when the launches are meant to run in sequence).
Stdlib only; no GPU.
"""
import argparse
import glob
import json
import os
import re
import sys

TOP = re.compile(r"^(kernel\.def|func\.def|template\.def|command\.def)\b")
SSA = re.compile(r"%[\w.$-]+")
WRITE_OP = re.compile(r"\b(?:view|vector|buffer|atomic)\.[\w.]*(?:store|atomic|rmw|scatter|fill|copy)\w*\b")
READ_OP = re.compile(r"\b[\w.]*(?:load|gather|atomic|rmw)\w*\b")
ALIAS_OP = re.compile(r"^\s*(%[\w.$-]+)\s*=\s*(buffer\.view|buffer\.subspan|scf\.select|view\.(?!load|store|atomic)\w+)\b(.*)$")
LAUNCH = re.compile(r"kernel\.launch\s+@([\w.$-]+)\s*\[[^\]]*\]\s*\((.*?)\)\s*:")
TAPPLY = re.compile(r"template\.apply<@([\w.$-]+)>\s*\((.*?)\)\s*:")
FCALL = re.compile(r"func\.call\s+@([\w.$-]+)\s*\((.*?)\)")


def split_top(s):
    """Split a parameter/argument list on commas that are not nested in <>, [], (), {}."""
    out, depth, cur = [], 0, ""
    for c in s:
        if c in "<[({":
            depth += 1
        elif c in ">])}":
            depth -= 1
        if c == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += c
    if cur.strip():
        out.append(cur.strip())
    return out


def params(sig):
    """[(name, type)] from '%a: index, %b: buffer'."""
    res = []
    for p in split_top(sig):
        if ":" in p:
            n, t = p.split(":", 1)
            res.append((n.strip(), t.strip()))
    return res


def is_mem(t):
    return t.startswith("buffer") or t.startswith("view") or t.startswith("tensor")


def balanced(text, start):
    """Index just past the ')' that closes the '(' at text[start]."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return i + 1
    return len(text)


def items(text):
    """Top-level definitions: [(kind, header+body text, first line number)]."""
    lines = text.split("\n")
    starts = [i for i, l in enumerate(lines) if TOP.match(l)]
    out = []
    for k, i in enumerate(starts):
        j = starts[k + 1] if k + 1 < len(starts) else len(lines)
        out.append((TOP.match(lines[i]).group(1), "\n".join(lines[i:j]), i + 1))
    return out


class Callable:
    def __init__(self, kind, name, plist, body):
        self.kind, self.name, self.plist, self.body = kind, name, plist, body
        self.mode = {}  # param name -> set("R","W")
        self.calls = []  # (callee, [arg roots per position])


def parse_callables(text):
    kernels, funcs, templates = {}, {}, {}
    for kind, chunk, _ in items(text):
        if kind == "kernel.def":
            m = re.match(r"kernel\.def[^\n]*?@([\w.$-]+)\s*\(", chunk)
            lm = re.search(r"\}\s*launch\s*\(", chunk)
            if not m or not lm:
                continue
            p_end = balanced(chunk, lm.end() - 1)
            kernels[m.group(1)] = Callable("kernel", m.group(1), params(chunk[lm.end():p_end - 1]), chunk[p_end:])
        elif kind == "func.def":
            m = re.match(r"func\.def[^\n]*?@([\w.$-]+)\s*\(", chunk)
            if not m:
                continue
            p_end = balanced(chunk, m.end() - 1)
            funcs[m.group(1)] = Callable("func", m.group(1), params(chunk[m.end():p_end - 1]), chunk[p_end:])
        elif kind == "template.def":
            m = re.match(r"template\.def<@([\w.$-]+)>[^\n]*?@[\w.$-]+\s*\(", chunk)
            if not m:
                continue
            p_end = balanced(chunk, m.end() - 1)
            templates.setdefault(m.group(1), []).append((params(chunk[m.end():p_end - 1]), chunk[p_end:]))
    return kernels, funcs, templates


def analyse_body(c, funcs):
    """Fill c.mode for its memory parameters (one pass; func callees must already be analysed or are re-run)."""
    root = {n: {n} for n, t in c.plist if is_mem(t)}
    mode = {n: set() for n in root}

    def roots(name):
        return root.get(name, set())

    for line in c.body.split("\n"):
        am = ALIAS_OP.match(line)
        if am:
            srcs = set()
            for s in SSA.findall(am.group(3)):
                srcs |= roots(s)
            if srcs:
                root[am.group(1)] = srcs
            continue
        fm = FCALL.search(line)
        if fm and fm.group(1) in funcs:
            f = funcs[fm.group(1)]
            for (pn, _), a in zip(f.plist, split_top(fm.group(2))):
                for r in roots(a.strip()):
                    mode[r] |= f.mode.get(pn, set())
            continue
        if WRITE_OP.search(line):
            idx = re.findall(r"(%[\w.$-]+)\s*\[", line)
            targets = idx[-1:] if "copy" in WRITE_OP.search(line).group(0) else idx
            for v in targets:
                for r in roots(v):
                    mode[r].add("W")
            if re.search(r"atomic|rmw", line):
                for v in targets:
                    for r in roots(v):
                        mode[r].add("R")
            if "copy" in WRITE_OP.search(line).group(0):
                for v in idx[:-1]:
                    for r in roots(v):
                        mode[r].add("R")
            continue
        for v in SSA.findall(line):
            for r in roots(v):
                mode[r].add("R")
    c.mode = mode


def analyse(kernels, funcs):
    for _ in range(4):  # funcs may call funcs: a few passes reach the fixpoint for any realistic depth
        for f in funcs.values():
            analyse_body(f, funcs)
    for k in kernels.values():
        analyse_body(k, funcs)


def launch_access(callee, args, kernels, templates):
    """{arg ssa name: modes} for one kernel.launch / template.apply, or None if the callee is unknown."""
    if callee in kernels:
        k = kernels[callee]
        acc = {}
        for (pn, pt), a in zip(k.plist, args):
            if is_mem(pt) and a.startswith("%"):
                acc.setdefault(a, set()).update(k.mode.get(pn, set()) or {"R"})
        return acc
    if callee in templates:
        acc = {}
        for plist, body in templates[callee]:  # every target variant: the union of what they touch
            env = {pn: a for (pn, _), a in zip(plist, args)}
            for lm in LAUNCH.finditer(body):
                inner = [env.get(x.strip(), x.strip()) for x in split_top(lm.group(2))]
                sub = launch_access(lm.group(1), inner, kernels, {})
                if sub is None:
                    return None
                for a, m in sub.items():
                    acc.setdefault(a, set()).update(m)
        return acc
    return None


def scan_command(name, body, first_line, kernels, templates):
    """Launches of one command with their frame paths."""
    launches, stack, nid = [], [("serial", 0, 0)], [0]
    alias = {}  # command-level: ssa -> (root set, via_subview)

    def resolve(a):
        if a in alias:
            return alias[a]
        return ({a}, False)

    for off, line in enumerate(body.split("\n")):
        st = line.strip()
        am = ALIAS_OP.match(line)
        if am:
            rs, sub = set(), am.group(2) in ("buffer.view", "buffer.subspan")
            for s in SSA.findall(am.group(3)):
                r, sv = resolve(s)
                rs |= r
                sub = sub or sv
            if rs:
                alias[am.group(1)] = (rs, sub)
        lm, tm = LAUNCH.search(line), TAPPLY.search(line)
        if lm or tm:
            m = lm or tm
            args = [x.strip() for x in split_top(m.group(2))]
            acc = launch_access(m.group(1), args, kernels, templates)
            path = tuple(stack)
            launches.append({"callee": m.group(1), "acc": acc, "path": path, "line": first_line + off, "args": args})
        if st.startswith("}") and st.endswith("{") and "else" in st:
            for i in range(len(stack) - 1, -1, -1):
                if stack[i][0] == "if":
                    stack[i] = ("if", stack[i][1], stack[i][2] + 1)
                    break
            continue
        opens, closes = st.count("{"), st.count("}")
        if opens > closes:
            nid[0] += 1
            if st.startswith("command.concurrent"):
                stack.append(("conc", nid[0], 0))
            elif st.startswith("command.serial"):
                stack.append(("serial", nid[0], 0))
            elif st.startswith("scf.if"):
                stack.append(("if", nid[0], 0))
            else:
                stack.append(("other", nid[0], 0))
        elif closes > opens and len(stack) > 1:
            stack.pop()
    return launches, alias


def relation(pa, pb):
    """'exclusive' (different arms of one scf.if), 'ordered' or 'concurrent' (the deepest common conc/serial frame)."""
    last = "serial"
    for fa, fb in zip(pa, pb):
        if fa[1] != fb[1]:
            break
        if fa[0] == "if" and fa[2] != fb[2]:
            return "exclusive"
        if fa[0] in ("conc", "serial"):
            last = fa[0]
    return "concurrent" if last == "conc" else "ordered"


def lint_text(text, only=None, allow_unknown=False, structure=False):
    kernels, funcs, templates = parse_callables(text)
    analyse(kernels, funcs)
    report = {"commands": [], "errors": [], "warnings": [], "unknown": [], "structure": []}
    for kind, chunk, first in items(text):
        if kind != "command.def":
            continue
        m = re.match(r"command\.def[^\n]*?@([\w.$-]+)\s*\(", chunk)
        if not m or (only and m.group(1) not in only):
            continue
        cname = m.group(1)
        launches, alias = scan_command(cname, chunk, first, kernels, templates)
        report["commands"].append(cname)
        in_conc = [x for x in launches if any(f[0] == "conc" for f in x["path"])]
        for x in in_conc:
            if x["acc"] is None:
                report["unknown"].append({"command": cname, "line": x["line"], "callee": x["callee"]})
        seen = set()
        for i, a in enumerate(in_conc):
            for b in in_conc[i + 1:]:
                if a["acc"] is None or b["acc"] is None:
                    continue
                if relation(a["path"], b["path"]) != "concurrent":
                    continue
                for xa, ma in a["acc"].items():
                    ra, sa = alias.get(xa, ({xa}, False))
                    for xb, mb in b["acc"].items():
                        rb, sb = alias.get(xb, ({xb}, False))
                        common = ra & rb
                        if not common or ("W" not in ma and "W" not in mb):
                            continue
                        buf = sorted(common)[0]
                        same = xa == xb or (not sa and not sb)
                        # Both write: the partition idiom (disjoint regions of one buffer), unprovable here -> warning.
                        # One side only reads while the other writes: the race class this lint exists for -> error.
                        kindh = "RAW/WAR" if ("W" not in ma or "W" not in mb) else ("WAW" if "R" not in ma | mb else "RMW")
                        key = (cname, a["callee"], b["callee"], buf, kindh, same)
                        if key in seen:
                            continue
                        seen.add(key)
                        rec = {"command": cname, "kind": kindh, "buffer": buf, "a": a["callee"], "a_line": a["line"],
                               "a_mode": "".join(sorted(ma)), "b": b["callee"], "b_line": b["line"],
                               "b_mode": "".join(sorted(mb)), "may_alias": not same}
                        (report["errors"] if kindh == "RAW/WAR" and same else report["warnings"]).append(rec)
        if structure:
            arms = {}
            for x in in_conc:
                conc_i = max(i for i, f in enumerate(x["path"]) if f[0] == "conc")
                rest = x["path"][conc_i + 1:]
                if not rest or any(f[0] == "serial" for f in rest):
                    continue
                arms.setdefault((x["path"][conc_i][1], rest[0][1], rest[0][2]), []).append(x)
            for key, xs in arms.items():
                plain = [x for x in xs if not any(relation(x["path"], y["path"]) == "exclusive" for y in xs if y is not x)]
                if len(plain) > 1:
                    report["structure"].append({"command": cname, "line": plain[0]["line"],
                                                "launches": [x["callee"] for x in plain]})
    code = 1 if report["errors"] else (2 if report["unknown"] and not allow_unknown else 0)
    return report, code


def read_inputs(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            d = os.path.join(p, "program") if os.path.isdir(os.path.join(p, "program")) else p
            files += sorted(glob.glob(os.path.join(d, "*.loom")))
        else:
            files.append(p)
    if not files:
        sys.exit(f"no .loom files under {paths}")
    texts, starts, at = [], [], 1
    for f in files:
        with open(f, encoding="utf-8") as fh:
            t = fh.read()
        texts.append(t)
        starts.append((at, f))
        at += t.count("\n") + 1
    return "\n".join(texts), starts


def where(line, starts):
    """'file:line' for a line number of the joined text."""
    path, base = starts[0][1], 1
    for s, f in starts:
        if s <= line:
            path, base = f, s
    return f"{os.path.basename(path)}:{line - base + 1}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--command", action="append", help="only this command.def (repeatable); default every command")
    ap.add_argument("--json", help="write the report here")
    ap.add_argument("--allow-unknown", action="store_true")
    ap.add_argument("--structure", action="store_true")
    a = ap.parse_args(argv)
    text, starts = read_inputs(a.inputs)
    files = [f for _, f in starts]
    rep, code = lint_text(text, set(a.command) if a.command else None, a.allow_unknown, a.structure)
    rep["files"] = files
    for r in rep["errors"] + rep["warnings"]:
        r["a_line"], r["b_line"] = where(r["a_line"], starts), where(r["b_line"], starts)
    for r in rep["unknown"] + rep["structure"]:
        r["line"] = where(r["line"], starts)
    for e in rep["errors"]:
        print(f"ERROR {e['kind']} @{e['command']}: {e['a']} ({e['a_mode']}, {e['a_line']}) and {e['b']} "
              f"({e['b_mode']}, {e['b_line']}) share {e['buffer']} in one command.concurrent region without "
              f"order; wrap the ordered pair in command.serial")
    for w in rep["warnings"]:
        why = ("may alias through buffer.view sub-ranges" if w["may_alias"]
               else "both write it: fine only if their regions are disjoint")
        print(f"WARN  {w['kind']} @{w['command']}: {w['a']} ({w['a_line']}) and {w['b']} ({w['b_line']}) on "
              f"{w['buffer']}: {why}")
    for u in rep["unknown"]:
        print(f"CANNOT @{u['command']} {u['line']}: {u['callee']} is not defined in the given files")
    for s in rep["structure"]:
        print(f"NOTE  @{s['command']} {s['line']}: one concurrent arm holds unordered launches {', '.join(s['launches'])}")
    print(f"conc_lint: {len(rep['commands'])} commands, {len(rep['errors'])} errors, {len(rep['warnings'])} warnings, "
          f"{len(rep['unknown'])} unknown -> {['PASS', 'FAIL', 'CANNOT'][code]}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rep, f, indent=1)
    return code


if __name__ == "__main__":
    sys.exit(main())
