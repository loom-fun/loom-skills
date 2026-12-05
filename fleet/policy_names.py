#!/usr/bin/env python3
"""Policy files a package's programs name, checked against each program set's data files. CPU only, standard library.

usage: policy_names.py check PATH...                 PATH = a package (holds model.json) or a directory of packages (build_fleet.py --out)
       policy_names.py fix PKG [--map OLD=NEW ...]   rewrite PKG so every set's programs name its own data files

A program names a policy file (weights.loom, head_weights.loom) as rodata `bytes("<hex of NAME.loom>")`. The loader resolves that name
against the data files of the program set that loads the program, so a set whose data holds a renamed policy (weights_r9700.loom)
while one of its programs still names weights.loom fails to load that component (an image component answers 503 "image component
is unavailable"). Data and program entries are a path string or {"path": served name, "origin": file in the repo}; names compare by
basename; only .loom names count.

`check` prints one line per (package, set, program, missing name) and exits 1 on any. `fix` renames each missing name to the set's
own policy (--map, else the one data file of the set named <stem>_<suffix>.loom) in the set's copy of the program: a program file
another set also loads is copied to program/<set>/<file> first and the set's entry repointed, so the other sets keep theirs byte
for byte.
"""
import argparse
import json
import os
import re
import sys

LOOM_NAME = re.compile(r'bytes\("((?:[0-9a-f]{2})+)"\)')


def entry_path(e):
    return e["path"] if isinstance(e, dict) else e


def entry_file(pkg, e):
    """The file a program entry reads: a dict entry's origin when the package holds it (a published repo), else its path."""
    if isinstance(e, dict) and e.get("origin") and os.path.isfile(os.path.join(pkg, e["origin"])):
        return e["origin"]
    return entry_path(e)


def named(text):
    """The .loom names a program's rodata carries, in order."""
    out = []
    for h in LOOM_NAME.findall(text):
        try:
            s = bytes.fromhex(h).decode()
        except UnicodeDecodeError:
            continue
        if s.endswith(".loom"):
            out.append(s)
    return out


def data_names(ps):
    return {os.path.basename(entry_path(d)) for i in ps.get("inputs", []) if isinstance(i, dict) for d in i.get("data", [])}


def programs(ps):
    return [e for e in ps.get("inputs", []) + ps.get("libraries", []) if entry_path(e).endswith(".loom")]


def read(pkg, f):
    with open(os.path.join(pkg, f), encoding="utf-8") as fh:
        return fh.read()


def unresolved(pkg, card=None):
    """[(set, program path, NAME.loom)]: every policy name a set's program carries that is not one of the set's data files."""
    card = card or json.loads(read(pkg, "model.json"))
    out = []
    for sname, ps in card.get("programs", {}).items():
        data = data_names(ps)
        for e in programs(ps):
            f = entry_file(pkg, e)
            if not os.path.isfile(os.path.join(pkg, f)):   # a missing program is the link check's finding, not a policy name
                continue
            for n in named(read(pkg, f)):
                if os.path.basename(n) not in data:
                    out.append((sname, entry_path(e), n))
    return out


def rename(text, names):
    """Every bytes("<hex OLD>") of a renamed .loom name names NEW ({OLD: NEW}). Returns (text, count)."""
    hexes = {o.encode().hex(): n.encode().hex() for o, n in names.items() if o.endswith(".loom") and n != o}
    n = 0

    def sub(m):
        nonlocal n
        if m.group(1) in hexes:
            n += 1
            return f'bytes("{hexes[m.group(1)]}")'
        return m.group(0)
    return LOOM_NAME.sub(sub, text), n


def own_name(name, data, renames):
    if name in renames:
        return renames[name]
    stem = os.path.basename(name)[:-len(".loom")]
    c = sorted(d for d in data if d.startswith(stem + "_") and d.endswith(".loom"))
    if len(c) != 1:
        raise ValueError(f"no single policy of the set for {name} (candidates {c}): pass --map {name}=NEW")
    return c[0]


def fix(pkg, renames=None):
    """Rewrite PKG's programs and model.json so no set's program names a policy outside its data. Returns [(set, file written)]."""
    renames = renames or {}
    mpath = os.path.join(pkg, "model.json")
    raw = read(pkg, "model.json")
    card = json.loads(raw)
    sets = card.get("programs", {})
    changed = []
    for sname, ps in sets.items():
        data = data_names(ps)
        for key in ("inputs", "libraries"):
            for k, e in enumerate(ps.get(key, [])):
                if not entry_path(e).endswith(".loom"):
                    continue
                src = entry_file(pkg, e)
                text = read(pkg, src)
                names = {n: own_name(n, data, renames) for n in named(text) if os.path.basename(n) not in data}
                if not names:
                    continue
                text, _ = rename(text, names)
                shared = any(entry_file(pkg, o) == src for other, ops in sets.items() if other != sname for o in programs(ops))
                dst = src
                if shared:
                    dst = os.path.join(os.path.dirname(src), sname, os.path.basename(src)).replace(os.sep, "/")
                    if os.path.exists(os.path.join(pkg, dst)) and read(pkg, dst) != text:
                        raise ValueError(f"{dst} exists with other content")
                    os.makedirs(os.path.dirname(os.path.join(pkg, dst)), exist_ok=True)
                    if isinstance(e, dict):
                        ps[key][k] = dict(e, **({"origin": dst} if e.get("origin") else {"path": dst}))
                    else:
                        ps[key][k] = dst
                with open(os.path.join(pkg, dst), "w", encoding="utf-8", newline="\n") as fh:
                    fh.write(text)
                changed.append((sname, dst))
    if changed:   # model.json keeps its indent and final newline
        indent = re.search(r"\n( +)\S", raw)
        with open(mpath, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(card, indent=len(indent.group(1)) if indent else 1) + ("\n" if raw.endswith("\n") else ""))
    return changed


def packages(path):
    if os.path.isfile(os.path.join(path, "model.json")):
        return [path]
    return [os.path.join(path, d) for d in sorted(os.listdir(path)) if os.path.isfile(os.path.join(path, d, "model.json"))]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("paths", nargs="+")
    f = sub.add_parser("fix")
    f.add_argument("pkg")
    f.add_argument("--map", action="append", default=[], help="OLD=NEW policy name")
    a = ap.parse_args(argv)
    if a.cmd == "fix":
        for s, p in fix(a.pkg, dict(m.split("=", 1) for m in a.map)):
            print(f"{s}: wrote {p}")
        bad = unresolved(a.pkg)
    else:
        bad = [(p, *b) for path in a.paths for p in packages(path) for b in unresolved(p)]
    for b in bad:
        print("unresolved policy:", *b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
