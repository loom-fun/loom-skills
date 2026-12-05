#!/usr/bin/env python3
"""hal_timeline.py BUNDLE.irpf [--json OUT] [--top N] : per-dispatch timeline of a raw HAL profile bundle (loom-serve
--device_profiling_mode=dispatch-events,executable-metadata --device_profiling_output=BUNDLE.irpf; replaces --print_device_statistics).
Prints, for the N largest submissions (epochs), span / summed dispatch time / busy union / time with >= 2 dispatches running / idle,
and per kernel its total and overlapped ms. Decode step: decode an IREE HAL profile bundle (loom-serve --device_profiling_output) into per-dispatch
events (name, start/end ticks in us, workgroups). Layouts: hrx-system runtime/src/iree/hal/utils/profile_file.h and
hal/profile_schema.h (SDK 0.3.0, e2c41a72). Writes a compact JSON list [name, start_us, end_us, submission, cb, cmd_index, wgx]."""
import collections, json, re, struct, sys

DISP = "application/vnd.iree.hal.profile.dispatch-events"
FUNCS = "application/vnd.iree.hal.profile.executable-functions"
DEVS = "application/vnd.iree.hal.profile.devices"


def records(buf):
    magic, vmaj, vmin, hlen, flags, flen = struct.unpack_from("<IHHIIQ", buf, 0)
    assert magic == 0x46505249, hex(magic)
    end = flen or len(buf)
    off = hlen
    while off + 104 <= end:
        rl, pl = struct.unpack_from("<QQ", buf, off)
        hl, ctl, nl = struct.unpack_from("<III", buf, off + 56)
        dropped = struct.unpack_from("<Q", buf, off + 80)[0]
        rtype = struct.unpack_from("<H", buf, off + 100)[0]
        ct = buf[off + hl:off + hl + ctl].decode()
        payload = buf[off + hl + ctl + nl:off + hl + ctl + nl + pl]
        yield rtype, ct, payload, dropped
        if rl == 0:
            break
        off += rl


def decode(path):
    buf = open(path, "rb").read()
    funcs, freq, ev, dropped = {}, None, [], 0
    for rtype, ct, p, dr in records(buf):
        dropped += dr
        if ct == DEVS:
            rl = struct.unpack_from("<I", p, 0)[0]
            freq = struct.unpack_from("<Q", p, 32)[0]
        elif ct == FUNCS:
            o = 0
            while o < len(p):
                rl = struct.unpack_from("<I", p, o)[0]
                exe = struct.unpack_from("<Q", p, o + 8)[0]
                ordn = struct.unpack_from("<I", p, o + 16)[0]
                nl = struct.unpack_from("<I", p, o + 44)[0]
                funcs[(exe, ordn)] = p[o + 64:o + 64 + nl].decode()
                o += rl
        elif ct == DISP:
            o = 0
            while o < len(p):
                rl = struct.unpack_from("<I", p, o)[0]
                _f, eid, sub, cb, exe, ci, fo = struct.unpack_from("<IQQQQII", p, o + 4)
                wg = struct.unpack_from("<3I", p, o + 48)
                st, en = struct.unpack_from("<QQ", p, o + 72)
                ev.append((exe, fo, st, en, sub, cb, ci, wg[0] * wg[1] * wg[2]))
                o += rl
    freq = freq or 100_000_000
    sc = 1e6 / freq
    out = [[funcs.get((e, f), f"?{e}:{f}"), st * sc, en * sc, sub, cb, ci, wg] for e, f, st, en, sub, cb, ci, wg in ev]
    out.sort(key=lambda r: r[1])
    return out, freq, dropped




def analyze():
    ev = decode(sys.argv[1])[0]
    if "--json" in sys.argv:
        json.dump(ev, open(sys.argv[sys.argv.index("--json") + 1], "w"))
    by = collections.defaultdict(list)
    for e in ev:
        by[e[3]].append(e)
    subs = sorted(by, key=lambda s: -sum(x[2] - x[1] for x in by[s]))
    top = int(sys.argv[sys.argv.index("--top") + 1]) if "--top" in sys.argv else 6


    def short(n):
        return re.sub(r"^g_", "", n)


    tot_k = collections.Counter(); ov_k = collections.Counter(); pair = collections.Counter()
    print(f"{'sub':>6} {'n':>5} {'span ms':>8} {'sum ms':>8} {'busy ms':>8} {'ovl ms':>7} {'idle ms':>7}")
    for s in sorted(subs[:top]):
        xs = sorted(by[s], key=lambda e: e[1])
        t0, t1 = xs[0][1], max(e[2] for e in xs)
        pts = sorted([(e[1], 1, i) for i, e in enumerate(xs)] + [(e[2], -1, i) for i, e in enumerate(xs)], key=lambda p: (p[0], p[1]))
        act, last, busy, ovl = set(), t0, 0.0, 0.0
        for t, d, i in pts:
            dt = t - last
            if len(act) >= 1:
                busy += dt
            if len(act) >= 2:
                ovl += dt
                for j in act:
                    ov_k[xs[j][0]] += dt / 1  # time this kernel ran concurrently with another
                names = sorted(xs[j][0] for j in act)
                for a in range(len(names)):
                    for b in range(a + 1, len(names)):
                        pair[(short(names[a]), short(names[b]))] += dt
            last = t
            if d == 1:
                act.add(i)
            else:
                act.discard(i)
        sm = sum(e[2] - e[1] for e in xs)
        for e in xs:
            tot_k[e[0]] += e[2] - e[1]
        print(f"{s:>6} {len(xs):>5} {(t1-t0)/1e3:8.2f} {sm/1e3:8.2f} {busy/1e3:8.2f} {ovl/1e3:7.2f} {(t1-t0-busy)/1e3:7.2f}")
    print("\nkernel totals (top subs): total ms, ms overlapped")
    for k, v in tot_k.most_common(30):
        print(f"  {short(k):45s} {v/1e3:8.2f} {ov_k[k]/1e3:8.2f}")
    print("\noverlapping pairs (ms):")
    for (a, b), v in pair.most_common(15):
        print(f"  {a} || {b}: {v/1e3:.2f}")



if __name__ == "__main__":
    analyze()
