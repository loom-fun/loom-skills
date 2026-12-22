"""Overlapping launches of a drafted decode step (program text post-pass; choice decode.overlap, STEP_OVERLAP=LIST).

The step is one serial chain of launches: while a small latency-bound launch runs (the k + v matvec, the attention over a short context),
nothing streams weights. LIST (comma separated) puts independent launches in one `command.concurrent` region:

- kv   the k and v matvecs of a layer beside its q + gate matvec: they read the same quantized row and write disjoint buffers. The small
       launch goes first: a queue starts a launch's workgroups only after the previous launch's have all started.
- o    a read of the attention output projection's weights (g_weight_read) beside the attention: the projection that follows finds its
       weights in the last-level cache (32 MB on Strix Halo, 64 MB on the R9700). Only the matvec path (no prefill GEMMs).

No arithmetic changes: every kernel computes what it did, in an order its data allows."""
import os
import re

import gen_gdn_dq

READ_WGS = 64    # workgroups of g_weight_read (64 lanes each, 4 lines in flight per lane)


def parts():
    return {p for p in os.environ.get("STEP_OVERLAP", "").replace(" ", "").split(",") if p and p not in ("0", "off")}


def read_kernel():
    P, U = READ_WGS, 4
    loads = "\n".join(f"""    %l{u} = index.add %first, %o{u} : index
    %li{u} = index.assume %l{u} [range(%l{u}, 0, 16777215)] : index
    %x{u} = view.load %wv[%li{u}, 0] : view<16777216x16xi32> -> i32""" for u in range(U))
    offs = "\n".join(f"  %o{u} = index.constant {u * P * 64} : index" for u in range(U))
    return f"""// decode.overlap "o": touch every 64-byte line of a weight tensor (it stays in the last-level cache); the xor sink keeps the loads.
kernel.def export("g_weight_read") @g_weight_read(%lines: index) {{
  %c1 = index.constant 1 : index
  %wgs = index.constant {P} : index
  %lanes = index.constant 64 : index
  kernel.launch.config workgroups(%wgs, %c1, %c1) workgroup_size(%lanes, %c1, %c1) : index
}} launch(%lines_arg: index, %w: buffer, %sink: buffer) {{
  %lines = index.assume %lines_arg [range(%lines_arg, 1, 16777216)] : index
  %wg_id = kernel.workgroup.id<x> : index
  %wg = index.assume %wg_id [range(%wg_id, 0, {P - 1})] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 63)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c64 = index.constant 64 : index
  %stride = index.constant {P * 64 * U} : index
{offs}
  %zero_i = scalar.constant 0 : i32
  %wv = buffer.view %w[%zero] : buffer -> view<16777216x16xi32>
  %sv = buffer.view %sink[%zero] : buffer -> view<{P * 64}xi32>
  %wb = index.mul %wg, %c64 : index
  %me_raw = index.add %wb, %lane : index
  %me = index.assume %me_raw [range(%me_raw, 0, {P * 64 - 1})] : index
  %steps = index.div %lines, %stride : index
  %acc = scf.for %s = [%c0 to %steps step %c1](%a = %zero_i : i32) -> (i32) {{
    %base = index.mul %s, %stride : index
    %first = index.add %base, %me : index
{loads}
    %y0 = scalar.xori %x0, %x1 : i32
    %y1 = scalar.xori %x2, %x3 : i32
    %y2 = scalar.xori %y0, %y1 : i32
    %n = scalar.xori %a, %y2 : i32
    scf.yield %n : i32
  }}
  view.store %acc, %sv[%me] : i32, view<{P * 64}xi32>
  kernel.return
}}

"""


_ATT = re.compile(r"^ *kernel\.launch @g_(attention_split|attention_dsplit|dfl_attention)\w*\[%t\]")


def _command(body, kinds, count):
    """body: one command's lines (without the closing brace). Returns the rewritten lines."""
    st = gen_gdn_dq._statements(body, 1, len(body))
    text = ["\n".join(body[s:e + 1]) for s, e in st]
    defs = {m.group(1): n for n, tx in enumerate(text) for m in [re.match(r"^  (%\w+) = command\.parameter ", tx)] if m}
    out, n, sink = list(body[:1]), 0, False
    while n < len(st):
        tx = text[n]
        # q (+ gate) block, then the k + v block
        if "kv" in kinds and n + 1 < len(st) and re.search(r"%w?d?q_\d+, ", tx) and "g_mv_" in tx and re.search(r"%(wk|dk)_\d+, ", text[n + 1]) and "g_mv_" in text[n + 1]:
            out += ["  command.concurrent {", "  command.serial {", text[n + 1], "  }", "  command.serial {", tx, "  }", "  }"]
            count["kv"] = count.get("kv", 0) + 1
            n += 2
            continue
        if "o" in kinds and "kernel.launch @g_attention_split[" in tx or "o" in kinds and "kernel.launch @g_dfl_attention[" in tx:
            nxt = next((m for k in range(n + 1, min(n + 8, len(st))) for m in [re.search(r"%(wo|do)_(\d+), %y\) .*?view<(\d+)xi8>", text[k])] if m), None)
            w = f"%{nxt.group(1)}_{nxt.group(2)}" if nxt else None
            if w and defs.get(w, len(st)) < n:
                k = count["o"] = count.get("o", 0) + 1
                lines = int(nxt.group(3)) // 64
                read = f"kernel.launch @g_weight_read[%pfl_{k}](%pfl_{k}, {w}, %pf_sink) : [index](index, view<{nxt.group(3)}xi8>, buffer)"
                ls = tx.split("\n")
                i = next(i for i, l in enumerate(ls) if _ATT.match(l))
                j = i
                while j < len(ls) and _ATT.match(ls[j]):
                    j += 1
                if not sink:
                    out += ["  %pf_sink_size = index.constant " + str(READ_WGS * 256) + " : offset",
                            "  %pf_sink = buffer.alloca<global> align(256) %pf_sink_size : buffer"]
                    sink = True
                out.append(f"  %pfl_{k} = index.constant {lines} : index")
                att = [l.strip() for l in ls[i:j]]
                conc = ["command.concurrent {", read, *att, "}"]
                if len(ls) == 1:   # the drafter's attention: every epoch shape; only matvec epochs read ahead
                    out += ["  scf.if %mm {", "    " + tx.strip(), "  } else {", *["    " + c for c in conc], "  }"]
                else:
                    out += ls[:i] + ["    " + c for c in conc] + ls[j:]
                n += 1
                continue
        out.append(tx)
        n += 1
    return out


def rewrite(text):
    """Returns (text, {part: regions})."""
    kinds, count = parts(), {}
    assert kinds <= {"kv", "o"}, f"STEP_OVERLAP: {kinds}"
    if not kinds:
        return text, count
    lines = text.split("\n")
    out, at = [], 0
    for a, b in list(gen_gdn_dq._commands(lines)):
        if not any("_mv_" in l and "kernel.launch" in l for l in lines[a:b]):
            continue
        out += lines[at:a - 1] + _command(lines[a - 1:b], kinds, count)
        at = b
    text = "\n".join(out + lines[at:])
    if count.get("o"):
        first = text.index("command.def public ")
        text = text[:first] + read_kernel() + text[first:]
    return text, count
