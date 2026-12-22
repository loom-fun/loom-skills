"""Overlapping launches of a drafted decode step (program text post-pass; choice decode.overlap, STEP_OVERLAP=LIST).

The step is one serial chain of launches: while a small latency-bound launch runs (the k + v matvec, the attention over a short context),
nothing streams weights. LIST (comma separated) puts independent launches in one `command.concurrent` region:

- kv   the k and v matvecs of a layer beside its q + gate matvec: they read the same quantized row and write disjoint buffers. The small
       launch goes first: a queue starts a launch's workgroups only after the previous launch's have all started.
- ds   the split-K attention of far positions (g_attention_dsplit) beside g_attention_split: each token's partials come from one of them.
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


def split_multi():
    return int(os.environ.get("ATTN_SPLIT_MULTI", "0") or 0)


def multi_kernel(k, M):
    """g_attention_split with M splits per workgroup (choice decode.attn.split_multi): the grid has S / M workgroups per (token, KV head)
    and each runs its splits w, w + S / M, ... one after the other, with one setup and one query load. Each split keeps its key range and its
    partial result, so the output is the original's, bit for bit; the original starts S workgroups of 16 waves per (token, KV head) however
    few splits the context fills, and the surplus ones only load the token record and leave."""
    m = re.search(r"%split = index\.assume %split_id \[range\(%split_id, 0, (\d+)\)\] : index", k)
    S = int(m.group(1)) + 1
    assert S % M == 0
    G = S // M
    k = k.replace("g_attention_split", f"g_attention_split_m{M}")
    k = re.sub(r"%cS = index\.constant \d+ : index", f"%cS = index.constant {G} : index", k, count=1)
    k = k.replace(m.group(0), f"%split_w = index.assume %split_id [range(%split_id, 0, {G - 1})] : index")
    assert k.count("%active_split = index.cmp ult, %split, %s_eff : index") == 1
    k = k.replace("%active_split = index.cmp ult, %split, %s_eff : index", "%active_split = index.cmp ult, %split_w, %s_eff : index")
    a = k.index("    %start_raw = index.mul %split, %per : index\n")
    b = k.index("    %q_view = buffer.view %q[", a)
    c = k.index("    %zero4 = vector.splat %zero_f : vector<4xf32>\n", b)
    c = k.index("\n", c) + 1
    end = k.index("    }\n  }\n  kernel.return\n}\n", c)   # closes scf.if %split_here / %active_split, then scf.if %live
    return (k[:a] + k[b:c] + f"""    %cG = index.constant {G} : index
    scf.for %si = [%split_w to %s_eff step %cG] {{
    %split = index.assume %si [range(%si, 0, {S - 1})] : index
""" + k[a:b] + k[c:end] + "    }\n" + k[end:])


def split_multi_rewrite(text):
    """Epochs of 5+ rows launch the g_attention_split_m<M> kernel. Returns (text, launches)."""
    M = split_multi()
    if M < 2:
        return text, 0
    m = re.search(r'(?ms)^kernel\.def export\("g_attention_split"\) @g_attention_split\(.*?^\}\n', text)
    text = text[:m.end()] + "\n" + multi_kernel(m.group(0), M) + text[m.end():]
    n = [0]

    def sub(l):
        n[0] += 1
        i, args = l.group(1), l.group(2)
        return (f"{i}%c5_am{n[0]} = index.constant 5 : index\n{i}%am{n[0]} = index.cmp uge, %t, %c5_am{n[0]} : index\n{i}scf.if %am{n[0]} {{\n"
                f"{i}  kernel.launch @g_attention_split_m{M}[%t]{args}\n{i}}} else {{\n{i}  kernel.launch @g_attention_split[%t]{args}\n{i}}}")
    text = re.sub(r"(?m)^( *)kernel\.launch @g_attention_split\[%t\](.*)$", sub, text)
    return text, n[0]


def rewrite(text):
    """Returns (text, {part: regions})."""
    kinds, count = parts(), {}
    assert kinds <= {"kv", "o", "ds"}, f"STEP_OVERLAP: {kinds}"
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
    if "ds" in kinds:
        text, count["ds"] = re.subn(r"(?m)^( *)(kernel\.launch @g_attention_split\[%t\].*)\n *((?:kernel\.launch|template\.\w+) @(?:sel\d+_)?g_attention_dsplit\w*[\[(<].*)$",
                                    r"\1command.concurrent {\n\1  \2\n\1  \3\n\1}", text)
    if count.get("o"):
        first = text.index("command.def public ")
        text = text[:first] + read_kernel() + text[first:]
    return text, count


def norm_quant():
    return os.environ.get("NORM_QUANT_FUSE", "0").strip().lower() not in ("", "0", "false", "no", "off")


def norm_quant_rewrite(text):
    """choice decode.norm_quant: g_post_add_norm followed by g_quant_q8 of its output becomes one launch, g_post_add_norm_q: a lane holds
    exactly one 32-value activation group of the normalized row, so it also writes the group's int8 codes and metadata, with
    g_quant_q8's arithmetic on the same values (bit for bit). Returns (text, launches fused)."""
    if not norm_quant():
        return text, 0
    m = re.search(r'(?ms)^kernel\.def export\("g_post_add_norm"\) @g_post_add_norm\(.*?^\}\n', text)
    q = re.search(r'(?ms)^kernel\.def export\("g_quant_q8"\) @g_quant_q8\(.*?^\}\n', text)
    if not m or not q:
        return text, 0
    k, qt = m.group(0), q.group(0)
    groups = int(re.search(r"%groups = index\.constant (\d+) : index", k).group(1))
    body = qt[qt.index("    %a = vector.absf %v : "):qt.index("  }\n  kernel.return")]
    consts = [re.search(rf"(?m)^  {c} = (?:scalar\.constant|vector\.splat[if]) .*$", qt).group(0) for c in ("%c127", "%zero_i", "%zero8i", "%ones8", "%zero_f", "%zero32")]
    names = set(re.findall(r"%\w+", body)) | set(re.findall(r"%\w+", "\n".join(consts)))
    ren = lambda t: re.sub(r"%(\w+)", lambda x: "%nq_" + x.group(1) if "%" + x.group(1) in names else x.group(0), t)
    body = ren(body.replace("%v :", "%hv :").replace("%v,", "%hv,")).replace("%nq_hv", "%hv")
    body = body.replace("%nq_row", "%token").replace("%nq_g,", "%bl,").replace("%nq_rows", "%tokens").replace("[%nq_groups]", str(groups)).replace("%nq_c0", "%c0")
    pre = f"""    %nq_q_view = buffer.view %xq[%zero] : buffer -> view<[%tokens]x{groups}x8xi32>
    %nq_wbytes = index.constant {groups * 32} : offset
    %nq_m_off = index.scale %tokens, %nq_wbytes : index, offset -> offset
    %nq_m_view = buffer.view %xq[%nq_m_off] : buffer -> view<[%tokens]x{groups}x2xf32>
"""
    st = re.search(r"(?m)^    vector\.store %hv, .*\n", k)
    f = k[:st.end()] + "\n".join("  " + ren(c) for c in consts) + "\n" + pre + body + k[st.end():]
    f = f.replace('"g_post_add_norm"', '"g_post_add_norm_q"').replace("@g_post_add_norm(", "@g_post_add_norm_q(").replace("%h: buffer) {", "%h: buffer, %xq: buffer) {", 1)
    n = [0]

    def sub(l):
        n[0] += 1
        return f"{l.group(1)}kernel.launch @g_post_add_norm_q[%t]({l.group(2)}, {l.group(4)}) : {l.group(3)}, buffer)\n"
    text = re.sub(r"(?m)^( *)kernel\.launch @g_post_add_norm\[%t\]\((.*?, %h)\) : (.*)\)\n *kernel\.launch @g_quant_q8\[%t, %nH\]\(%t, %nH, %h, (%\w+)\) : .*\n", sub, text)
    return (text.replace(k, k + "\n" + f, 1) if n[0] else text), n[0]


def combine_pipeline(text):
    """choice decode.attn.combine_pipeline (ATTN_COMBINE_PF=N): the two loops of g_attention_combine over the splits' partials issue their
    loads N iterations ahead (scf.for pipeline(N)): the same operations in the same order. Returns (text, loops)."""
    N = int(os.environ.get("ATTN_COMBINE_PF", "0") or 0)
    m = re.search(r'(?ms)^kernel\.def export\("g_attention_combine"\) @g_attention_combine\(.*?^\}\n', text)
    if N < 1 or not m:
        return text, 0
    k, n = re.subn(r"(?m)^( *)(%\w+(?:, %\w+)* = scf\.for %s = \[%c0 to %s_eff step %c1\]\(.*\) -> \(.*\)) \{$", rf"\1\2 pipeline(%c_pf) {{", m.group(0))
    k = k.replace("  %c0 = index.constant 0 : index\n", f"  %c0 = index.constant 0 : index\n  %c_pf = index.constant {N} : index\n", 1)
    return text.replace(m.group(0), k, 1), n
