"""Launch schedule of a decode step (program text post-passes, opt-in; every kernel computes what it did).

- decode.overlap_kv (OVERLAP_KV=1): the k + v matvec of a layer runs beside its q + gate matvec in one `command.concurrent` region: they
  read the same quantized rows and write disjoint buffers. The small launch goes first: a queue starts a launch's workgroups only after
  the previous launch's have all started. (The HAL profiler serializes dispatches, so only end-to-end times show the overlap.)
- decode.attn.exact_grid (ATTN_EXACT_GRID=1): exact_grid()."""
import os
import re

import gen_gdn_dq


def overlap_kv(text):
    """Returns (text, regions)."""
    if os.environ.get("OVERLAP_KV", "0").strip().lower() in ("", "0", "false", "no", "off"):
        return text, 0
    lines, n = text.split("\n"), 0
    for a, b in reversed(list(gen_gdn_dq._commands(lines))):
        st = gen_gdn_dq._statements(lines, a, b)
        for (s0, e0), (s1, e1) in reversed(list(zip(st, st[1:]))):
            q, kv = "\n".join(lines[s0:e0 + 1]), "\n".join(lines[s1:e1 + 1])
            if e0 + 1 == s1 and "g_mv_" in q and "g_mv_" in kv and re.search(r"%(wq|dq)_\d+, ", q) and re.search(r"%(wk|dk)_\d+, ", kv):
                lines[s0:e1 + 1] = ["  command.concurrent {", "  command.serial {", kv, "  }", "  command.serial {", q, "  }", "  }"]
                n += 1
    return "\n".join(lines), n


def exact_grid(text):
    """choice decode.attn.exact_grid (ATTN_EXACT_GRID=1): g_attention_split and g_attention_dsplit get the grid the epoch needs. One small
    launch per epoch (g_attention_grid) writes, per kernel, (tokens or 0, splits); the attention launches read it as an indirect grid.
    With a fixed grid each layer starts tokens x KV heads x 64 workgroups of both kernels, and those without a split load the token
    record and leave (9 us per layer on Strix Halo for the kernel that has no token at all). Same active workgroups, same output.
    Returns (text, launches)."""
    if os.environ.get("ATTN_EXACT_GRID", "0").strip().lower() in ("", "0", "false", "no", "off"):
        return text, 0
    kern = lambda n: re.search(rf'(?ms)^kernel\.def (?:target\(@\w+\) )?export\("{n}"\) @{n}\(.*?^\}}\n', text)
    comb, split, ds = kern("g_attention_combine"), kern("g_attention_split"), kern("g_attention_dsplit")
    if not (comb and split and ds):
        return text, 0
    c = comb.group(0)
    calc = c[c.index("    %position_bound = scalar.assume %position32"):c.index("    %ds_cnt = scf.select ")]
    assert "%ds_cnt_full" in calc and "%ds_cnt_swa" in calc and "%sp_eff" in calc
    calc = calc.replace("%is_sliding = scalar.cmpi ne, %sliding, %c0_i32 : i32", "%is_sliding = scalar.constant true : i1")   # window counts; the full count does not use it
    calc = re.sub(r"(?m)^    %sp_eff = .*\n", "", calc)
    calc = calc.replace("%ds_full = scalar.cmpi eq, %sliding, %c0_i32 : i32", "%ds_full = scalar.constant true : i1")
    count = """
// decode.attn.exact_grid: word pairs (tokens, splits) of the epoch's attention grids: [0] g_attention_split, [1] g_attention_dsplit on full
// layers, [2] on sliding layers; (0, 0): no token needs the kernel. Epochs of up to 64 tokens (the matvec path).
kernel.def export("g_attention_grid") @g_attention_grid(%tokens: index) {
  %c1 = index.constant 1 : index
  %c64 = index.constant 64 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c64, %c1, %c1) : index
} launch(%tokens_arg: index, %info: buffer, %gs: buffer, %gf: buffer, %gw: buffer) {
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 63)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c0_i32 = scalar.constant 0 : i32
  %cap = scalar.constant 64 : i32
  %one_more = scalar.constant 1 : i32
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %in = index.cmp ult, %lane, %tokens : index
  %n_s, %n_f, %n_w = scf.if %in -> (i32, i32, i32) {
    %token = index.assume %lane [lt(%lane, %tokens)] : index
    %position32 = view.load %info_view[%token, 1] : view<[%tokens]x4xi32> -> i32
    %live32 = view.load %info_view[%token, 2] : view<[%tokens]x4xi32> -> i32
    %live = scalar.cmpi ne, %live32, %c0_i32 : i32
""" + calc + """    %sp_cnt = func.call @g_split_count(%end) : (index) -> (index)
    %sp32 = index.cast %sp_cnt : index to i32
    %fu32 = index.cast %ds_cnt_full : index to i32
    %wi32 = index.cast %ds_cnt_swa : index to i32
    %fa = scf.select %ds_far, %fu32, %c0_i32 : i32
    // a run's splits count from the first chunk of its FIRST token's window (up to 7 keys lower for a draft tree) to its last token's chunk:
    // one more than any single token's count when an edge lies between them
    %wi_run = scalar.addi %wi32, %one_more : i32
    %wa = scf.select %ds_far, %wi_run, %c0_i32 : i32
    %sa = scf.select %ds_far, %c0_i32, %sp32 : i32
    %fl = scf.select %live, %fa, %c0_i32 : i32
    %wl = scf.select %live, %wa, %c0_i32 : i32
    %sl = scf.select %live, %sa, %c0_i32 : i32
    scf.yield %sl, %fl, %wl : i32, i32, i32
  } else {
    scf.yield %c0_i32, %c0_i32, %c0_i32 : i32, i32, i32
  }
  %first = index.cmp eq, %lane, %c0 : index
  %t32 = index.cast %tokens : index to i32
""" + "".join(f"""  %m_{a} = kernel.workgroup.reduce<maxsi> %n_{a} : i32
  %z_{a} = scalar.minsi %m_{a}, %cap : i32
  %any_{a} = scalar.cmpi ne, %z_{a}, %c0_i32 : i32
  %x_{a} = scf.select %any_{a}, %t32, %c0_i32 : i32
""" for a in "sfw") + "  scf.if %first {\n" + "".join(f"""    %v_{a} = buffer.view %g{a}[%zero] : buffer -> view<2xi32>
    view.store %x_{a}, %v_{a}[0] : i32, view<2xi32>
    view.store %z_{a}, %v_{a}[1] : i32, view<2xi32>
""" for a in "sfw") + "  }\n  kernel.return\n}\n"

    def indirect(m, n):
        k = m.group(0).replace(f'"{n}"', f'"{n}_n"').replace(f"@{n}(%tokens: index) {{\n", f"""@{n}_n(%count_buffer: buffer) {{
  %origin_c = index.constant 0 : offset
  %counts = buffer.view %count_buffer[%origin_c] : buffer -> view<2xi32>
  %word_x = view.load %counts[0] : view<2xi32> -> i32
  %word_z = view.load %counts[1] : view<2xi32> -> i32
  %bound_x = scalar.assume %word_x [range(%word_x, 0, 8192)] : i32
  %bound_z = scalar.assume %word_z [range(%word_z, 0, 64)] : i32
  %count_x = index.cast %bound_x : i32 to index
  %count_z = index.cast %bound_z : i32 to index
""", 1)
        k, h = re.subn(r"kernel\.launch\.config workgroups\(%tokens, (%\w+), %\w+\)", r"kernel.launch.config workgroups(%count_x, \1, %count_z)", k, count=1)
        assert h == 1 and "@" + n + "_n(%count_buffer" in k
        return k
    add = [(split.end(), indirect(split, "g_attention_split")), (comb.end(), count), (ds.end(), indirect(ds, "g_attention_dsplit"))]
    r4 = kern("g_attention_dsplit_rdna4")
    if r4:
        add.append((r4.end(), indirect(r4, "g_attention_dsplit_rdna4").replace("dsplit_rdna4_n", "dsplit_n_rdna4")))   # dual_target.py pairs K with K_rdna4
    for at, new in sorted(add, reverse=True):
        text = text[:at] + "\n" + new + text[at:]
    sliding = dict(re.findall(r"(?m)^ *%sliding_(\d+) = scalar\.constant (\d) : i32", text))
    n = [0]

    def launch(m):
        n[0] += 1
        i, args = m.group(1), m.group(2)
        ds_g = "%grid_w" if sliding[m.group(3)] == "1" else "%grid_f"
        d = m.group(4)
        d = re.sub(r"kernel\.launch @g_attention_dsplit\[%t\]", f"kernel.launch @g_attention_dsplit_n[{ds_g}]", d).replace(": [index](", ": [buffer](")
        return f"{i}kernel.launch @g_attention_split_n[%grid_s]{args.replace(': [index](', ': [buffer](')}\n{i}{d}"
    text = re.sub(r"(?m)^( *)kernel\.launch @g_attention_split\[%t\](\(%t, %layer_(\d+), .*)\n *(kernel\.launch @g_attention_dsplit\[.*)$", launch, text)
    out, at = [], 0
    for m in re.finditer(r"(?ms)^command\.def public .*?^\}\n", text):
        b = m.group(0)
        if "[%grid_s]" in b:
            i = re.search(r"(?m)^  kernel\.launch @g_token_info\[%t\]\(%t, %spans, %metadata, %info\).*\n", b)
            b = b[:i.end()] + "  %grid_size = index.constant 256 : offset\n" + "".join(f"  %grid_{a} = buffer.alloca<global> align(256) %grid_size : buffer\n" for a in "sfw") + \
                "  scf.if %gemm {\n  } else {\n    kernel.launch @g_attention_grid[%t](%t, %info, %grid_s, %grid_f, %grid_w) : [index](index, buffer, buffer, buffer, buffer)\n  }\n" + b[i.end():]
        out += [text[at:m.start()], b]; at = m.end()
    return "".join(out) + text[at:], n[0]
