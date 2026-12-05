"""GDN_AB_SHARED (choice prefill.gdn.ab_shared): the gated delta-net alpha and beta projections of GEMM-shape epochs (f32 weights
[HV x H], f32 activations) as one launch, g_gdn_ab_f32, instead of two g_mv_f32_k<H>_t4 launches.

g_mv_f32_k<H>_t4 runs 64 lanes per 4 tokens x 16 rows: every workgroup re-reads its 16 weight rows (16 x H x 4 bytes) from L2, so the
weights cross L2 t / 4 times per matrix. Here a workgroup of 4 x 64 lanes covers 16 tokens (each 64-lane group the 4 tokens and the lane
blocks of one g_mv_f32 workgroup) and all HV rows of one matrix: each weight row is staged once into LDS (double-buffered) and read by
the four groups, so the weights cross L2 t / 16 times. Per output the arithmetic is g_mv_f32's: lane g's 32-value dot product
(vector.dotf<reassoc|contract> of the same operands), the wave reduction, then the two waves' partials summed in order. Bit-identical.

kernel(H, HV) -> kernel text.  fuse(text) -> (text, layers): @llm_advance's GEMM-epoch alpha launch becomes the shared launch and the
beta launch is dropped.
"""
import os
import re

NAME = "g_gdn_ab_f32"


def on():
    return os.environ.get("GDN_AB_SHARED", "0").strip().lower() not in ("", "0", "false", "no", "off")


def kernel(H, HV):
    G = H // 32               # 32-value lane blocks
    assert G == 64, "built for 64 lane blocks (two waves) per token, as g_mv_f32_k2048"
    RB = H * 4                # weight row bytes
    L = []
    a = L.append
    for j in range(4):
        a(f"""  %tj{j}_d = index.constant {j} : index
  %tok{j}_raw = index.add %token0, %tj{j}_d : index
  %live{j} = index.cmp ult, %tok{j}_raw, %tokens : index
  %x{j} = scf.if %live{j} -> (vector<32xf32>) {{
    %tk{j} = index.assume %tok{j}_raw [lt(%tok{j}_raw, %tokens)] : index
    %v = vector.load %x_view[%tk{j}, %g, %c0] : view<[%tokens]x{G}x32xf32> -> vector<32xf32>
    scf.yield %v : vector<32xf32>
  }} else {{
    scf.yield %zero32 : vector<32xf32>
  }}""")
    xl = "\n".join(L)
    dots = "\n".join(f"""    %pa{j} = vector.dotf<reassoc|contract> %wv, %x{j}, %zero_f : vector<32xf32>, vector<32xf32>, f32
    %s{j} = kernel.subgroup.reduce<addf> %pa{j} : f32
    scf.if %first {{
      view.store %s{j}, %pv[%sub, %wsub, %rb, {j}] : f32, view<4x2x{HV}x4xf32>
    }}""" for j in range(4))
    return f"""
// GDN_AB_SHARED: alpha / beta projections, 16 tokens x {HV} rows per workgroup, weight rows staged once in LDS (gen_gdn_abx.py).
kernel.def export("{NAME}") @{NAME}(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %lanes = index.constant 256 : index
  %c15 = index.constant 15 : index
  %c16 = index.constant 16 : index
  %tpad = index.add %tokens, %c15 : index
  %groups = index.div %tpad, %c16 : index
  kernel.launch.config workgroups(%groups, %c2, %c1) workgroup_size(%lanes, %c1, %c1) : index
}} launch(%tokens_arg: index, %x: buffer, %wa: buffer, %wb: buffer, %ya: buffer, %yb: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %tgroup = kernel.workgroup.id<x> : index
  %mat_id = kernel.workgroup.id<y> : index
  %workitem_id = kernel.workitem.id<x> : index
  %workitem = index.assume %workitem_id [range(%workitem_id, 0, 255)] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, 7)] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c4 = index.constant 4 : index
  %c16 = index.constant 16 : index
  %c64 = index.constant 64 : index
  %chv = index.constant {HV} : index
  %zero_f = scalar.constant 0.0 : f32
  %zero32 = vector.splatf 0.0 : vector<32xf32>
  %is_b = index.cmp eq, %mat_id, %c1 : index
  %sub_v = index.div %workitem, %c64 : index
  %sub = index.assume %sub_v [range(%sub_v, 0, 3)] : index
  %g_v = index.rem %workitem, %c64 : index
  %g = index.assume %g_v [range(%g_v, 0, {G - 1})] : index
  %wsub_v = index.rem %wave, %c2 : index
  %wsub = index.assume %wsub_v [range(%wsub_v, 0, 1)] : index
  %first = index.cmp eq, %lane, %c0 : index
  %tg16 = index.mul %tgroup, %c16 : index
  %sub4 = index.mul %sub, %c4 : index
  %token0 = index.add %tg16, %sub4 : index
  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{G}x32xf32>
  %wa_view = buffer.view %wa[%zero] : buffer -> view<{HV}x{H // 8}x8xf32>
  %wb_view = buffer.view %wb[%zero] : buffer -> view<{HV}x{H // 8}x8xf32>
{xl}
  %w_bytes = index.constant {2 * G * 36 * 4} : offset
  %wst = buffer.alloca<workgroup> align(16) %w_bytes : buffer
  %wsv = buffer.view %wst[%zero] : buffer -> view<2x{G}x36xf32>
  %sg_v = index.div %workitem, %c4 : index
  %sg = index.assume %sg_v [range(%sg_v, 0, {G - 1})] : index
  %sw_r = index.rem %workitem, %c4 : index
  %c8 = index.constant 8 : index
  %sw = index.mul %sw_r, %c8 : index
  %part_bytes = index.constant {4 * 2 * HV * 4 * 4} : offset
  %parts = buffer.alloca<workgroup> align(16) %part_bytes : buffer
  %pv = buffer.view %parts[%zero] : buffer -> view<4x2x{HV}x4xf32>
  %w00 = vector.load %wa_view[%c0, %workitem, %c0] : view<{HV}x{H // 8}x8xf32> -> vector<8xf32>
  %w01 = vector.load %wb_view[%c0, %workitem, %c0] : view<{HV}x{H // 8}x8xf32> -> vector<8xf32>
  %w0 = scf.select %is_b, %w01, %w00 : vector<8xf32>
  vector.store %w0, %wsv[%c0, %sg, %sw] : vector<8xf32>, view<2x{G}x36xf32>
  scf.for %r = [%c0 to %chv step %c1] {{
    %rb = index.assume %r [range(%r, 0, {HV - 1})] : index
    %buf_v = index.rem %rb, %c2 : index
    %buf = index.assume %buf_v [range(%buf_v, 0, 1)] : index
    %nbuf_v = index.sub %c1, %buf : index
    %nbuf = index.assume %nbuf_v [range(%nbuf_v, 0, 1)] : index
    %rn_v = index.add %rb, %c1 : index
    %has_next = index.cmp ult, %rn_v, %chv : index
    %rn_s = scf.select %has_next, %rn_v, %c0 : index
    %rn = index.assume %rn_s [range(%rn_s, 0, {HV - 1})] : index
    %wna = vector.load %wa_view[%rn, %workitem, %c0] : view<{HV}x{H // 8}x8xf32> -> vector<8xf32>
    %wnb = vector.load %wb_view[%rn, %workitem, %c0] : view<{HV}x{H // 8}x8xf32> -> vector<8xf32>
    %wn = scf.select %is_b, %wnb, %wna : vector<8xf32>
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %wv = vector.load %wsv[%buf, %g, %c0] : view<2x{G}x36xf32> -> vector<32xf32>
    vector.store %wn, %wsv[%nbuf, %sg, %sw] : vector<8xf32>, view<2x{G}x36xf32>
{dots}
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %c512 = index.constant {16 * HV} : index
  %c256 = index.constant 256 : index
  %ya_view = buffer.view %ya[%zero] : buffer -> view<[%tokens]x{HV}xf32>
  %yb_view = buffer.view %yb[%zero] : buffer -> view<[%tokens]x{HV}xf32>
  scf.for %o0 = [%workitem to %c512 step %c256] {{
    %o = index.assume %o0 [range(%o0, 0, {16 * HV - 1})] : index
    %ot_v = index.div %o, %chv : index
    %ot = index.assume %ot_v [range(%ot_v, 0, 15)] : index
    %orow_v = index.rem %o, %chv : index
    %orow = index.assume %orow_v [range(%orow_v, 0, {HV - 1})] : index
    %osub_v = index.div %ot, %c4 : index
    %osub = index.assume %osub_v [range(%osub_v, 0, 3)] : index
    %oj_v = index.rem %ot, %c4 : index
    %oj = index.assume %oj_v [range(%oj_v, 0, 3)] : index
    %otok = index.add %tg16, %ot : index
    %olive = index.cmp ult, %otok, %tokens : index
    scf.if %olive {{
      %p0 = view.load %pv[%osub, %c0, %orow, %oj] : view<4x2x{HV}x4xf32> -> f32
      %p1 = view.load %pv[%osub, %c1, %orow, %oj] : view<4x2x{HV}x4xf32> -> f32
      %a0 = scalar.addf %zero_f, %p0 : f32
      %a1 = scalar.addf %a0, %p1 : f32
      %value = scalar.addf %a1, %zero_f : f32
      %tk = index.assume %otok [lt(%otok, %tokens)] : index
      scf.if %is_b {{
        view.store %value, %yb_view[%tk, %orow] : f32, view<[%tokens]x{HV}xf32>
      }} else {{
        view.store %value, %ya_view[%tk, %orow] : f32, view<[%tokens]x{HV}xf32>
      }}
    }}
  }}
  kernel.return
}}
"""


_A = re.compile(r"(?m)^(?P<ind> *)kernel\.launch @g_mv_f32_k(?P<k>\d+)_t4\[%nHV, %t\]\(%nHV, %t, %zero_i32, %h, (?P<wa>%walpha_\d+), %galpha\) : [^\n]*\n")
_B = re.compile(r"(?m)^(?P<ind> *)kernel\.launch @g_mv_f32_k(?P<k>\d+)_t4\[%nHV, %t\]\(%nHV, %t, %zero_i32, %h, (?P<wb>%wbeta_\d+), %gbeta\) : [^\n]*\n")


def fuse(text):
    """@llm_advance only. Returns (text, layers)."""
    a = text.find("command.def public @llm_advance(")
    if a < 0:
        return text, 0
    b = text.find("\ncommand.def ", a + 10)
    b = len(text) if b < 0 else b + 1
    body = text[a:b]
    out, pos, n = [], 0, 0
    for m in _A.finditer(body):
        q = _B.search(body, m.end())
        assert q, "ab_shared: no beta launch after the alpha launch"
        nxt = _A.search(body, m.end())
        assert nxt is None or nxt.start() > q.start(), "ab_shared: beta launch not before the next alpha launch"
        wa = m.group("wa")
        new = (f"{m.group('ind')}kernel.launch @{NAME}[%t](%t, %h, {wa}, {q.group('wb')}, %galpha, %gbeta) : "
               f"[index](index, buffer, view<{_size(body, wa)}xi8>, view<{_size(body, q.group('wb'))}xi8>, buffer, buffer)\n")
        out.append(body[pos:m.start()] + new + body[m.end():q.start()])
        pos = q.end()
        n += 1
    if not n:
        return text, 0
    body = "".join(out) + body[pos:]
    return text[:a] + body + text[b:], n


def _size(body, name):
    m = re.search(r"(?m)^ *" + re.escape(name) + r" = command\.parameter [^\n]*: view<(\d+)xi8>", body)
    assert m, name
    return m.group(1)
