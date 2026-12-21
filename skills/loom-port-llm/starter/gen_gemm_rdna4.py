"""RDNA4 (gfx12) twins of the WMMA GEMM kernels, derived from the gfx11 kernel text (gen_gemm.py, vision/gen_vision.py).

A gfx12 f16 16x16x16 WMMA takes lhs/rhs fragments of vector<8xf16> (gfx11: vector<16xf16>); the accumulator is
vector<8xf32> on both. The lhs comes from vector.fragment.load<lhs> (layout neutral: only the type changes). The rhs
fragment was built from a raw per-lane row load of the weight stage; on gfx12 it is vector.fragment.load<rhs> from a
transposed ([1, C]-strided) view of the same LDS bytes (B[k][n] = W[n][k]) at the tile's row base, the same for every lane.

twin(text) returns the `<name>_rdna4` kernel (target(@rdna4), same launch signature) of one gfx11 kernel text;
with_twins(text) appends it after every WMMA kernel of a generated file. LOOM_RDNA4=0 disables the twins (enabled()).
The dual_target.py post-pass tags the gfx11 kernels and routes each launch."""
import os, re


def enabled():
    return os.environ.get("LOOM_RDNA4", "1") not in ("", "0", "false", "no")


_DEF = re.compile(r'^kernel\.def export\("(\w+)"\) @(\w+)\(', re.M)
_LOAD = re.compile(r"^(\s*)(%\w+) = vector\.load (%\w+)\[(%\w+), (%\w+)\] : view<(\d+)x(\d+)xf16> -> vector<16xf16>$")
_FRAG = re.compile(r"^\s*(%\w+) = vector\.fragment<rhs> (%\w+) shape \[%c16, %c16\] : vector<16xf16>$")


def is_wmma(text):
    return "vector.mma " in text and "vector<16xf16>, vector<16xf16>, vector<8xf32>" in text


def kernel_text(part):
    """The kernel.def at the start of part, up to its closing brace (a part may carry text after the kernel)."""
    end = part.find("\n  kernel.return\n}\n")
    return part if end < 0 else part[:end + len("\n  kernel.return\n}\n")]


def twin(text):
    """The gfx12 twin of one gfx11 WMMA kernel text (a single kernel.def ... kernel.return block)."""
    m = _DEF.search(text)
    old = m.group(1)
    new = old + "_rdna4"
    t = text.replace(f'kernel.def export("{old}") @{old}(', f'kernel.def target(@rdna4) export("{new}") @{new}(', 1)
    t = re.sub(r"(vector\.fragment\.load<lhs> [^\n]*-> )vector<16xf16>", r"\1vector<8xf16>", t)
    views = {}   # %V -> (buffer, offset, R, C)
    for v in re.finditer(r"(%\w+) = buffer\.view (%\w+)\[(%\w+)\] : buffer -> view<(\d+)x(\d+)xf16>\n", t):
        views[v.group(1)] = v.groups()[1:]
    used, lines, out, i = {}, t.split("\n"), [], 0
    while i < len(lines):
        lm = _LOAD.match(lines[i])
        fm = _FRAG.match(lines[i + 1]) if i + 1 < len(lines) else None
        if lm and fm and fm.group(2) == lm.group(2):
            ind, rv, V, row, k, R, C = lm.groups()
            if V == "%w_wave_view":   # m256: a per-lane view at row (wave_col + lane%16); constant rows within it
                used["%w_stage_view"] = None
                out.append(f"{ind}{rv}_b = index.add %wave_col, {row} : index")
                out.append(f"{ind}{fm.group(1)} = vector.fragment.load<rhs> %w_stage_view_t[{k}, {rv}_b] shape [%c16, %c16] : view<72x{views['%w_stage_view'][2]}xf16, %w_stage_view_tl> -> vector<8xf16>")
            else:
                used[V] = None
                out.append(f"{ind}{rv}_b = index.sub {row}, %lane_row : index")
                out.append(f"{ind}{fm.group(1)} = vector.fragment.load<rhs> {V}_t[{k}, {rv}_b] shape [%c16, %c16] : view<{C}x{R}xf16, {V}_tl> -> vector<8xf16>")
            i += 2
            continue
        out.append(lines[i])
        i += 1
    t = "\n".join(out)
    t = t.replace(": vector<16xf16>, vector<16xf16>, vector<8xf32>", ": vector<8xf16>, vector<8xf16>, vector<8xf32>")
    for V in used:
        buf, off, R, C = views[V]
        decl = f"  {V} = buffer.view {buf}[{off}] : buffer -> view<{R}x{C}xf16>\n"
        assert decl in t, (old, V)
        t = t.replace(decl, decl + f"  {V}_tl = encoding.layout.strided [1, {C}] : encoding<layout>\n"
                      f"  {V}_t = buffer.view {buf}[{off}] : buffer -> view<{C}x{R}xf16, {V}_tl>\n", 1)
    assert "%lane_row = " in t, old
    assert "vector<16xf16>, vector<16xf16>" not in t and "vector.fragment<rhs>" not in t, old
    if a_direct_on() and "_m256" in new and "%x_stage_view = buffer.view %x_stage[%origin] : buffer -> view<256x72xf16>" in t:
        t = a_direct(t)
    return t


def a_direct_on():
    """GEMM_R4_AD (choice prefill.gemm.r4_a_direct): the gfx12 m256 twins read their activation fragments straight from global memory."""
    return enabled() and os.environ.get("GEMM_R4_AD", "0").strip().lower() not in ("", "0", "false", "no", "off")


def a_direct(t):
    """An m256 twin (256-row tile, 8 waves of 64 x 64, 64-K steps staged in LDS) whose activation (lhs) fragments are loaded from
    global memory straight into registers, as gen_mxfp4s' a_direct: the 36 KB activation stage, its per-step stores and the carried
    next-step activation loads go away; the weight stage (18 KB) also holds the epilogue's 256 x 16 f32 row-inverse table (16 KB),
    after the loop's last barrier. LDS 55 KB -> 18 KB per workgroup (2 -> more workgroups per WGP; the VGPRs bound it then).
    Same MMAs in the same order: bit-identical results."""
    def sub1(pat, rep, s, n=1, flags=re.M):
        s2, k = re.subn(pat, rep, s, flags=flags)
        assert k == n, (pat, k)
        return s2
    t = sub1(r"^  %x_bytes = index\.constant 36864 : offset\n  %x_stage = buffer\.alloca<workgroup> align\(16\) %x_bytes : buffer\n"
             r"  %x_stage_view = buffer\.view %x_stage\[%origin\] : buffer -> view<256x72xf16>\n", "", t)
    t = sub1(r"^\s*vector\.store %cr_x1?, %x_stage_view\[[^\n]*\n", "", t, n=2)
    # the carried next-step activation loads: dropped from the loop (iter args, results, yield) and the step body
    t = sub1(r", %cr_x = %x_rawp : vector<32xf16>, %cr_x1 = %x_rawp1 : vector<32xf16>\)", ")", t)
    t = sub1(r"(= scf\.for %step[^\n]*), vector<32xf16>, vector<32xf16>\) \{", r"\1) {", t)
    t = sub1(r"(%\w+), (%\w+)(, %o0r0c0, )", r"\3", t, n=0) if False else t
    m = re.search(r"^(\s*)((?:%\w+, )*%\w+) = scf\.for %step", t, re.M)
    res = m.group(2).split(", ")
    t = t[:m.start(2)] + ", ".join(res[:-2]) + t[m.end(2):]
    t = sub1(r"^\s*%x_rawp1? = vector\.load [^\n]*\n", "", t, n=2)
    t = sub1(r"^\s*%x_more = index\.cmp ult, %x_next_step, %k_steps : index\n\s*%x_rawn, %x_rawn1 = scf\.if %x_more -> \(vector<32xf16>, vector<32xf16>\) \{\n"
             r"(?:[^\n]*\n)*?\s*scf\.yield %cr_x, %cr_x1 : vector<32xf16>, vector<32xf16>\n\s*\}\n", "", t)
    t = sub1(r"(scf\.yield [^\n]*), %x_rawn, %x_rawn1 : ([^\n]*), vector<32xf16>, vector<32xf16>$", r"\1 : \2", t)
    # lhs fragments from the global activation view
    rows = {}
    def lhs(mm):
        ind, v, r, k = mm.groups()
        rows[r] = None
        return (f"{ind}{v}_kg = index.add %k_origin, {k} : index\n"
                f"{ind}{v} = vector.fragment.load<lhs> %x_view[{r}_xg, {v}_kg] shape [%c16, %c16] : view<[%rows]x[%k]xf16> -> vector<8xf16>")
    t, n = re.subn(r"^(\s*)(%\w+) = vector\.fragment\.load<lhs> %x_stage_view\[(%\w+), (%\w+)\] shape \[%c16, %c16\] : view<256x72xf16> -> vector<8xf16>$", lhs, t, flags=re.M)
    assert n >= 16 and "%x_stage_view" not in t, n
    decl = "".join(f"  {r}_xv = index.add %row_origin, {r} : index\n  {r}_xg = index.assume {r}_xv [lt({r}_xv, %rows)] : index\n" for r in rows)
    t = sub1(r"^(  %row_origin = index\.mul %row_group, %c256 : index\n)", lambda mm: mm.group(1) + decl, t)
    t = sub1(r"%inv_view = buffer\.view %x_stage\[%origin\]", "%inv_view = buffer.view %w_stage[%origin]", t)
    assert "%x_stage" not in t.replace("%x_stage_row", "").replace("%x_stage_col", ""), "x_stage left"
    return t


def f16out(twin_text):
    """The `<K>_f16o_rdna4` kernel of a swiglu twin `<K>_rdna4`: the f32 result is stored as f16 (an f32 fragment stored into an f16
    view narrows; no row scale: the down GEMM that reads it takes scale 1) and the kernel writes the scales its consumer reads:
    scales_out[row] = (1, 1) for a live row (input scale != 0), (0, 0) for a dead row, from the tile's n-tile 0. It replaces
    `<K>` + g_row_scale_f16[_live] of the f32 result (dual_target group, program.py): no f32 round trip and no second pass."""
    old = re.search(r'kernel\.def target\(@rdna4\) export\("(\w+)"\)', twin_text).group(1)
    assert old.endswith("_rdna4") and "swiglu" in old, old
    new = old[:-len("_rdna4")] + "_f16o_rdna4"
    t = twin_text.replace(f'export("{old}") @{old}(', f'export("{new}") @{new}(', 1)
    assert t.count(", %y: buffer) {") == 1
    t = t.replace(", %y: buffer) {", ", %y: buffer, %scales_out: buffer) {", 1)
    assert t.count("%tile_offset = index.scale %tile_first, %four : index, offset -> offset") == 1
    t = t.replace("%tile_offset = index.scale %tile_first, %four : index, offset -> offset", "%tile_offset = index.scale %tile_first, %two : index, offset -> offset")
    t, n1 = re.subn(r"(view<\d+x\d+x)f32(, %y_layout>)", r"\1f16\2", t)
    assert n1 >= 3, n1
    live = "  %tile_live = scalar.cmpf one, %tile_any, %no_scale : f32\n"
    assert t.count(live) == 1, "f16out needs GEMM_SKIP_PADDING=1 (gen_llm's default): the dead-row scales are written where the tile skip is decided"
    t = t.replace(live, live + """  %so_view = buffer.view %scales_out[%origin] : buffer -> view<[%rows]x2xf32>
  %so_n0 = index.cmp eq, %out_group, %c0 : index
  %so_act = scalar.andi %so_n0, %skip_in : i1
  scf.if %so_act {
    %so_one = scalar.constant 1.0 : f32
    %so_live = scalar.cmpf one, %tile_scale, %no_scale : f32
    %so_val = scf.select %so_live, %so_one, %no_scale : f32
    view.store %so_val, %so_view[%tile_row, %c0] : f32, view<[%rows]x2xf32>
    view.store %so_val, %so_view[%tile_row, %c1] : f32, view<[%rows]x2xf32>
  }
""")
    return t


F16O = os.environ.get("GEMM_F16O", "")   # "swiglu": also emit the f16-output swiglu twins (used through f16o_fuse.py's groups)


def f16o_swiglu(cfg=None):
    """Whether this build fuses the swiglu GEMM with its row scale on gfx12: env GEMM_F16O=swiglu, or the model's llm_config key
    `rdna4_f16_ffn` (GEMM_F16O=0 turns either off). Always False with LOOM_RDNA4=0."""
    e = os.environ.get("GEMM_F16O", "")
    if not enabled() or e.lower() in ("0", "off", "no", "false"):
        return False
    return "swiglu" in e or bool((cfg or {}).get("rdna4_f16_ffn"))


def with_twins(text):
    """text with `K_rdna4` appended right after every WMMA kernel K (no-op unless enabled())."""
    if not enabled():
        return text
    out = []
    # a kernel runs from its `kernel.def` to the closing "kernel.return\n}" line
    parts = re.split(r"(?m)^(?=kernel\.def )", text)
    for p in parts:
        out.append(p)
        if p.startswith("kernel.def "):
            k = kernel_text(p)
            if is_wmma(k):
                tw = twin(k)
                out.append(tw.rstrip("\n") + "\n\n")
                if os.environ.get("GEMM_F16O_ON") == "swiglu" and "swiglu" in k.split("\n", 1)[0]:
                    out.append(f16out(tw).rstrip("\n") + "\n\n")
    return "".join(out)
