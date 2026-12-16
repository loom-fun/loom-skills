"""decode.head.gemm_from (HEAD_GEMM_FROM, default 0 = off): the output head of an epoch with more than N selected spans as one WMMA GEMM.

The int8 head matvecs (g_head_mv*_q8, gen_llm.head_mv_whole) read the whole head once per 16 spans: at 64 live streams that is four
passes over the 834 MB Q6_K matrix (Qwen3.5-9B R9700: 2.1 ms per pass, 4 passes at 64 streams, 2 at 32). The WMMA GEMM of the trunk (gen_gemm.gemm,
64x64 tiles) reads it once for up to 64 spans. Three launches replace the matvec's last variant (spans > N):

  g_head_gather16[rows]   the last-token row of each selected span, scaled to the power-of-two f16 GEMM operand of g_row_scale_f16
                          (x16[r] = f16(x[tok] * scale), scales[r] = (scale, 1 / scale)); a span that is not selected or not live is a dead row
                          (scale 0: the GEMM skips a tile of dead rows, a dead row of a live tile computes zeros)
  g_gemm_<fmt>_store      logits[r][vocab] = x16 W^T * inverse, straight into %logits (the matvec's layout: [span][vocab] f32)
  g_head_chunk[spans]     the matvec's per-chunk partials from those logits: (bits of the chunk's largest logit, the lowest row of it)

g_hist_penalize, g_head_topk and g_head_select run unchanged after either path. The activations are f16 (the trunk's own GEMM operand)
instead of int8, so a stream's near-tie can differ from the matvec's: the same difference the trunk's GEMM / matvec switch at 17 tokens makes.
The logits buffers are sized for the rows rounded up to 64 (the GEMM stores whole tiles)."""
import os

ENV = "HEAD_GEMM_FROM"
TILE = 64


def from_spans():
    """The span count above which the head is a GEMM (0 = never)."""
    return int(os.environ.get("HEAD_GEMM_FROM", "0") or 0)


def usable(vocab, hidden, fmt):
    """The GEMM kernel's launch contract: n in [64, 262144] and a multiple of 64; k a multiple of the format's block."""
    return fmt in ("q4_k", "q5_k", "q6_k", "q8_0") and 64 <= vocab <= 262144 and vocab % TILE == 0 and hidden % 256 == 0 and vocab % 128 == 0


def kernels(vocab, hidden):
    chunks = vocab // 128
    k4 = hidden // 4
    return f'''
// decode.head.gemm_from (gen_head_gemm.py): the f16 GEMM operand of the selected spans' last tokens.
kernel.def export("g_head_gather16") @g_head_gather16(%rows: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%rows, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%rows_arg: index, %spans_arg: index, %tokens_arg: index, %metadata: buffer, %x: buffer, %scales: buffer, %x16: buffer) {{
  %rows = index.assume %rows_arg [range(%rows_arg, 1, 8192)] : index
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %row_id = kernel.workgroup.id<x> : index
  %row = index.assume %row_id [lt(%row_id, %rows)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c16o = index.constant 16 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %zero_f = scalar.constant 0.0 : f32
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %false = scalar.constant false : i1
  %header = buffer.view %metadata[%zero] : buffer -> view<4xi32>
  %count32 = view.load %header[0] : view<4xi32> -> i32
  %count_bound = scalar.assume %count32 [range(%count32, 0, 8192)] : i32
  %count = index.cast %count_bound : i32 to index
  %packets = buffer.view %metadata[%c16o] : buffer -> view<[%spans]x9xi32>
  %in_s = index.cmp ult, %row, %spans : index
  %in_c = index.cmp ult, %row, %count : index
  %in = scalar.andi %in_s, %in_c : i1
  %row_live, %token = scf.if %in -> (i1, index) {{
    %sp = index.assume %row [lt(%row, %spans)] : index
    %flags = view.load %packets[%sp, 6] : view<[%spans]x9xi32> -> i32
    %bits = scalar.andi %flags, %c1_i32 : i32
    %selected = scalar.cmpi ne, %bits, %c0_i32 : i32
    %length32 = view.load %packets[%sp, 0] : view<[%spans]x9xi32> -> i32
    %input32 = view.load %packets[%sp, 4] : view<[%spans]x9xi32> -> i32
    %last32 = scalar.addi %input32, %length32 : i32
    %tok32 = scalar.subi %last32, %c1_i32 : i32
    %tok_low = scalar.maxsi %tok32, %c0_i32 : i32
    %tok_bound = scalar.assume %tok_low [range(%tok_low, 0, 8191)] : i32
    %tok_value = index.cast %tok_bound : i32 to index
    %one_l = index.constant 1 : index
    %tokens_last = index.sub %tokens, %one_l : index
    %tok_safe = index.min %tok_value, %tokens_last : index
    scf.yield %selected, %tok_safe : i1, index
  }} else {{
    scf.yield %false, %c0 : i1, index
  }}
  %tok = index.assume %token [lt(%token, %tokens)] : index
  %c4 = index.constant 4 : index
  %k4 = index.constant {k4} : index
  %x4_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{k4}x4xf32>
  %h4_view = buffer.view %x16[%zero] : buffer -> view<[%rows]x{k4}x4xf16>
  %zero4 = vector.splat %zero_f : vector<4xf32>
  %local = scf.for %c = [%lane to %k4 step %c256](%m = %zero_f : f32) -> (f32) {{
    %bc = index.assume %c [lt(%c, %k4)] : index
    %v_raw = vector.load %x4_view[%tok, %bc, %c0] : view<[%tokens]x{k4}x4xf32> -> vector<4xf32>
    %v = scf.select %row_live, %v_raw, %zero4 : vector<4xf32>
    %a = vector.absf %v : vector<4xf32>
    %n = vector.reduce<maxnumf> %a, %m : vector<4xf32>, f32
    scf.yield %n : f32
  }}
  %maximum = kernel.workgroup.reduce<maxnumf> %local : f32
  %mbits = scalar.bitcast %maximum : f32 to i32
  %c23 = scalar.constant 23 : i32
  %c255 = scalar.constant 255 : i32
  %shifted = scalar.shrui %mbits, %c23 : i32
  %biased = scalar.andi %shifted, %c255 : i32
  %c127 = scalar.constant 127 : i32
  %c13 = scalar.constant 13 : i32
  %c100 = scalar.constant 100 : i32
  %unbiased = scalar.subi %biased, %c127 : i32
  %raw_e = scalar.subi %unbiased, %c13 : i32
  %positive = scalar.maxsi %raw_e, %c0_i32 : i32
  %e = scalar.minsi %positive, %c100 : i32
  %scale_exp = scalar.subi %c127, %e : i32
  %inverse_exp = scalar.addi %c127, %e : i32
  %scale_bits = scalar.shli %scale_exp, %c23 : i32
  %inverse_bits = scalar.shli %inverse_exp, %c23 : i32
  %scale_l = scalar.bitcast %scale_bits : i32 to f32
  %inverse_l = scalar.bitcast %inverse_bits : i32 to f32
  %scale = scf.select %row_live, %scale_l, %zero_f : f32
  %inverse = scf.select %row_live, %inverse_l, %zero_f : f32
  %scale4 = vector.splat %scale : vector<4xf32>
  scf.for %c = [%lane to %k4 step %c256] {{
    %bc = index.assume %c [lt(%c, %k4)] : index
    %v_raw2 = vector.load %x4_view[%tok, %bc, %c0] : view<[%tokens]x{k4}x4xf32> -> vector<4xf32>
    %v = scf.select %row_live, %v_raw2, %zero4 : vector<4xf32>
    %sv = vector.mulf %v, %scale4 : vector<4xf32>
    %hv = vector.fptrunc %sv : vector<4xf32> to vector<4xf16>
    vector.store %hv, %h4_view[%row, %bc, %c0] : vector<4xf16>, view<[%rows]x{k4}x4xf16>
  }}
  %first = index.cmp eq, %lane, %c0 : index
  scf.if %first {{
    %s_view = buffer.view %scales[%zero] : buffer -> view<[%rows]x2xf32>
    view.store %scale, %s_view[%row, %c0] : f32, view<[%rows]x2xf32>
    view.store %inverse, %s_view[%row, %c1] : f32, view<[%rows]x2xf32>
  }}
  kernel.return
}}

// decode.head.gemm_from: the head matvec's per-chunk partials (best logit bits, its lowest row) of a span's GEMM logits.
kernel.def export("g_head_chunk") @g_head_chunk(%spans: index) {{
  %c1 = index.constant 1 : index
  %c128 = index.constant 128 : index
  %chunks = index.constant {chunks} : index
  kernel.launch.config workgroups(%spans, %chunks, %c1) workgroup_size(%c128, %c1, %c1) : index
}} launch(%spans_arg: index, %metadata: buffer, %partials: buffer, %logits: buffer) {{
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %span_id = kernel.workgroup.id<x> : index
  %span = index.assume %span_id [lt(%span_id, %spans)] : index
  %chunk_id = kernel.workgroup.id<y> : index
  %chunk = index.assume %chunk_id [range(%chunk_id, 0, {chunks - 1})] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 127)] : index
  %zero = index.constant 0 : offset
  %c16o = index.constant 16 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c128 = index.constant 128 : index
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %false = scalar.constant false : i1
  %header = buffer.view %metadata[%zero] : buffer -> view<4xi32>
  %count32 = view.load %header[0] : view<4xi32> -> i32
  %count_bound = scalar.assume %count32 [range(%count32, 0, 8192)] : i32
  %count = index.cast %count_bound : i32 to index
  %packets = buffer.view %metadata[%c16o] : buffer -> view<[%spans]x9xi32>
  %in_c = index.cmp ult, %span, %count : index
  %live = scf.if %in_c -> (i1) {{
    %flags = view.load %packets[%span, 6] : view<[%spans]x9xi32> -> i32
    %bits = scalar.andi %flags, %c1_i32 : i32
    %selected = scalar.cmpi ne, %bits, %c0_i32 : i32
    scf.yield %selected : i1
  }} else {{
    scf.yield %false : i1
  }}
  scf.if %live {{
    %logit_view = buffer.view %logits[%zero] : buffer -> view<[%spans]x{chunks * 128}xf32>
    %partial_view = buffer.view %partials[%zero] : buffer -> view<[%spans]x{chunks}x2xi32>
    %base = index.mul %chunk, %c128 : index
    %row = index.add %base, %lane : index
    %lrow = index.assume %row [range(%row, 0, {chunks * 128 - 1})] : index
    %v = view.load %logit_view[%span, %lrow] : view<[%spans]x{chunks * 128}xf32> -> f32
    %best = kernel.workgroup.reduce<maxnumf> %v : f32
    %is_best = scalar.cmpf oeq, %v, %best : f32
    %row32 = index.cast %lrow : index to i32
    %big = scalar.constant 2147483647 : i32
    %candidate = scf.select %is_best, %row32, %big : i32
    %winner = kernel.workgroup.reduce<minsi> %candidate : i32
    %first = index.cmp eq, %lane, %c0 : index
    scf.if %first {{
      %bits_value = scalar.bitcast %best : f32 to i32
      view.store %bits_value, %partial_view[%span, %chunk, %c0] : i32, view<[%spans]x{chunks}x2xi32>
      view.store %winner, %partial_view[%span, %chunk, %c1] : i32, view<[%spans]x{chunks}x2xi32>
    }}
  }}
  kernel.return
}}
'''
