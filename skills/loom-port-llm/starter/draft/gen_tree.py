"""Tree drafts for DFlash2 (SPEC_TREE=1, choice draft.propose.tree): the verified span is the most likely TREE of candidates, not one chain.

The DFlash2 selector scores 16 candidates per position. The chain drafts the best one at every position, so the last tokens of a depth-7 chain
are read only when everything before them was right (Muse-Glimmer 1.5: 11 % of the steps), while the right token at the first break is the
second-best candidate in 36 % and the third or fourth in 24 % of the breaks. With the same `depth` drafted tokens per span:

- g_dfl_tree (instead of g_dfl_chain) grows the tree best first: it expands a node (the candidates of the next position rescored with the
  node's token, softmax over the 16), queues the TOP best with probability = the node's times theirs, and takes the most probable queued
  candidate as the next node. Nodes come out parents first. A chain is published exactly as before; a real tree carries, in each drafted id,
  TREE_FLAG and its parent's index in the span (bits 20-22; the ids are below 2^20).
- Verification: g_tree_info takes the flags off the ids again, gives every node its sequence position (start + tree depth) and its path (token info
  word 2: 1 | path << 1, nibble i = the span index of the ancestor at depth i + 1, the node itself last). Its K/V go to the cache slot of its
  span index (siblings share a position). g_attention_split reads the keys of positions inside the span from the slots of the token's own path, in
  position order: the same keys in the same order as an undrafted token reads, so the rounding is the same too.
- g_spec_accept walks from the anchor to the child that equals the prediction, as deep as it goes. When that path left the chain, g_tree_commit moves the accepted path's K/V, drafter features, ids and history-ring entries to where a chain would have put them; everything after is unchanged.

- Past SEG_MIN (SPEC_TREE_LONG=1) the split-K MMA tile (g_attention_dsplit, attn_rules.DSPLIT with the sliding layers) computes the span's tokens together, as columns of one
  key tile: a tree span is grouped by its cache slots, which are consecutive like a chain's positions, and each column masks the span's keys that
  are not on its path. Its keys sit in other rows of the tile than an undrafted token's, so sums there may round differently.

Trees have 8-token spans; a longer span (draft depth past 7, draft.depth.adaptive_low) is a chain and its path words stay empty.
A span also stays a chain when the epoch takes the flash (64+ token) attention, when it would cross SEG_MIN or an absolute chunk of the split-K attention (or
anywhere past SEG_MIN without SPEC_TREE_LONG or that attention), with image input, and for penalized requests (their history ring is indexed by position)."""
import os
import re

TREE_FLAG = 1 << 23
WIDTH = 8           # span tokens of a tree (anchor + depth 7): a path is up to 7 nibbles
TOP = int(os.environ.get("SPEC_TREE_TOP", "4"))   # candidates queued per expanded node
assert 1 <= TOP <= 16, "SPEC_TREE_TOP: 1 to 16, the selector's candidates per position"
LONG = os.environ.get("SPEC_TREE_LONG", "0").strip().lower() not in ("", "0", "false", "no", "off")   # trees past seg_min (choice draft.propose.tree.long)
LIMIT = 32          # most epoch tokens of a tree: the verifier's shape is then at most 32 (its attention becomes the flash tile at 64)


def on():
    return os.environ.get("SPEC_TREE", "0").strip().lower() not in ("", "0", "false", "no", "off")


HELPERS = """
// SPEC_TREE: a token's path word (token info word 2 >> 1): the nibbles' count is its depth in the span's tree (0: a chain token).
func.def inline @g_tree_depth(%live: i32) -> (i32) {
  %one = scalar.constant 1 : i32
  %zero = scalar.constant 0 : i32
  %fifteen = scalar.constant 15 : i32
  %path = scalar.shrui %live, %one : i32
""" + "".join(f"""  %s{i} = scalar.constant {4 * i} : i32
  %w{i} = scalar.shrui %path, %s{i} : i32
  %n{i} = scalar.andi %w{i}, %fifteen : i32
  %u{i} = scalar.cmpi ne, %n{i}, %zero : i32
  %b{i} = scalar.extui %u{i} : i1 to i32
""" for i in range(WIDTH - 1)) + "".join(f"  %d{i} = scalar.addi %{'d%d' % (i - 1) if i > 1 else 'b0'}, %b{i} : i32\n" for i in range(1, WIDTH - 1)) + f"""  func.return %d{WIDTH - 2} : i32
}}

// The cache slot (a sequence position) of a token: its own position, or span start + span index for a tree node.
func.def inline @g_tree_slot(%position: i32, %live: i32) -> (i32) {{
  %one = scalar.constant 1 : i32
  %zero = scalar.constant 0 : i32
  %four = scalar.constant 2 : i32
  %fifteen = scalar.constant 15 : i32
  %path = scalar.shrui %live, %one : i32
  %tree = scalar.cmpi ne, %path, %zero : i32
  %depth = func.call @g_tree_depth(%live) : (i32) -> (i32)
  %last_raw = scalar.subi %depth, %one : i32
  %last = scalar.maxsi %last_raw, %zero : i32
  %shift = scalar.shli %last, %four : i32
  %own = scalar.shrui %path, %shift : i32
  %index = scalar.andi %own, %fifteen : i32
  %base = scalar.subi %position, %depth : i32
  %at = scalar.addi %base, %index : i32
  %slot = scf.select %tree, %at, %position : i32
  func.return %slot : i32
}}
"""


def info_kernel():
    MW = span_width()
    return f"""
// SPEC_TREE: per speculative span: strip the tree words off the drafted ids, record every token's parent and path (%tree: [token][parent, path word]),
// and give the nodes of a real tree their position and path in the token info.
kernel.def export("g_tree_info") @g_tree_info(%spans: index) {{
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%spans, %c1, %c1) workgroup_size(%c1, %c1, %c1) : index
}} launch(%spans_arg: index, %tokens_arg: index, %metadata: buffer, %ids: buffer, %info: buffer, %tree: buffer) {{
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %span_id = kernel.workgroup.id<x> : index
  %span = index.assume %span_id [lt(%span_id, %spans)] : index
  %zero = index.constant 0 : offset
  %c16 = index.constant 16 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c8 = index.constant 8 : index
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %c2_i32 = scalar.constant 2 : i32
  %c4_i32 = scalar.constant 4 : i32
  %c7_i32 = scalar.constant 7 : i32
  %c20_i32 = scalar.constant 20 : i32
  %flag_i32 = scalar.constant {TREE_FLAG} : i32
  %id_mask = scalar.constant {(1 << 20) - 1} : i32
  %header = buffer.view %metadata[%zero] : buffer -> view<4xi32>
  %count32 = view.load %header[0] : view<4xi32> -> i32
  %mixed_word = view.load %header[2] : view<4xi32> -> i32
  %mixed = scalar.cmpi ne, %mixed_word, %c0_i32 : i32
  %stride = scf.select %mixed, %c8, %c1 : index
  %n_ids = index.mul %tokens, %stride : index
  %ids_flat = buffer.view %ids[%zero] : buffer -> view<[%n_ids]xi32>
  %count_b = scalar.assume %count32 [range(%count32, 0, 8192)] : i32
  %count = index.cast %count_b : i32 to index
  %records = buffer.view %metadata[%c16] : buffer -> view<[%spans]x9xi32>
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %tree_view = buffer.view %tree[%zero] : buffer -> view<[%tokens]x2xi32>
  %flags = view.load %records[%span, 6] : view<[%spans]x9xi32> -> i32
  %spec_bits = scalar.andi %flags, %c4_i32 : i32
  %spec = scalar.cmpi ne, %spec_bits, %c0_i32 : i32
  %in = index.cmp ult, %span, %count : index
  %go = scalar.andi %in, %spec : i1
  scf.if %go {{
    %length32 = view.load %records[%span, 0] : view<[%spans]x9xi32> -> i32
    %start32 = view.load %records[%span, 1] : view<[%spans]x9xi32> -> i32
    %cursor32 = view.load %records[%span, 4] : view<[%spans]x9xi32> -> i32
    %length_b = scalar.assume %length32 [range(%length32, 1, {MW})] : i32
    %length = index.cast %length_b : i32 to index
    %cursor_b = scalar.assume %cursor32 [range(%cursor32, 0, 8191)] : i32
    %cursor = index.cast %cursor_b : i32 to index
    %a0 = index.assume %cursor [range(%cursor, 0, 8191), lt(%cursor, %tokens)] : index
    view.store %c0_i32, %tree_view[%a0, 0] : i32, view<[%tokens]x2xi32>
    view.store %c1_i32, %tree_view[%a0, 1] : i32, view<[%tokens]x2xi32>
    scf.for %i = [%c1 to %length step %c1] {{
      %t_raw = index.add %cursor, %i : index
      %t = index.assume %t_raw [range(%t_raw, 0, 8191), lt(%t_raw, %tokens)] : index
      %e_raw = index.mul %t, %stride : index
      %e = index.assume %e_raw [range(%e_raw, 0, 65535), lt(%e_raw, %n_ids)] : index
      %word = view.load %ids_flat[%e] : view<[%n_ids]xi32> -> i32
      %flag_bits = scalar.andi %word, %flag_i32 : i32
      %flagged = scalar.cmpi ne, %flag_bits, %c0_i32 : i32
      %i32 = index.cast %i : index to i32
      %before = scalar.subi %i32, %c1_i32 : i32
      %up = scalar.shrui %word, %c20_i32 : i32
      %named = scalar.andi %up, %c7_i32 : i32
      %parent = scf.select %flagged, %named, %before : i32
      view.store %parent, %tree_view[%t, 0] : i32, view<[%tokens]x2xi32>
      scf.if %flagged {{
        %id = scalar.andi %word, %id_mask : i32
        view.store %id, %ids_flat[%e] : i32, view<[%n_ids]xi32>
        %parent_b = scalar.assume %parent [range(%parent, 0, 7)] : i32
        %parent_ix = index.cast %parent_b : i32 to index
        %p_raw = index.add %cursor, %parent_ix : index
        %p = index.assume %p_raw [range(%p_raw, 0, 8191), lt(%p_raw, %tokens)] : index
        %above = view.load %tree_view[%p, 1] : view<[%tokens]x2xi32> -> i32
        %up_depth = func.call @g_tree_depth(%above) : (i32) -> (i32)
        %nib = scalar.shli %up_depth, %c2_i32 : i32
        %nib1 = scalar.addi %nib, %c1_i32 : i32
        %mine = scalar.shli %i32, %nib1 : i32
        %path = scalar.ori %above, %mine : i32
        %depth = scalar.addi %up_depth, %c1_i32 : i32
        %position = scalar.addi %start32, %depth : i32
        view.store %path, %tree_view[%t, 1] : i32, view<[%tokens]x2xi32>
        view.store %position, %info_view[%t, 1] : i32, view<[%tokens]x4xi32>
        view.store %path, %info_view[%t, 2] : i32, view<[%tokens]x4xi32>
      }} else {{
        view.store %c1_i32, %tree_view[%t, 1] : i32, view<[%tokens]x2xi32>
      }}
    }}
  }}
  kernel.return
}}
"""


def commit_kernel(planes, position_bytes, feat):
    """planes: K and V planes of the target cache; feat: f32 features per token (the drafter's taps)."""
    assert position_bytes % 512 == 0 and feat % 128 == 0
    kw, fw = position_bytes // 512, feat // 128
    kv = planes * kw
    return f"""
// SPEC_TREE: move the accepted path of a tree span to consecutive span indices: grid y = the K/V planes ({planes} x {kw} parts of 128 words), then the
// drafter features ({fw} parts); lane 0 of the first part also moves the ids and rewrites the history ring. Depth i takes span index path[i] >= i and
// the depths go in order, so no source is overwritten before it is read.
kernel.def export("g_tree_commit") @g_tree_commit(%spans: index) {{
  %c1 = index.constant 1 : index
  %parts = index.constant {kv + fw} : index
  %lanes = index.constant 128 : index
  kernel.launch.config workgroups(%spans, %parts, %c1) workgroup_size(%lanes, %c1, %c1) : index
}} launch(%spans_arg: index, %tokens_arg: index, %context_arg: index, %pool_arg: index, %metadata: buffer, %paths: buffer, %ids: buffer, %origins: buffer, %arena: buffer, %features: buffer) {{
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %context = index.assume %context_arg [range(%context_arg, 16, 262144)] : index
  %pool = index.assume %pool_arg [range(%pool_arg, 16, 2147483584)] : index
  %span_id = kernel.workgroup.id<x> : index
  %span = index.assume %span_id [lt(%span_id, %spans)] : index
  %part_id = kernel.workgroup.id<y> : index
  %part = index.assume %part_id [range(%part_id, 0, {kv + fw - 1})] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 127)] : index
  %zero = index.constant 0 : offset
  %c16 = index.constant 16 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c8 = index.constant 8 : index
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %c2_i32 = scalar.constant 2 : i32
  %c15_i32 = scalar.constant 15 : i32
  %header = buffer.view %metadata[%zero] : buffer -> view<4xi32>
  %count32 = view.load %header[0] : view<4xi32> -> i32
  %count_b = scalar.assume %count32 [range(%count32, 0, 8192)] : i32
  %count = index.cast %count_b : i32 to index
  %in = index.cmp ult, %span, %count : index
  %paths_view = buffer.view %paths[%zero] : buffer -> view<[%spans]xi32>
  %path = scf.if %in -> (i32) {{
    %pw = view.load %paths_view[%span] : view<[%spans]xi32> -> i32
    scf.yield %pw : i32
  }} else {{
    scf.yield %c0_i32 : i32
  }}
  %moves = scalar.cmpi ne, %path, %c0_i32 : i32
  scf.if %moves {{
    %records = buffer.view %metadata[%c16] : buffer -> view<[%spans]x9xi32>
    %start32 = view.load %records[%span, 1] : view<[%spans]x9xi32> -> i32
    %row32 = view.load %records[%span, 3] : view<[%spans]x9xi32> -> i32
    %cursor32 = view.load %records[%span, 4] : view<[%spans]x9xi32> -> i32
    %start_b = scalar.assume %start32 [range(%start32, 0, 262143)] : i32
    %start = index.cast %start_b : i32 to index
    %row_b = scalar.assume %row32 [range(%row32, 0, 2147483646)] : i32
    %row = index.cast %row_b : i32 to index
    %cursor_b = scalar.assume %cursor32 [range(%cursor32, 0, 8191)] : i32
    %cursor = index.cast %cursor_b : i32 to index
    %c15 = index.constant 15 : index
    %cpage = index.constant 16 : index
    %padded = index.add %context, %c15 : index
    %blocks = index.div %padded, %cpage : index
    %kv_parts = index.constant {kv} : index
    %is_kv = index.cmp ult, %part, %kv_parts : index
    %ckw = index.constant {kw} : index
    %plane_raw = index.div %part, %ckw : index
    %plane = index.assume %plane_raw [range(%plane_raw, 0, {planes + (fw + kw - 1) // kw})] : index
    %within = index.rem %part, %ckw : index
    %part_bytes = index.constant 512 : offset
    %within_off = index.scale %within, %part_bytes : index, offset -> offset
    %feat_words = index.constant {feat} : index
    %feat_total = index.mul %tokens, %feat_words : index
    %feat_view = buffer.view %features[%zero] : buffer -> view<[%feat_total]xf32>
    %c128 = index.constant 128 : index
    %first_part = index.cmp eq, %part, %c0 : index
    %first_lane = index.cmp eq, %lane, %c0 : index
    %leader = scalar.andi %first_part, %first_lane : i1
    %mixed_word = view.load %header[2] : view<4xi32> -> i32
    %mixed = scalar.cmpi ne, %mixed_word, %c0_i32 : i32
    %stride = scf.select %mixed, %c8, %c1 : index
    %n_ids = index.mul %tokens, %stride : index
    %ids_flat = buffer.view %ids[%zero] : buffer -> view<[%n_ids]xi32>
{{RING}}    %cw = index.constant {WIDTH} : index
    scf.for %i = [%c1 to %cw step %c1] {{
      %i32 = index.cast %i : index to i32
      %im = scalar.subi %i32, %c1_i32 : i32
      %sh = scalar.shli %im, %c2_i32 : i32
      %nw = scalar.shrui %path, %sh : i32
      %from32 = scalar.andi %nw, %c15_i32 : i32
      %have = scalar.cmpi ne, %from32, %c0_i32 : i32
      %other = scalar.cmpi ne, %from32, %i32 : i32
      %move = scalar.andi %have, %other : i1
      %from_b = scalar.assume %from32 [range(%from32, 0, 7)] : i32
      %from = index.cast %from_b : i32 to index
      scf.if %move {{
        scf.if %is_kv {{
          %ps = index.add %start, %from : index
          %pd = index.add %start, %i : index
          %so = func.call @g_kv_offset(%origins, %row, %ps, %blocks, %plane, %pool) : (buffer, index, index, index, index, index) -> (offset)
          %do = func.call @g_kv_offset(%origins, %row, %pd, %blocks, %plane, %pool) : (buffer, index, index, index, index, index) -> (offset)
          %so2 = index.add %so, %within_off : offset
          %do2 = index.add %do, %within_off : offset
          %sv = buffer.view %arena[%so2] : buffer -> view<128xi32>
          %dv = buffer.view %arena[%do2] : buffer -> view<128xi32>
          %v = view.load %sv[%lane] : view<128xi32> -> i32
          view.store %v, %dv[%lane] : i32, view<128xi32>
        }} else {{
          %fp = index.sub %part, %kv_parts : index
          %fw = index.mul %fp, %c128 : index
          %fl = index.add %fw, %lane : index
          %ts = index.add %cursor, %from : index
          %td = index.add %cursor, %i : index
          %ss = index.mul %ts, %feat_words : index
          %ds = index.mul %td, %feat_words : index
          %se = index.add %ss, %fl : index
          %de = index.add %ds, %fl : index
          %seb = index.assume %se [lt(%se, %feat_total)] : index
          %deb = index.assume %de [lt(%de, %feat_total)] : index
          %v = view.load %feat_view[%seb] : view<[%feat_total]xf32> -> f32
          view.store %v, %feat_view[%deb] : f32, view<[%feat_total]xf32>
        }}
      }}
      %both = scalar.andi %have, %leader : i1
      scf.if %both {{
        %ts = index.add %cursor, %from : index
        %td = index.add %cursor, %i : index
        %es = index.mul %ts, %stride : index
        %ed = index.mul %td, %stride : index
        %esb = index.assume %es [range(%es, 0, 65535), lt(%es, %n_ids)] : index
        %edb = index.assume %ed [range(%ed, 0, 65535), lt(%ed, %n_ids)] : index
        %id = view.load %ids_flat[%esb] : view<[%n_ids]xi32> -> i32
        view.store %id, %ids_flat[%edb] : i32, view<[%n_ids]xi32>
{{RING_STORE}}      }}
    }}
  }}
  kernel.return
}}
"""


RING = """    %origin_stride = index.constant 40 : offset
    %origin_at = index.scale %row, %origin_stride : index, offset -> offset
    %origin_record = buffer.view %origins[%origin_at] : buffer -> view<5xi64>
    %write64 = view.load %origin_record[1] : view<5xi64> -> i64
    %writer_bound = scalar.assume %write64 [range(%write64, 0, 9223372036854775807)] : i64
    %writer_base = index.cast %writer_bound : i64 to offset
    %ring_offset = index.constant {off} : offset
    %ring_at = index.add %writer_base, %ring_offset : offset
    %ring = buffer.view %arena[%ring_at] : buffer -> view<128xi32>
"""
RING_STORE = """        %rp = scalar.addi %start32, %i32 : i32
        %ring_mask = scalar.constant 127 : i32
        %rs32 = scalar.andi %rp, %ring_mask : i32
        %rs_b = scalar.assume %rs32 [range(%rs32, 0, 127)] : i32
        %rs = index.cast %rs_b : i32 to index
        view.store %id, %ring[%rs] : i32, view<128xi32>
"""


def span_width():
    """The widest span the package verifies (gen_draft.max_width): WIDTH, or up to 16 tokens, always chains."""
    import gen_draft
    return gen_draft.max_width()


def one(text, old, new, what):
    assert text.count(old) == 1, f"SPEC_TREE: {what}: {text.count(old)} matches"
    return text.replace(old, new)


def kernel_at(text, name):
    a = re.search(rf'^kernel\.def (?:target\(@\w+\) )?export\("{name}"\)', text, re.M).start()
    return a, text.index("\n}\n", text.index("} launch(", a) + 2) + 3


def patch_kernel(text, name, f):
    a, b = kernel_at(text, name)
    return text[:a] + f(text[a:b]) + text[b:]


def patch_store(k):
    old = "%position_bound = scalar.assume %position_low ["
    assert k.count(old) == 1 and k.count("%position,") == 1, "rope store"
    a = k.index(old)
    a = k.rindex("\n", 0, a) + 1
    ind = k[a:len(k)][: len(k[a:]) - len(k[a:].lstrip())]
    k = k[:a] + f"{ind}%tree_slot32 = func.call @g_tree_slot(%position_low, %live32) : (i32, i32) -> (i32)\n" + k[a:]
    return k.replace(old + "range(%position_low,", "%position_bound = scalar.assume %tree_slot32 [range(%tree_slot32,", 1)


def patch_split(k):
    """The keys of positions inside a tree span come from the slots of the token's path."""
    kos = re.findall(r"^( *)%ko(\d+) = index\.add %kb_off, %kd\2 : offset\n", k, re.M)
    U = len(kos)
    assert U and [int(n) for _, n in kos] == list(range(U)), "split kernel keys"
    for _, n in kos:
        k = re.sub(rf"^ *%ko{n} = index\.add %kb_off, %kd{n} : offset\n", "", k, count=1, flags=re.M)
    pb = int(re.search(r"%position_bytes_v = index\.constant (\d+) : offset", k).group(1))
    m = re.search(r"^( *)%m_final, [^\n]*scf\.for %j = [^\n]*\n", k, re.M)
    call = re.search(r"^( *)%kb_off = func\.call @g_kv_offset\(([^)]*)\) : \([^)]*\) -> \(offset\)\n", k, re.M)
    assert m and call and call.start() > m.start()
    args = [x.strip() for x in call.group(2).split(",")]
    assert args[2] == "%j", args
    off = lambda p: ", ".join(args[:2] + [p] + args[3:])
    pre = f"""    // SPEC_TREE: the span's first position (the token's own when it is no tree node) and the two cache pages its slots lie in
    %tr_depth = func.call @g_tree_depth(%live32) : (i32) -> (i32)
    %tr_one = scalar.constant 1 : i32
    %tr_path = scalar.shrui %live32, %tr_one : i32
    %tr_on = scalar.cmpi ne, %tr_path, %c0_i32 : i32
    %tr_base32 = scalar.subi %position32, %tr_depth : i32
    %tr_base_b = scalar.assume %tr_base32 [range(%tr_base32, 0, 262143)] : i32
    %tr_base = index.cast %tr_base_b : i32 to index
    %tr_c16 = index.constant 16 : index
    %tr_far0 = index.constant {WIDTH - 1} : index
    %tr_far = scf.select %tr_on, %tr_far0, %c0 : index
    %tr_end = index.add %tr_base, %tr_far : index
    %tr_pga = index.div %tr_base, %tr_c16 : index
    %tr_pge = index.div %tr_end, %tr_c16 : index
    %tr_c1p = index.constant 1 : index
    %tr_pgl = index.sub {args[3]}, %tr_c1p : index
    %tr_pgb = index.min %tr_pge, %tr_pgl : index   // a short span at the context's end: the last page
    %tr_pa = index.mul %tr_pga, %tr_c16 : index
    %tr_pb = index.mul %tr_pgb, %tr_c16 : index
    %tr_oa = func.call @g_kv_offset({off("%tr_pa")}) : (buffer, index, index, index, index, index) -> (offset)
    %tr_ob = func.call @g_kv_offset({off("%tr_pb")}) : (buffer, index, index, index, index, index) -> (offset)
"""
    names = ", ".join(f"%ko{n}" for n in range(U)); types = ", ".join(["offset"] * U)
    t = [f"      %tr_jl = index.constant {U - 1} : index\n      %tr_jend = index.add %j, %tr_jl : index\n      %tr_reach = index.cmp ugt, %tr_jend, %tr_base : index\n"
         "      %tr_blk = scalar.andi %tr_on, %tr_reach : i1\n"
         f"      %tr_pbytes = index.constant {pb} : offset\n      %tr_c7 = scalar.constant {WIDTH - 1} : i32\n      %tr_c15 = scalar.constant 15 : i32\n      %tr_c2 = scalar.constant 2 : i32\n"
         f"      {names} = scf.if %tr_blk -> ({types}) {{\n"]
    for n in range(U):
        t.append(f"""        %tu{n} = index.constant {n} : index
        %tk{n} = index.add %j, %tu{n} : index
        %tin{n} = index.cmp ugt, %tk{n}, %tr_base : index
        %tk32_{n} = index.cast %tk{n} : index to i32
        %trel{n} = scalar.subi %tk32_{n}, %tr_base32 : i32
        %trm{n} = scalar.subi %trel{n}, %tr_one : i32
        %trl{n} = scalar.maxsi %trm{n}, %c0_i32 : i32
        %trc{n} = scalar.minsi %trl{n}, %tr_c7 : i32
        %tsh{n} = scalar.shli %trc{n}, %tr_c2 : i32
        %tnw{n} = scalar.shrui %tr_path, %tsh{n} : i32
        %tnb{n} = scalar.andi %tnw{n}, %tr_c15 : i32
        %tnb_b{n} = scalar.assume %tnb{n} [range(%tnb{n}, 0, 15)] : i32
        %tix{n} = index.cast %tnb_b{n} : i32 to index
        %tsl{n} = index.add %tr_base, %tix{n} : index
        %tpg{n} = index.div %tsl{n}, %tr_c16 : index
        %tsame{n} = index.cmp eq, %tpg{n}, %tr_pga : index
        %tpo{n} = scf.select %tsame{n}, %tr_oa, %tr_ob : offset
        %twi{n} = index.rem %tsl{n}, %tr_c16 : index
        %twb{n} = index.scale %twi{n}, %tr_pbytes : index, offset -> offset
        %tao{n} = index.add %tpo{n}, %twb{n} : offset
        %tkd{n} = index.constant {n * pb} : offset
        %tno{n} = index.add %kb_off, %tkd{n} : offset
        %tro{n} = scf.select %tin{n}, %tao{n}, %tno{n} : offset
""")
    t.append(f"        scf.yield {', '.join(f'%tro{n}' for n in range(U))} : {types}\n      }} else {{\n")
    for n in range(U):
        t.append(f"        %tkd{n} = index.constant {n * pb} : offset\n        %tno{n} = index.add %kb_off, %tkd{n} : offset\n")
    t.append(f"        scf.yield {', '.join(f'%tno{n}' for n in range(U))} : {types}\n      }}\n")
    return k[:m.start()] + pre + k[m.start():call.end()] + "".join(t) + k[call.end():]


def patch_dsplit(k):
    """g_attention_dsplit (and its gfx12 twin): run tokens by cache slot, mask by path, window and chunks by the token's own position."""
    def sub(old, new):
        nonlocal k
        assert k.count(old) == 1, (old, k.count(old))
        k = k.replace(old, new)

    def slot_of(name, live):
        m = re.search(rf"^( *)%{name} = (view\.load [^\n]*)\n", k, re.M)
        lv = re.search(rf"^ *%{live} = view\.load [^\n]*\n", k, re.M)
        assert m and lv and lv.start() > m.start(), name
        body = k[m.start():lv.end()].replace(f"%{name} = ", f"%{name}_own = ", 1)
        return k[:m.start()] + body + f"{m[1]}%{name} = func.call @g_tree_slot(%{name}_own, %{live}) : (i32, i32) -> (i32)\n" + k[lv.end():]
    for name, live in (("posf_32", "livef_32"), ("ld_ppos", "ld_plive"), ("m_pos", re.search(r"%(m_\w*live\w*) = view\.load", k)[1]), ("slot_pos", "slot_live")):
        k = slot_of(name, live)
    # the workgroup's first chunk: a tree token's window starts up to 7 keys before its slot's
    sub("  %ds_wfar = index.cmp uge, %ds_pos0, %ds_wless : index\n  %ds_wcut = index.sub %ds_pos0, %ds_wless : index\n",
        f"""  %tr_lead = scalar.cmpi ugt, %livef_32, %c1_i32m : i32
  %tr_more = index.add %ds_wless, %tr_c7x : index
  %ds_wlesst = scf.select %tr_lead, %tr_more, %ds_wless : index
  %ds_wfar = index.cmp uge, %ds_pos0, %ds_wlesst : index
  %ds_wcut = index.sub %ds_pos0, %ds_wlesst : index
""")
    sub("  %ds_wless = index.constant ", f"  %tr_c7x = index.constant {WIDTH - 1} : index\n  %ds_wless = index.constant ")
    # the column's own position, its span's start and the set of span keys it reads (bit r: key start + r)
    nib = "".join(f"""  %tr_h{i} = scalar.constant {4 * i} : i32
  %tr_w{i} = scalar.shrui %tr_path, %tr_h{i} : i32
  %tr_n{i} = scalar.andi %tr_w{i}, %tr_c15 : i32
  %tr_b{i} = scalar.shli %tr_c1, %tr_n{i} : i32
  %tr_m{i + 1} = scalar.ori %tr_m{i}, %tr_b{i} : i32
""" for i in range(WIDTH - 1))
    sub("  %low32 = scalar.subi %qp32, %c2047_i32 : i32\n", f"""  %tr_c1 = scalar.constant 1 : i32
  %tr_c15 = scalar.constant 15 : i32
  %tr_path = scalar.shrui %slot_live, %tr_c1 : i32
  %tr_col = scalar.cmpi ne, %tr_path, %c0_i32 : i32
  %tr_down = scalar.subi %slot_pos_own, %qp32 : i32
  %tr_own = scalar.addi %qp32, %tr_down : i32
  %tr_dep = func.call @g_tree_depth(%slot_live) : (i32) -> (i32)
  %tr_start = scalar.subi %slot_pos_own, %tr_dep : i32
  // a path has at least one nibble; the unused ones set bit 0, the start itself
  %tr_m0 = scalar.constant 1 : i32
{nib}  %tr_set = vector.splat %tr_m{WIDTH - 1} : vector<8xi32>
  %tr_start_v = vector.splat %tr_start : vector<8xi32>
  %tr_zero_v = vector.splat %c0_i32 : vector<8xi32>
  %tr_one_v = vector.splat %tr_c1 : vector<8xi32>
  %tr_last = scalar.constant 31 : i32
  %tr_last_v = vector.splat %tr_last : vector<8xi32>
  %tr_chain = scalar.xori %tr_col, %true_const : i1
  %tr_chain_v = vector.splat %tr_chain : vector<8xi1>
  %qown32 = scf.select %tr_col, %tr_own, %qp32 : i32
  %low32 = scalar.subi %qown32, %c2047_i32 : i32
""")
    # a key past the column's slot is never read; inside the tree's span only the keys of the path are
    k, n = re.subn(r"^( *)%causal(\w+) = (vector\.cmpi sle, %kpos\2, %qp_v [^\n]*)\n", r"""\1%tr_ca\2 = \3
\1%tr_rel\2 = vector.subi %kpos\2, %tr_start_v : vector<8xi32>
\1%tr_rlo\2 = vector.maxsi %tr_rel\2, %tr_zero_v : vector<8xi32>
\1%tr_rcl\2 = vector.minsi %tr_rlo\2, %tr_last_v : vector<8xi32>
\1%tr_sh\2 = vector.shrui %tr_set, %tr_rcl\2 : vector<8xi32>
\1%tr_bit\2 = vector.andi %tr_sh\2, %tr_one_v : vector<8xi32>
\1%tr_in\2 = vector.cmpi eq, %tr_bit\2, %tr_one_v : vector<8xi32> -> vector<8xi1>
\1%tr_ok\2 = vector.ori %tr_in\2, %tr_chain_v : vector<8xi1>
\1%causal\2 = vector.andi %tr_ca\2, %tr_ok\2 : vector<8xi1>
""", k, flags=re.M)
    assert n in (2, 4), n
    sub("  %sl_qp = index.add %ds_pos0, %lane_tok : index\n", """  %sl_own_b = scalar.assume %qown32 [range(%qown32, 0, 1048590)] : i32   // a dead column's position may lie past the cap
  %sl_qp = index.cast %sl_own_b : i32 to index
""")
    return k


def patch_rows(k):
    k = one(k, "launch(%spans_arg: index, %rows_arg: index, %metadata: buffer, %rows_meta: buffer) {",
            "launch(%spans_arg: index, %rows_arg: index, %tokens_arg: index, %metadata: buffer, %tree: buffer, %rows_meta: buffer) {", "spec rows args")
    old = re.search(r"^( *)view\.store %len_row, %out\[%rb, 0\] : [^\n]*\n", k, re.M)
    assert old
    new = """        // SPEC_TREE: the row's draw is at its node's position: start + depth, with the row's length (its span index) as it is
        %tr_tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
        %tr_view = buffer.view %tree[%zero] : buffer -> view<[%tr_tokens]x2xi32>
        %tr_cur32 = view.load %records[%sb, 4] : view<[%spans]x9xi32> -> i32
        %tr_start = view.load %records[%sb, 1] : view<[%spans]x9xi32> -> i32
        %tr_cur_b = scalar.assume %tr_cur32 [range(%tr_cur32, 0, 8191)] : i32
        %tr_cur = index.cast %tr_cur_b : i32 to index
        %tr_at = index.add %tr_cur, %j : index
        %tr_shift = scf.if %spec -> (i32) {
          %tr_ab = index.assume %tr_at [range(%tr_at, 0, 8191), lt(%tr_at, %tr_tokens)] : index
          %tr_word = view.load %tr_view[%tr_ab, 1] : view<[%tr_tokens]x2xi32> -> i32
          %tr_d = func.call @g_tree_depth(%tr_word) : (i32) -> (i32)
          %tr_isroot = scalar.cmpi eq, %tr_d, %c0_i32 : i32
          %tr_diff = scalar.subi %tr_d, %j32 : i32
          %tr_s = scf.select %tr_isroot, %c0_i32, %tr_diff : i32
          scf.yield %tr_s : i32
        } else {
          scf.yield %c0_i32 : i32
        }
        %tr_pos = scalar.addi %tr_start, %tr_shift : i32
        view.store %tr_pos, %out[%rb, 1] : i32, view<[%rows]x9xi32>
"""
    return k[:old.end()] + new + k[old.end():]


def patch_accept(k):
    MW = span_width()
    k = one(k, "%results: buffer, %committed: buffer, %replay: buffer) {", "%results: buffer, %committed: buffer, %replay: buffer, %tree: buffer, %paths: buffer) {", "accept args")
    k = one(k, "      %n, %live_end = scf.for %j = [%c0 to %width step %c1](%cnt = %c0 : index, %live = %true : i1) -> (index, i1) {\n",
            """      %tree_view = buffer.view %tree[%zero] : buffer -> view<[%tokens]x2xi32>
      %cursor_t = index.assume %cursor [range(%cursor, 0, 8191)] : index
      %tr_none = scalar.constant 0 : i32
      %tr_two = scalar.constant 2 : i32
      %n, %live_end, %node_end, %path_end, %bent_end = scf.for %j = [%c0 to %width step %c1](%cnt = %c0 : index, %live = %true : i1, %node = %c0 : index, %path = %tr_none : i32, %bent = %tr_none : i32) -> (index, i1, index, i32, i32) {
""", "accept loop")
    k = one(k, "        %rj = index.add %r, %j : index\n", "        %rj = index.add %r, %node : index\n", "accept row")
    k = one(k, "        %nc, %nl = scf.if %emit_ok -> (index, i1) {\n", "        %nc, %nl, %nn, %np, %nbent = scf.if %emit_ok -> (index, i1, index, i32, i32) {\n", "accept if")
    a = k.index("          %has_draft = index.cmp ult, %j, %last_draft : index\n")
    b = k.index("          %not_eos = scalar.cmpi ne, %p, %eos : i32\n", a)
    walk = """          // the child of this node whose id is the prediction (siblings have different ids)
          %child = scf.for %c = [%c1 to %width step %c1](%best = %tr_none : i32) -> (i32) {
            %ct_raw = index.add %cursor_t, %c : index
            %ct = index.assume %ct_raw [range(%ct_raw, 0, 8191), lt(%ct_raw, %tokens)] : index
            %par32 = view.load %tree_view[%ct, 0] : view<[%tokens]x2xi32> -> i32
            %node32 = index.cast %node : index to i32
            %under = scalar.cmpi eq, %par32, %node32 : i32
            %cand_e = index.mul %ct, %id_stride : index
            %cand_b = index.assume %cand_e [lt(%cand_e, %n_ids)] : index
            %cand = view.load %ids_flat[%cand_b] : view<[%n_ids]xi32> -> i32
            %same = scalar.cmpi eq, %p, %cand : i32
            %hit = scalar.andi %under, %same : i1
            %c32 = index.cast %c : index to i32
            %nb = scf.select %hit, %c32, %best : i32
            scf.yield %nb : i32
          }
          %match = scalar.cmpi ne, %child, %tr_none : i32
"""
    k = k[:a] + walk + k[b:]
    k = one(k, "          scf.yield %cnt1, %go : index, i1\n        } else {\n          scf.yield %cnt, %false : index, i1\n        }\n        scf.yield %nc, %nl : index, i1\n",
            """          %child_b = scalar.assume %child [range(%child, 0, @LAST@)] : i32
          %child_ix = index.cast %child_b : i32 to index
          %j32t = index.cast %j : index to i32
@NIBBLE@          %step = scalar.shli %child, %nibble : i32
          %longer = scalar.ori %path, %step : i32
          %path_next = scf.select %go, %longer, %path : i32
          %tr_one = scalar.constant 1 : i32
          %straight = scalar.addi %j32t, %tr_one : i32
          %off = scalar.xori %child, %straight : i32
          %off_go = scf.select %go, %off, %tr_none : i32
          %bent_next = scalar.ori %bent, %off_go : i32
          scf.yield %cnt1, %go, %child_ix, %path_next, %bent_next : index, i1, index, i32, i32
        } else {
          scf.yield %cnt, %false, %node, %path, %bent : index, i1, index, i32, i32
        }
        scf.yield %nc, %nl, %nn, %np, %nbent : index, i1, index, i32, i32
""".replace("@LAST@", str(MW - 1)).replace("@NIBBLE@", """          %nibble = scalar.shli %j32t, %tr_two : i32
""" if MW == WIDTH else """          %nibble_raw = scalar.shli %j32t, %tr_two : i32
          %nibble_top = scalar.constant 28 : i32
          %nibble = scalar.minsi %nibble_raw, %nibble_top : i32   // a span longer than 8 tokens is a chain: its path is not used
"""), "accept yield")
    k = one(k, "      %n32 = index.cast %n : index to i32\n", """      %paths_view = buffer.view %paths[%zero] : buffer -> view<[%spans]xi32>
      %is_bent = scalar.cmpi ne, %bent_end, %tr_none : i32
      %path_out = scf.select %is_bent, %path_end, %tr_none : i32
      view.store %path_out, %paths_view[%sb] : i32, view<[%spans]xi32>
      %n32 = index.cast %n : index to i32
""", "accept count")
    m = re.search(r"^( *)%consumed, %emitted, %used = scf\.if %spec", k, re.M)
    k = k[:m.start()] + """    %paths_all = buffer.view %paths[%zero] : buffer -> view<[%spans]xi32>
    view.store %c0_i32, %paths_all[%sb] : i32, view<[%spans]xi32>
""" + k[m.start():]
    return k


def patch_prepare(k, seg_min, chunk):
    """chunk: the keys per split of the split-K attention past seg_min (0: none, every span there is a chain)."""
    k = one(k, "      view.store %c1_i32, %out[%kb, 6] : i32, view<[%blocks]x9xi32>\n", f"""      // SPEC_TREE: flag bit 8: this span may draft a tree (short epoch, no image input, below the span attention's positions, no penalties)
      // (the propose program is compiled per span count, for any epoch length: the live tokens are the sum of the spans)
      %tr_total = scf.for %tr_s = [%c0 to %count step %c1i](%tr_n = %c0_i32 : i32) -> (i32) {{
        %tr_sb = index.assume %tr_s [range(%tr_s, 0, 8191), lt(%tr_s, %spans)] : index
        %tr_len = view.load %records[%tr_sb, 0] : view<[%spans]x9xi32> -> i32
        %tr_next = scalar.addi %tr_n, %tr_len : i32
        scf.yield %tr_next : i32
      }}
      %tr_limit = scalar.constant {LIMIT} : i32
      %tr_short = scalar.cmpi sle, %tr_total, %tr_limit : i32
      %tr_pen = scalar.constant 32 : i32
      %tr_pen_bits = scalar.andi %flags, %tr_pen : i32
      %tr_plain = scalar.cmpi eq, %tr_pen_bits, %c0_i32 : i32
      %tr_start = view.load %records[%sb, 1] : view<[%spans]x9xi32> -> i32
      %tr_max = scalar.constant {seg_min - WIDTH} : i32
{{NEAR}}      %tr_text = scalar.cmpi eq, %mixed_word, %c0_i32 : i32
      %tr_a = scalar.andi %tr_short, %tr_plain : i1
      %tr_b = scalar.andi %tr_a, %tr_near : i1
      %tr_c = scalar.andi %tr_b, %tr_text : i1
      %tr_word1 = scalar.constant 257 : i32
      %tr_flags = scf.select %tr_c, %tr_word1, %c1_i32 : i32
      view.store %tr_flags, %out[%kb, 6] : i32, view<[%blocks]x9xi32>
""".replace("{NEAR}", "      %tr_near = scalar.cmpi slt, %tr_start, %tr_max : i32\n" if not chunk else f"""      %tr_below = scalar.cmpi slt, %tr_start, %tr_max : i32
      %tr_segc = scalar.constant {seg_min} : i32
      %tr_past = scalar.cmpi sge, %tr_start, %tr_segc : i32
      %tr_cmask = scalar.constant {chunk - 1} : i32
      %tr_cat = scalar.andi %tr_start, %tr_cmask : i32
      %tr_croom = scalar.constant {chunk - WIDTH} : i32
      %tr_whole = scalar.cmpi sle, %tr_cat, %tr_croom : i32
      %tr_deep = scalar.andi %tr_past, %tr_whole : i1
      %tr_near = scalar.ori %tr_below, %tr_deep : i1
"""), "prepare flags")
    return k


def tree_kernel(chain):
    """g_dfl_chain's text as g_dfl_tree."""
    k = chain.replace("g_dfl_chain", "g_dfl_tree")
    a = re.search(r"^    %last = scf\.for %j = \[%c0 to %depth step %c1i\]\(%prev = %anchor : i32\) -> \(i32\) \{\n", k, re.M)
    s = k.index("      %score = scalar.addf %unary, %transition : f32\n")
    mid = k[a.end():s]
    mid = one(mid, "      %tok0 = index.add %bsz, %j : index\n", "      %tok0 = index.add %bsz, %j : index\n", "tree hidden row")
    MW = span_width()
    N = MW * TOP
    assert N <= 128, "SPEC_TREE: the queue is read by one work-item per entry"
    head = f"""    %drec_off = index.constant 16 : offset
    %drec = buffer.view %draft[%drec_off] : buffer -> view<[%blocks]x9xi32>
    %dflags = view.load %drec[%block, 6] : view<[%blocks]x9xi32> -> i32
    %c256_i32 = scalar.constant 256 : i32
    %tree_bits = scalar.andi %dflags, %c256_i32 : i32
    %tree_ok = @TREE_OK@
    %wg_bytes = index.constant {N * 16 + 8 * MW + 64} : offset
    %wg = buffer.alloca<workgroup> align(16) %wg_bytes : buffer
    %qp = buffer.view %wg[%zero] : buffer -> view<{N}xf32>
    %qw_off = index.constant {N * 4} : offset
    %qw = buffer.view %wg[%qw_off] : buffer -> view<{N}x3xi32>
    %nd_off = index.constant {N * 16} : offset
    %nd = buffer.view %wg[%nd_off] : buffer -> view<{MW}x2xi32>
    %leader = index.cmp eq, %thread, %c0 : index
    %c1_i32 = scalar.constant 1 : i32
    %gone = scalar.constant -1.0 : f32
    %none = scalar.constant -2.0 : f32
    %neg = scalar.constant -3.0e38 : f32
    %one_f = scalar.constant 1.0 : f32
    %first_part = index.cmp eq, %part, %c0 : index
    %ctop = index.constant {TOP} : index
    %last_tok, %last_dep, %last_prob = scf.for %it = [%c0 to %depth step %c1i](%prev = %anchor : i32, %dep32 = %c0_i32 : i32, %prob = %one_f : f32) -> (i32, i32, f32) {{
      %itb = index.assume %it [range(%it, 0, {MW - 2})] : index
      %it32 = index.cast %itb : index to i32
      %dep_b = scalar.assume %dep32 [range(%dep32, 0, {MW - 1})] : i32
      %dep = index.cast %dep_b : i32 to index
      %open = index.cmp ult, %dep, %depth : index
      %dlast = index.sub %depth, %c1i : index
      %j = index.min %dep, %dlast : index
"""
    if MW == WIDTH:
        head = head.replace("@TREE_OK@", "scalar.cmpi ne, %tree_bits, %c0_i32 : i32")
    else:   # one program per span width: only the 8-token spans grow trees
        head = head.replace("    %tree_ok = @TREE_OK@\n", f"""    %tree_flag = scalar.cmpi ne, %tree_bits, %c0_i32 : i32
    %tree_width = index.constant {WIDTH} : index
    %tree_fits = index.cmp ult, %depth, %tree_width : index
    %tree_ok = scalar.andi %tree_flag, %tree_fits : i1
""")
    body = """      %top_s = kernel.workgroup.reduce<maxnumf> %score : f32
      %rel_s = scalar.subf %score, %top_s : f32
      %ex = scalar.expf<afn> %rel_s : f32
      %ex1 = scf.select %first_part, %ex, %zero_f : f32
      %zsum = kernel.workgroup.reduce<addf> %ex1 : f32
      %share = scalar.divf %ex, %zsum : f32
      %q0 = index.mul %itb, %ctop : index
      %dep_next = scalar.addi %dep32, %c1_i32 : i32
"""
    prev = "%score"
    for r in range(TOP):
        body += f"""      %b{r} = kernel.workgroup.reduce<maxnumf> {prev} : f32
      %w{r} = scalar.cmpf oeq, {prev}, %b{r} : f32
      %e{r} = scf.select %w{r}, %id, %big : i32
      %ch{r} = kernel.workgroup.reduce<minsi> %e{r} : i32
      %is{r} = scalar.cmpi eq, %id, %ch{r} : i32
      %sh{r} = scf.select %is{r}, %share, %zero_f : f32
      %pr{r} = kernel.workgroup.reduce<maxnumf> %sh{r} : f32
      scf.if %leader {{
        %pp = scalar.mulf %prob, %pr{r} : f32
        %use = {"scalar.andi %open, %tree_ok : i1" if r else "scalar.andi %open, %open : i1"}
        %pv = scf.select %use, %pp, %gone : f32
        %cr = index.constant {r} : index
        %qa = index.add %q0, %cr : index
        %qb = index.assume %qa [range(%qa, 0, {N - 1})] : index
        view.store %pv, %qp[%qb] : f32, view<{N}xf32>
        view.store %ch{r}, %qw[%qb, 0] : i32, view<{N}x3xi32>
        view.store %it32, %qw[%qb, 1] : i32, view<{N}x3xi32>
        view.store %dep_next, %qw[%qb, 2] : i32, view<{N}x3xi32>
      }}
"""
        if r + 1 < TOP:
            body += f"      %s{r + 1} = scf.select %is{r}, %neg, {prev} : f32\n"
            prev = f"%s{r + 1}"
    body += f"""      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      // the most probable queued candidate (ties: the first queued) is the next node
      %filled = index.add %q0, %ctop : index
      %mine = index.cmp ult, %thread, %filled : index
      %cn = index.constant {N} : index
      %fits = index.cmp ult, %thread, %cn : index
      %reads = scalar.andi %mine, %fits : i1
      %qv = scf.if %reads -> (f32) {{
        %tq = index.assume %thread [range(%thread, 0, {N - 1})] : index
        %x = view.load %qp[%tq] : view<{N}xf32> -> f32
        scf.yield %x : f32
      }} else {{
        scf.yield %none : f32
      }}
      %qbest = kernel.workgroup.reduce<maxnumf> %qv : f32
      %qhit = scalar.cmpf oeq, %qv, %qbest : f32
      %thread32 = index.cast %thread : index to i32
      %qel = scf.select %qhit, %thread32, %big : i32
      %qwin32 = kernel.workgroup.reduce<minsi> %qel : i32
      %qwin_b = scalar.assume %qwin32 [range(%qwin32, 0, {N - 1})] : i32
      %qwin = index.cast %qwin_b : i32 to index
      %nt = view.load %qw[%qwin, 0] : view<{N}x3xi32> -> i32
      %np = view.load %qw[%qwin, 1] : view<{N}x3xi32> -> i32
      %nd32 = view.load %qw[%qwin, 2] : view<{N}x3xi32> -> i32
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      scf.if %leader {{
        view.store %gone, %qp[%qwin] : f32, view<{N}xf32>
        view.store %nt, %nd[%itb, 0] : i32, view<{MW}x2xi32>
        view.store %np, %nd[%itb, 1] : i32, view<{MW}x2xi32>
      }}
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      scf.yield %nt, %nd32, %qbest : i32, i32, f32
    }}
    scf.if %leader {{
      // a chain (every parent the token before) is published as plain ids
      %branches = scf.for %i = [%c0 to %depth step %c1i](%acc = %c0_i32 : i32) -> (i32) {{
        %ib = index.assume %i [range(%i, 0, {MW - 2})] : index
        %par = view.load %nd[%ib, 1] : view<{MW}x2xi32> -> i32
        %i32 = index.cast %ib : index to i32
        %diff = scalar.xori %par, %i32 : i32
        %an = scalar.ori %acc, %diff : i32
        scf.yield %an : i32
      }}
      %is_tree = scalar.cmpi ne, %branches, %c0_i32 : i32
      %flag = scalar.constant {TREE_FLAG} : i32
      %c20_i32 = scalar.constant 20 : i32
      scf.for %i = [%c0 to %depth step %c1i] {{
        %ib = index.assume %i [range(%i, 0, {MW - 2})] : index
        %tokv = view.load %nd[%ib, 0] : view<{MW}x2xi32> -> i32
        %par = view.load %nd[%ib, 1] : view<{MW}x2xi32> -> i32
        %pb = scalar.shli %par, %c20_i32 : i32
        %w0 = scalar.ori %tokv, %pb : i32
        %w1 = scalar.ori %w0, %flag : i32
        %word = scf.select %is_tree, %w1, %tokv : i32
        %r0 = index.mul %block, %depth : index
        %r1 = index.add %r0, %ib : index
        %rb = index.assume %r1 [range(%r1, 0, 8191), lt(%r1, %row_cap)] : index
        view.store %word, %ov[%rb] : i32, view<[%row_cap]xi32>
      }}
    }}
"""
    tail = k[k.index("      scf.yield %chosen : i32\n    }\n") + len("      scf.yield %chosen : i32\n    }\n"):]
    return k[:a.start()] + head + mid + "      %score = scalar.addf %unary, %transition : f32\n" + body + tail


def rewrite(text, V, seg_min):
    assert V < 1 << 20, "SPEC_TREE: ids of 20 bits"
    for k in ("g_dfl_chain", "g_spec_accept", "g_spec_rows", "g_attention_split", "g_qk_rope_store", "g_hist"):
        assert f'export("{k}")' in text, f"SPEC_TREE needs {k} (DFlash2 selector, pooled K/V, history ring)"
    va = text.index("command.def public @llm_verify()"); vb = text.index("\n}\n", va) + 3
    v = text[va:vb]
    assert "@g_gdn_" not in v and "g_spec_load" not in v, "SPEC_TREE: no recurrent layers"
    import attn_rules as ar   # past seg_min every layer's span attention must take tree spans: the split-K tile on full and sliding layers
    twins = re.findall(r'^kernel\.def (?:target\(@\w+\) )?export\("(g_attention_dsplit\w*)"\)', text, re.M)
    chunk = min(ar.DS_CMIN, ar.DS_SWA_C) if LONG and twins and ar.DS_SWA and ar.DS_HPW and ar.DS_MIN == seg_min else 0
    feat = re.search(r"launch\(%weights: buffer, (%\w+): buffer", v).group(1)
    v = one(v, "  kernel.launch @g_token_info[%t](%t, %spans, %metadata, %info) : [index](index, index, buffer, buffer)\n", """  %tree_entry = index.constant 8 : offset
  %tree_size = index.scale %t, %tree_entry : index, offset -> offset
  %tree = buffer.alloca<global> align(256) %tree_size : buffer
  %path_entry = index.constant 4 : offset
  %paths_size = index.scale %spans, %path_entry : index, offset -> offset
  %paths = buffer.alloca<global> align(256) %paths_size : buffer
  kernel.launch @g_token_info[%t](%t, %spans, %metadata, %info) : [index](index, index, buffer, buffer)
  kernel.launch @g_tree_info[%spans](%spans, %t, %metadata, %tokens, %info, %tree) : [index](index, index, buffer, buffer, buffer, buffer)
""", "verify token info")
    v = one(v, "@g_spec_rows(%spans, %rows, %metadata, %rows_meta) : (index, index, buffer, buffer)",
            "@g_spec_rows(%spans, %rows, %t, %metadata, %tree, %rows_meta) : (index, index, index, buffer, buffer, buffer)", "spec rows launch")
    v = one(v, "%predictions, %results, %committed, %replay) : (index, index, index, buffer, buffer, buffer, buffer, buffer, buffer)\n",
            "%predictions, %results, %committed, %replay, %tree, %paths) : (index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)\n"
            f"  scf.if %not_gated {{\n    kernel.launch @g_tree_commit[%spans](%spans, %t, %context, %pool, %metadata, %paths, %tokens, %origins, %arena, {feat}) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer)\n  }}\n",
            "accept launch")
    text = text[:va] + v + text[vb:]
    text = one(text, "kernel.launch @g_dfl_chain[", "kernel.launch @g_dfl_tree[", "chain launch")
    a, b = kernel_at(text, "g_dfl_chain")
    text = text[:a] + tree_kernel(text[a:b]) + text[b:]
    text = patch_kernel(text, "g_dfl_prepare", lambda k: patch_prepare(k, seg_min, chunk))
    text = patch_kernel(text, "g_qk_rope_store", patch_store)
    text = patch_kernel(text, "g_attention_split", patch_split)
    for name in twins if chunk else ():
        text = patch_kernel(text, name, patch_dsplit)
    text = patch_kernel(text, "g_spec_rows", patch_rows)
    text = patch_kernel(text, "g_spec_accept", patch_accept)
    a, b = kernel_at(text, "g_hist")
    ring = re.search(r"%ring_offset = index\.constant (\d+) : offset", text[a:b]).group(1)
    layers = 1 + max(int(x) for x in re.findall(r"%layer_(\d+) = index\.constant", v))
    a, b = kernel_at(text, "g_qk_rope_store")
    pb = int(re.search(r"%position_bytes_v = index\.constant (\d+) : offset", text[a:b]).group(1))
    a, b = kernel_at(text, "g_dfl_tap")
    fm = re.search(r"%features\[%zero\] : buffer -> view<\[%tokens\]x(\d+)x(\d+)x32xf32>", text[a:b])
    commit = commit_kernel(2 * layers, pb, int(fm.group(1)) * int(fm.group(2)) * 32)
    commit = commit.replace("{RING}", RING.replace("{off}", ring)).replace("{RING_STORE}", RING_STORE)
    at = text.index("command.def ")
    kv = text.index("func.def inline @g_kv_offset(")
    text = text[:at] + info_kernel() + commit + "\n" + text[at:]
    return text[:kv] + HELPERS.lstrip("\n") + "\n" + text[kv:]
