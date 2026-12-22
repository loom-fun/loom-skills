"""Kernel-test cases of tree drafts (draft/gen_tree.py, choice draft.propose.tree) against numpy simulations of their contracts: g_dfl_tree (the best-first
tree), g_tree_info (parents, paths, positions), g_spec_rows and g_spec_accept on tree spans, g_tree_commit (the accepted path moves to where a
chain would have put it) and the attention of a tree span (g_qk_rope_store + g_attention_split + g_attention_combine).

A tree is a parent list: parent[i] = the span index of token i's parent (token 0 is the anchor). cases(lib, save, rng, ks) -> [check.case text]."""
import re

import numpy as np

import ktest_spec
from ktest_spec import SENT, _Case, _def, _packet, chain_words

FLAG = 1 << 23
BENT = [None, 0, 1, 0, 1, 3, 2, 4]      # siblings at depth 1 (1, 3) and depth 2 (2, 4), then 5 under 3, 6 under 2, 7 under 4
CHAIN = [None, *range(7)]


def paths(parent):
    """The path word of every span token: 1 | path << 1, nibble i = the span index of its ancestor at depth i + 1 (itself last)."""
    word, depth = [1], [0]
    for i in range(1, len(parent)):
        p = parent[i]
        word.append(word[p] | i << (4 * depth[p] + 1))
        depth.append(depth[p] + 1)
    return np.array(word, np.int32), np.array(depth, np.int32)


def tree_records(rec, spans, T, trees):
    """g_tree_info's %tree output for the speculative spans: [parent, path word] per token (untouched elsewhere)."""
    out = chain_words(rec, spans, T)
    for s, parent in trees.items():
        at = int(rec[s, 4])
        for i in range(1, 8):
            out[at + i] = (parent[i], paths(parent)[0][i])
    return out


def info_case(save, rng, mixed):
    S, T = 4, 32
    lengths, flags = np.array([8, 3, 8, 5]), np.array([1 | 4, 1, 1 | 4, 1 | 4], np.int32)
    meta, rec, ids, _ = _packet(rng, S, T, 3, mixed, False, flags=flags, lengths=lengths)
    st = 8 if mixed else 1
    info = np.full((T, 4), SENT, np.int32); info_e = info.copy()
    word, depth = paths(BENT)
    ids_e = ids.copy()
    for i in range(1, 8):       # span 2 is the tree
        t = int(rec[2, 4]) + i
        ids[t * st] = ids_e[t * st] | FLAG | BENT[i] << 20
        info_e[t, 1], info_e[t, 2] = rec[2, 1] + depth[i], word[i]
    c = _Case("tree_info" + ("_mixed" if mixed else ""), save)
    args = [c.lit("s", S), c.lit("t", T), c.inp("meta", meta), c.out("ids", ids_e, init=ids), c.out("info", info_e, init=info),
            c.out("tree", tree_records(rec, (0, 2, 3), T, {2: BENT}))]
    c.launch("g_tree_info", ["%s"], args)
    return c.text()


def rows_case(save, rng):
    S, T, R = 3, 24, 17
    lengths, flags = np.array([8, 2, 8]), np.array([1 | 4, 1, 1 | 4], np.int32)
    meta, rec, _, _ = _packet(rng, S, T, 3, False, False, flags=flags, lengths=lengths)
    depth = paths(BENT)[1]
    out = np.full(4 + 9 * R, SENT, np.int32); o = out[4:].reshape(R, 9); r = 0
    for s in range(S):
        for j in range(int(lengths[s]) if flags[s] & 4 else 1):
            o[r] = rec[s]; o[r, 6] = 1
            o[r, 0] = j + 1 if flags[s] & 4 else rec[s, 0]
            if s == 0:          # the tree: the row's draw is at its node's position
                o[r, 1] = rec[s, 1] + depth[j] - j
            r += 1
    out[:4] = (R, 3, 0, 0)
    c = _Case("tree_rows", save)
    args = [c.lit("s", S), c.lit("r", R), c.lit("t", T), c.inp("meta", meta), c.inp("tree", tree_records(rec, (0, 2), T, {0: BENT})), c.out("rows", out)]
    c.launch("g_spec_rows", [], args)
    return c.text()


def accept_case(save, rng, W, proposal_counts):
    """Six 8-token spans: a bent path 3 -> 5, the path 1 -> 2 -> 6 (bent at depth 3), a miss at the anchor, a full chain, EOS on the path, a credit of 2."""
    S, eos = 6, 9
    lengths, T, R = np.full(S, 8), 48, 48
    credit = [8, 8, 8, 8, 8, 2]
    flags = np.array([1 | 4 | c << 8 for c in credit], np.int32)
    meta, rec, ids, _ = _packet(rng, S, T, eos, False, False, flags=flags, lengths=lengths)
    trees = {s: BENT for s in range(S) if s != 3}
    ids[:] = 100 + np.arange(T)
    ids[7] = ids[5]             # span 0: the same token under two parents (5 under 3, 7 under 4): the walk takes the one under its own node
    pred = np.full(R, 77, np.int32)
    walk = {0: [3, 5], 1: [1, 2, 6], 2: [], 3: list(range(1, 8)), 4: [3], 5: [1, 4, 7]}
    for s, w in walk.items():
        at = 0
        for n in w:
            pred[8 * s + at] = ids[8 * s + n]; at = n
    ids[8 * 4 + 5] = eos; pred[8 * 4 + 3] = eos
    res = np.zeros((S, W + 2), np.int32); com = np.full(len(meta), SENT, np.int32); rep = np.full(len(meta), SENT, np.int32)
    path = np.zeros(S, np.int32)
    for s in range(S):
        parent = trees.get(s, CHAIN); node = n = word = bent = 0
        for j in range(8):
            if j >= credit[s]:
                break
            p = int(pred[8 * s + node]); res[s, 2 + j] = p; n += 1
            nxt = [i for i in range(1, 8) if parent[i] == node and ids[8 * s + i] == p]
            if not nxt or p == eos:
                break
            node = nxt[0]; word |= node << (4 * j); bent |= node ^ (j + 1)
        res[s, 0] = res[s, 1] = n
        path[s] = word if bent else 0
        if proposal_counts and n < W:
            res[s, W + 1] = max(0, min(8, credit[s]) - 1)
        for d in (com, rep):
            d[4 + 9 * s:13 + 9 * s] = rec[s]; d[4 + 9 * s] = n
        com[4 + 9 * s + 6], rep[4 + 9 * s + 6] = 1, 0
    assert res[:, 0].tolist() == [3, 4, 1, 8, 2, 2] and path[3] == 0 and path[2] == 0 and path[0] == 0x53 and path[1] == 0x621, (res[:, 0], path)
    com[:4] = rep[:4] = (S, eos, 0, 0)
    c = _Case("tree_accept", save)
    args = [c.lit("s", S), c.lit("r", R), c.lit("t", T), c.inp("meta", meta), c.inp("ids", ids), c.inp("pred", pred), c.out("res", res), c.out("com", com),
            c.out("rep", rep), c.inp("tree", tree_records(rec, range(S), T, trees)), c.out("paths", path)]
    c.launch("g_spec_accept", [], args)
    return c.text()


def prepare_case(save, rng, lib):
    """g_dfl_prepare's flag bit 8, the only thing that keeps a tree out of the attention kernels that take chains alone: four epochs, one block per span.
    A tree needs at most LIMIT live tokens in the epoch, a start below the span attention's positions (or, with trees there, inside one chunk of it), text
    input and no penalty (record flag 32)."""
    k = _def(lib, "g_dfl_prepare")
    num = lambda n: (lambda m: int(m[1]) if m else None)(re.search(rf"%{n} = scalar\.constant (\d+) : i32", k))    # noqa: E731
    limit, below, seg, room, mask = num("tr_limit"), num("tr_max"), num("tr_segc"), num("tr_croom"), num("mask")
    bs = min(int(re.search(r"%bs_full = index\.constant (\d+) : index", k)[1]), 8)
    near = lambda p: p < below or (seg is not None and p >= seg and (p - seg) % (room + 8) <= room)    # noqa: E731
    D, eos = 7, 3
    edge = [below - 1, below, below + 7, 40] if seg is None else [below - 1, below, seg + room, seg + room + 1]
    full = [8] * (limit // 8)
    epochs = [("ok", full, [2] * 4, edge, False), ("pen", full, [2, 2 | 32, 2, 2 | 32], [10, 20, 30 if seg is None else seg + 5, 40], False),
              ("long", full + [1], [2] * 4 + [0], [10, 20, 30, 40, 50], False), ("img", full, [2] * 4, [10, 20, 30, 40], True)]
    c = _Case("tree_prepare", save)
    seen = set()
    for name, lengths, flags, starts, mixed in epochs:
        S, T = len(lengths), sum(lengths)
        meta, rec, ids, _ = _packet(rng, S, T, eos, mixed, False, flags=np.array(flags, np.int32), lengths=np.array(lengths))
        rec[:, 1] = starts; meta[4:4 + 9 * S] = rec.reshape(-1)
        st = 8 if mixed else 1
        B = sum(1 for f in flags if f & 2)
        draft, rows = np.full(4 + 9 * B, SENT, np.int32), np.full(4 + 9 * B * D, SENT, np.int32)
        dids, slots = np.full(B * bs, mask, np.int32), np.zeros(B, np.int32)
        draft[:4], rows[:4] = (B, eos, 0, 0), (B * D, eos, 0, 0)
        for b in range(B):                      # the proposing spans come first here
            r = rec[b].copy()
            tree = T <= limit and near(int(r[1])) and not mixed and not flags[b] & 32
            seen.add((name, tree))
            r[0], r[2], r[4], r[6] = bs, 0, b * bs, 257 if tree else 1
            draft[4 + 9 * b:13 + 9 * b] = r
            dids[b * bs] = ids[rec[b, 4] * st]
            slots[b] = rec[b, 4] | (max(int(rec[b, 0]), 1) - 1) << 16
            for j in range(D):
                row = r.copy(); row[0] = j + 2
                rows[4 + 9 * (b * D + j):13 + 9 * (b * D + j)] = row
        v = lambda x: f"{x}_{name}"    # noqa: E731
        args = [c.lit(v("s"), S), c.lit(v("b"), B), c.lit(v("t"), T), c.lit(v("d"), D), c.inp(v("meta"), meta), c.inp(v("ids"), ids), c.out(v("draft"), draft),
                c.out(v("dids"), dids), c.out(v("slots"), slots), c.out(v("rows"), rows)]
        c.launch("g_dfl_prepare", [], args)
    assert seen == {("ok", True), ("ok", False), ("pen", True), ("pen", False), ("long", False), ("img", False)}, seen
    return c.text()


def commit_case(save, rng, lib, first=0):
    """Two spans on two rows, the first with the bent path 3 -> 5 -> 7, the second a chain (path word 0), over a real page map; the span crosses a page.
    first: tokens of an undrafted span before them, on the second row's conversation: the tree starts at that epoch row."""
    k = _def(lib, "g_tree_commit")
    parts = int(re.search(r"%parts = index\.constant (\d+) : index", k)[1])
    kvp = int(re.search(r"%kv_parts = index\.constant (\d+) : index", k)[1])
    kw = int(re.search(r"%ckw = index\.constant (\d+) : index", k)[1])
    feat = int(re.search(r"%feat_words = index\.constant (\d+) : index", k)[1])
    ring = int(re.search(r"%ring_offset = index\.constant (\d+) : offset", k)[1])
    F = 1 if first else 0; S, T, ctx = 2 + F, 16 + first, 64
    pool, planes, words = 2 * ctx, kvp // kw, kw * 128           # words (i32) of one position in one plane
    assert parts == kvp + feat // 128
    meta, rec, ids, _ = _packet(rng, S, T, 3, False, False, flags=np.array([1] * F + [5, 5], np.int32), lengths=np.array([first] * F + [8, 8]))
    rec[:, 3] = [0] * F + [1, 0]; rec[:, 1] = [3] * F + [12, 20]; meta[4:4 + 9 * S] = rec.reshape(-1)
    nib = [3, 5, 7]; path = np.array([0] * F + [sum(n << (4 * i) for i, n in enumerate(nib)), 0], np.int32)
    kv = rng.integers(-2**31, 2**31 - 1, (planes, pool, words), dtype=np.int64).astype(np.int32)
    maps = rng.permutation(pool // 16).reshape(2, -1).astype(np.int32)
    wbase = kv.size * 4                                           # the rows' writer regions follow the K/V in the arena
    rings = rng.integers(0, 1000, (2, (ring + 512) // 4)).astype(np.int32)
    orig = np.zeros(20 + 2 * (ctx // 16), np.int32); o64 = orig[:20].view(np.int64).reshape(2, 5)
    for r in range(2):
        o64[r, 1] = wbase + r * rings.shape[1] * 4; o64[r, 4] = 80 + r * (ctx // 16) * 4
    orig[20:] = maps.reshape(-1)
    f = rng.standard_normal((T, feat)).astype(np.float32)
    kv_e, f_e, ids_e, rings_e = kv.copy(), f.copy(), ids.copy(), rings.copy()
    slot = lambda p: maps[1, p // 16] * 16 + p % 16    # noqa: E731
    for i, n in enumerate(nib, 1):
        if n != i:
            kv_e[:, slot(12 + i)] = kv[:, slot(12 + n)]; f_e[first + i] = f[first + n]; ids_e[first + i] = ids[first + n]
        rings_e[1, ring // 4 + (12 + i) % 128] = ids[first + n]
    cat = lambda a, b: np.concatenate([a.reshape(-1), b.reshape(-1)])    # noqa: E731
    c = _Case("tree_commit" + (f"_row{first}" if first else ""), save)
    args = [c.lit("s", S), c.lit("t", T), c.lit("ctx", ctx), c.lit("pool", pool), c.inp("meta", meta), c.inp("paths", path), c.out("ids", ids_e, init=ids),
            c.inp("orig", orig), c.out("arena", cat(kv_e, rings_e), init=cat(kv, rings)), c.out("feat", f_e, init=f)]
    c.launch("g_tree_commit", ["%s"], args)
    return c.text()


def grow(scores, ids, depth, top):
    """Best first over position-wise scores (no transition term): [token], [parent index]."""
    queue, toks, par = [], [], []
    node, dep, prob = 0, 0, np.float32(1)
    for it in range(depth):
        if dep < depth:
            s = scores[dep]; q = np.exp(s - s.max()); q = q / q.sum()
            for c in np.argsort(-s, kind="stable")[:top]:
                queue.append((np.float32(prob * q[c]), len(queue), int(ids[dep, c]), it, dep + 1))
        best = max(queue, key=lambda e: (e[0], -e[1])); queue.remove(best)
        prob, _, tok, p, dep = best
        toks.append(tok); par.append(p)
    return toks, par


def tree_case(save, rng, lib):
    """Three blocks: an uncertain one (a tree), a certain one (published as a chain) and one that may not draft a tree (flag bit 8 clear). The selector's
    transition matrices are zero, so the scores are the unary ones."""
    k = _def(lib, "g_dfl_tree")
    top = int(re.search(r"%ctop = index\.constant (\d+) : index", k)[1])
    rb = int(re.search(r"%row_bytes = index\.constant (\d+) : offset", k)[1])
    rg = int(re.search(r"%hidden\[%zero\] : buffer -> view<\[%tokens\]x(\d+)x32xf32>", k)[1])
    B, D, BT, V = 3, 7, 8, 512
    draft = np.zeros(4 + 9 * B, np.int32); draft[0] = B
    draft[4:].reshape(B, 9)[:, 6] = (257, 257, 1)
    ids = np.stack([rng.permutation(V)[:16] for _ in range(B * D)]).astype(np.int32)
    un = np.stack([rng.permutation(16) for _ in range(B * D)]).astype(np.float32) * 0.45 + rng.random((B * D, 16)).astype(np.float32) * 0.1
    un[D:2 * D] *= 40
    out = np.zeros(B * D, np.int32)
    kinds = []
    for b in range(B):
        toks, par = grow(un[b * D:(b + 1) * D], ids[b * D:(b + 1) * D], D, top if b != 2 else 1)
        bent = any(p != i for i, p in enumerate(par)); kinds.append(bent)
        out[b * D:(b + 1) * D] = [t | (FLAG | p << 20 if bent else 0) for t, p in zip(toks, par)]
    assert kinds == [True, False, False], kinds
    zero = np.zeros(V * rb, np.int8)
    c = _Case("tree_grow", save)
    args = [c.lit("b", B), c.lit("d", D), c.lit("t", B * BT), c.lit("bt", BT), c.inp("draft", draft), c.inp("dids", np.ones(B * BT, np.int32)), c.inp("ids", ids),
            c.inp("scores", un), c.inp("hidden", np.ones((B * BT, rg, 32), np.float32)), c.inp("pred", zero), c.inp("succ", zero), c.out("out", out)]
    c.launch("g_dfl_tree", ["%b"], args)
    out_cases = [c.text()]
    W = _slots(lib)
    if W > 8:      # a span longer than 8 tokens (draft.depth.adaptive_low) is a chain, whatever its flag says
        D = W - 1
        ids = np.stack([rng.permutation(V)[:16] for _ in range(D)]).astype(np.int32)
        un = np.stack([rng.permutation(16) for _ in range(D)]).astype(np.float32) * 0.45
        draft = np.zeros(13, np.int32); draft[0] = 1; draft[10] = 257
        c = _Case("tree_deep_chain", save)
        args = [c.lit("b", 1), c.lit("d", D), c.lit("t", W), c.lit("bt", W), c.inp("draft", draft), c.inp("dids", np.ones(W, np.int32)), c.inp("ids", ids),
                c.inp("scores", un), c.inp("hidden", np.ones((W, rg, 32), np.float32)), c.inp("pred", zero), c.inp("succ", zero),
                c.out("out", ids[np.arange(D), un.argmax(1)])]
        c.launch("g_dfl_tree", ["%b"], args)
        out_cases.append(c.text())
    return out_cases


def attention_tokens(start):
    """The tokens of the attention case: positions 0..start-1 as chain tokens, then an 8-token tree at START: (info rows, the keys each token reads)."""
    word, depth = paths(BENT)
    info = [(0, p, 1, 0) for p in range(start)] + [(0, start + int(depth[i]), int(word[i]), 0) for i in range(8)]
    keys = [list(range(p + 1)) for p in range(start)]
    for i in range(8):
        w = int(word[i]) >> 1
        keys.append(list(range(start + 1)) + [start + (w >> (4 * d) & 15) for d in range(int(depth[i]))])
    return np.array(info, np.int32), keys


def _slots(lib):
    """Token slots of g_spec_accept's result record {consumed, outputs, token[W]}."""
    return int(re.search(r"view<\[%spans\]x(\d+)xi32>", _def(lib, "g_spec_accept").split("%out = buffer.view", 1)[1])[1]) - 2


def cases(lib, save, rng, ks="", proposal_counts=False):
    if not lib or not _def(lib, "g_tree_info"):
        return []
    ktest_spec.KS = ks
    return [info_case(save, rng, False), info_case(save, rng, True), rows_case(save, rng), accept_case(save, rng, _slots(lib), proposal_counts),
            commit_case(save, rng, lib), *(commit_case(save, rng, lib, n) for n in (1, 9)), *tree_case(save, rng, lib), prepare_case(save, rng, lib)]
