#!/usr/bin/env python3
"""make_screen.py: the low-rank screen of a target's output head for DFlash-2 proposals (choice draft.propose.screen; draft/gen_screen.py).

usage: make_screen.py basis STATES.npy BASIS.gguf [--rank 512]     once per model
       make_screen.py head MODEL.gguf BASIS.gguf OUT.gguf          (build.py runs it: OUT = the package's parameter/proposal-screen.gguf)
STATES: [N, hidden] float32, the target's final hidden states (after output_norm) on a few thousand tokens of ordinary text, e.g.
`llama-embedding -m MODEL -f TEXT --pooling none --embd-normalize -1 --embd-output-format raw` (one row per token).
BASIS: a GGUF with `screen.basis.weight` (rank rows of width hidden, Q8_0: the leading principal directions B of the states).
OUT: BASIS plus `screen.head.weight` (one row per vocabulary entry of width rank, Q4_0: the head times B^T). Needs numpy; a Q4_K head."""
import struct
import sys

TYPES = {2: ("q4_0", 18), 8: ("q8_0", 34), 12: ("q4_k", 144)}


def read_header(path):
    """{tensor: {shape (ne0 first), type, offset, bytes}} of a GGUF (Q4_0, Q8_0 and Q4_K tensors only get type and bytes)."""
    f = open(path, "rb")
    rd = lambda s: struct.unpack("<" + s, f.read(struct.calcsize("<" + s)))
    _, _, nt, nk = rd("IIQQ")
    st = lambda: f.read(rd("Q")[0]).decode("utf8", "replace")
    size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    align = 32
    for _ in range(nk):
        k = st(); t, = rd("I")
        if t == 8:
            st()
        elif t == 9:
            et, n = rd("IQ")
            [st() for _ in range(n)] if et == 8 else f.seek(size[et] * n, 1)
        else:
            v = f.read(size[t])
            if k == "general.alignment":
                align = int.from_bytes(v, "little")
    out = {}
    for _ in range(nt):
        n = st(); d, = rd("I"); shape = rd("Q" * d); ty, off = rd("IQ")
        name, bb = TYPES.get(ty, (ty, 0))
        cnt = 1
        for x in shape:
            cnt *= x
        out[n] = dict(shape=shape, type=name, offset=off, bytes=cnt // (256 if ty == 12 else 32) * bb)
    base = (f.tell() + align - 1) // align * align
    for t in out.values():
        t["offset"] += base
    return out


def write(path, tensors):
    """tensors: [(name, ne (ne0 first), ggml type, bytes)]"""
    s = lambda x: struct.pack("<Q", len(x)) + x.encode()
    h = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), 1) + s("general.architecture") + struct.pack("<I", 8) + s("loom-screen")
    off, data = 0, b""
    for n, ne, ty, b in tensors:
        h += s(n) + struct.pack("<I", len(ne)) + struct.pack("<" + "Q" * len(ne), *ne) + struct.pack("<IQ", ty, off)
        pad = -len(b) % 32
        data += b + b"\0" * pad; off += len(b) + pad
    h += b"\0" * (-len(h) % 32)
    open(path, "wb").write(h + data)


def q4_0(x):
    import numpy as np
    b = x.reshape(-1, 32); m = b[np.arange(len(b)), np.abs(b).argmax(1)]; d = m / -8
    q = np.clip(b * np.where(d != 0, 1 / np.where(d != 0, d, 1), 0)[:, None] + 8.5, 0, 15).astype(np.uint8)
    o = np.empty((len(b), 18), np.uint8)
    o[:, :2] = d.astype("<f2").reshape(-1, 1).view(np.uint8); o[:, 2:] = q[:, :16] | (q[:, 16:] << 4)
    return o.tobytes()


def q8_0(x):
    import numpy as np
    b = x.reshape(-1, 32); d = np.abs(b).max(1) / 127
    q = np.round(b * np.where(d != 0, 1 / np.where(d != 0, d, 1), 0)[:, None]).astype(np.int8)
    o = np.empty((len(b), 34), np.uint8)
    o[:, :2] = d.astype("<f2").reshape(-1, 1).view(np.uint8); o[:, 2:] = q.view(np.uint8)
    return o.tobytes()


def q4_k_rows(raw, H):
    import numpy as np
    r = raw.reshape(-1, H // 256, 144); n = len(r)
    d = r[..., 0:2].copy().view("<f2")[..., 0].astype(np.float32); dm = r[..., 2:4].copy().view("<f2")[..., 0].astype(np.float32)
    s = r[..., 4:16].astype(np.int32); ls = np.empty(r.shape[:2] + (8,), np.float32); lm = np.empty_like(ls)
    for j in range(4):
        ls[..., j] = s[..., j] & 63; ls[..., j + 4] = (s[..., j + 8] & 15) | ((s[..., j] >> 6) << 4)
        lm[..., j] = s[..., j + 4] & 63; lm[..., j + 4] = (s[..., j + 8] >> 4) | ((s[..., j + 4] >> 6) << 4)
    q = r[..., 16:].reshape(n, H // 256, 4, 32)
    c = np.stack([q & 15, q >> 4], 3).reshape(n, H // 256, 8, 32).astype(np.float32)
    return (c * (ls * d[..., None])[..., None] - (lm * dm[..., None])[..., None]).reshape(n, H)


def basis(states, out, rank):
    import numpy as np
    X = np.load(states).astype(np.float64); X = X[np.isfinite(X).all(1)]
    assert rank % 32 == 0
    _, U = np.linalg.eigh(X.T @ X)
    write(out, [("screen.basis.weight", (X.shape[1], rank), 8, q8_0(U[:, ::-1][:, :rank].astype(np.float32).T.copy()))])
    print(f"{out}: rank {rank} of {X.shape[1]}, {len(X)} states")


def head(model, basis_file, out):
    import numpy as np
    b = read_header(basis_file)["screen.basis.weight"]; H, rank = b["shape"]
    raw = np.fromfile(basis_file, np.uint8, b["bytes"], offset=b["offset"])
    q = raw.reshape(-1, 34)
    B = (q[:, 2:].view(np.int8).astype(np.float32) * q[:, :2].copy().view("<f2").astype(np.float32)).reshape(rank, H)
    t = read_header(model)["output.weight"]; V = t["shape"][1]
    assert t["type"] == "q4_k" and t["shape"][0] == H, t
    w = np.memmap(model, np.uint8, "r", offset=t["offset"], shape=(V, H // 256 * 144))
    S = b"".join(q4_0(q4_k_rows(np.asarray(w[i:i + 4096]), H) @ B.T) for i in range(0, V, 4096))
    write(out, [("screen.basis.weight", (H, rank), 8, raw.tobytes()), ("screen.head.weight", (rank, V), 2, S)])
    print(f"{out}: rank {rank}, {len(S) / 1e6:.1f} MB head")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["basis"]:
        basis(a[1], a[2], int(a[a.index("--rank") + 1]) if "--rank" in a else 512)
    elif a[:1] == ["head"]:
        head(*a[1:4])
    else:
        sys.exit(__doc__)
