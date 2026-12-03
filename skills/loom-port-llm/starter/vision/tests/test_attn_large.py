"""Generate and judge sampled large-token attention tests and isolated benchmarks.

Usage: python test_attn_large.py prepare DIR
       python test_attn_large.py check DIR

The GPU commands run separately on DIR/large.loom, DIR/bench.loom, and
DIR/pack_bench.loom. Keeping them separate lets timed dispatches exclude
output readback and NumPy work.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gen_vision as G


SIZES = (4096, 6400, 10404, 16384)
WIDTH = 1024
HEADS = 16
DIM = 64
SCALE = 0.125
ATOL = RTOL = 3e-3


def sample_rows(tokens):
    return np.array(sorted({0, 15, 16, tokens // 4, tokens // 2, tokens - 1}), dtype=np.int64)


def reference(q, k, v, rows):
    out = np.empty((len(rows), WIDTH), np.float32)
    for h in range(HEADS):
        sl = slice(h * DIM, (h + 1) * DIM)
        scores = q[rows, sl] @ k[:, sl].T * SCALE
        scores -= scores.max(axis=1, keepdims=True)
        p = np.exp(scores)
        p /= p.sum(axis=1, keepdims=True)
        out[:, sl] = p @ v[:, sl]
    return out


def case_source(tokens, capture):
    name = f"large_attn_{tokens}"
    lines = [f"check.case public @{name} {{",
             f"  %t = check.literal value({tokens}) : index",
             "  %gw = check.literal value(128) : index"]
    lines.append(f'  %q = check.file.read.npy path("q_{tokens}.npy") : tensor<{tokens}x{WIDTH}xf32>')
    if capture:
        for x in ("k", "v"):
            lines.append(f'  %{x} = check.file.read.npy path("{x}_{tokens}.npy") : tensor<{tokens}x{WIDTH}xf32>')
        for x in ("k16", "v16"):
            lines.append(f"  %{x} = check.generate.fill value(0.0) : tensor<{tokens}x{WIDTH}xf16>")
        lines.append(f"  kernel.launch @v_attn_pack_kv_f16_1024[%t](%t, %k, %v, %k16, %v16) : [index](index, tensor<{tokens}x{WIDTH}xf32>, tensor<{tokens}x{WIDTH}xf32>, tensor<{tokens}x{WIDTH}xf16>, tensor<{tokens}x{WIDTH}xf16>)")
    else:
        for x in ("k16", "v16"):
            lines.append(f'  %{x} = check.file.read.npy path("{x}_{tokens}.npy") : tensor<{tokens}x{WIDTH}xf16>')
    lines += [f"  %o = check.generate.fill value(0.0) : tensor<{tokens}x{WIDTH}xf32>",
              f"  kernel.launch @v_attn_64x16_s1024_0_kv16[%t](%t, %gw, %q, %k16, %v16, %o) : [index](index, index, tensor<{tokens}x{WIDTH}xf32>, tensor<{tokens}x{WIDTH}xf16>, tensor<{tokens}x{WIDTH}xf16>, tensor<{tokens}x{WIDTH}xf32>)"]
    if capture:
        lines.append(f'  check.file.write.npy value(%o) path("got_{tokens}.npy") mode(always) : tensor<{tokens}x{WIDTH}xf32>')
    lines += ["  check.return", "}"]
    return "\n".join(lines) + "\n"


def pack_case_source(tokens):
    name = f"pack_kv_{tokens}"
    lines = [f"check.case public @{name} {{",
             f"  %t = check.literal value({tokens}) : index"]
    for x in ("k", "v"):
        lines.append(f'  %{x} = check.file.read.npy path("{x}_{tokens}.npy") : tensor<{tokens}x{WIDTH}xf32>')
    for x in ("k16", "v16"):
        lines.append(f"  %{x} = check.generate.fill value(0.0) : tensor<{tokens}x{WIDTH}xf16>")
    lines.append(f"  kernel.launch @v_attn_pack_kv_f16_1024[%t](%t, %k, %v, %k16, %v16) : [index](index, tensor<{tokens}x{WIDTH}xf32>, tensor<{tokens}x{WIDTH}xf32>, tensor<{tokens}x{WIDTH}xf16>, tensor<{tokens}x{WIDTH}xf16>)")
    lines += ["  check.return", "}"]
    return "\n".join(lines) + "\n"


def prepare(directory):
    os.makedirs(directory, exist_ok=True)
    _, kernel = G.attention_flash64(HEADS, WIDTH, SCALE)
    _, pack = G.attention_pack_kv_f16(WIDTH)
    with open(os.path.join(directory, "large.loom"), "w") as f:
        f.write(kernel + "\n" + pack + "\n" + "\n".join(case_source(t, True) for t in SIZES))
    with open(os.path.join(directory, "bench.loom"), "w") as f:
        f.write(kernel + "\n" + "\n".join(case_source(t, False) + f"check.benchmark<@large_attn_{t}> @attn_{t}_bm\n" for t in SIZES))
    with open(os.path.join(directory, "pack_bench.loom"), "w") as f:
        f.write(pack + "\n" + "\n".join(pack_case_source(t) + f"check.benchmark<@pack_kv_{t}> @pack_{t}_bm\n" for t in SIZES))
    for tokens in SIZES:
        rng = np.random.default_rng(1000 + tokens)
        q, k, v = (rng.standard_normal((tokens, WIDTH)).astype(np.float32) for _ in range(3))
        for name, value in (("q", q), ("k", k), ("v", v)):
            np.save(os.path.join(directory, f"{name}_{tokens}.npy"), value)
        np.save(os.path.join(directory, f"k16_{tokens}.npy"), k.astype(np.float16))
        np.save(os.path.join(directory, f"v16_{tokens}.npy"), v.astype(np.float16))
        rows = sample_rows(tokens)
        np.save(os.path.join(directory, f"rows_{tokens}.npy"), rows)
        np.save(os.path.join(directory, f"ref_{tokens}.npy"), reference(q, k, v, rows))
        print(f"prepared {tokens}: {len(rows)} sampled rows, all {HEADS} heads")


def check(directory):
    result = json.load(open(os.path.join(directory, "large-result.json")))
    samples = {s["case"]: s for s in result.get("samples", [])}
    if result.get("failed_sample_count") or len(samples) != len(SIZES):
        raise SystemExit(f"loom-test failed or omitted cases: {result.get('failed_sample_count')} failed, {len(samples)} samples")
    bad = False
    for tokens in SIZES:
        name = f"large_attn_{tokens}"
        if not samples[name]["passed"]:
            raise SystemExit(f"{name} failed: {samples[name]}")
        rows = np.load(os.path.join(directory, f"rows_{tokens}.npy"))
        expected = np.load(os.path.join(directory, f"ref_{tokens}.npy"))
        got = np.load(os.path.join(directory, f"got_{tokens}.npy"), mmap_mode="r")[rows]
        delta = np.abs(got - expected)
        relative = delta / np.maximum(np.abs(expected), 1e-3)
        rel_l2 = float(np.linalg.norm((got - expected).astype(np.float64)) /
                       np.linalg.norm(expected.astype(np.float64)))
        numerator = np.sum(got.astype(np.float64) * expected, axis=1)
        denominator = np.linalg.norm(got.astype(np.float64), axis=1) * np.linalg.norm(expected.astype(np.float64), axis=1)
        min_row_cos = float(np.min(numerator / denominator))
        within = (np.all(delta <= ATOL + RTOL * np.abs(expected)) and np.isfinite(got).all()
                  and min_row_cos >= 0.999)
        print(f"{name}: max_abs={delta.max():.7g} mean_abs={delta.mean():.7g} "
              f"rel_l2={rel_l2:.7g} max_rel_floor1e-3={relative.max():.7g} "
              f"min_sampled_row_cos={min_row_cos:.7g} finite={np.isfinite(got).all()} "
              f"{'PASS' if within else 'FAIL'}")
        bad |= not within
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("prepare", "check"):
        raise SystemExit("usage: test_attn_large.py prepare|check DIR")
    {"prepare": prepare, "check": check}[sys.argv[1]](sys.argv[2])
