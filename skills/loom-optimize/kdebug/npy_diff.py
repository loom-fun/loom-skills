"""npy_diff.py: stage-by-stage comparison of two dumps of the same intermediates (no GPU).

Rungs 2-3 of the kernel debugging ladder (loom-kb topic/kernel-debug.md). Give it two .npy files, or two directories
(matched by file name: e.g. loom_interp --dump-dir runs of the old and the new kernel, f32 against --promote f64, or GPU
check.file.write.npy output against the interpreter's). Per pair it prints: max abs diff, median and max relative diff,
max distance in units in the last place (floats), number of elements not bitwise equal, the first one, and for integer
arrays (int8 codes) how many codes moved and by how much. Pairs print in file-name order, so name dumps by stage
(01_x.npy, 02_codes.npy, ...) and the first stage that moves is the first line that is not `equal`.

usage: python npy_diff.py A B [--rtol 0] [--atol 0]   (exit 1 if any pair differs beyond the tolerances)
"""
import argparse
import os
import sys

import numpy as np


def ulps(a, b):
    """Distance in units in the last place between same-dtype float arrays (sign-magnitude aware)."""
    it = {2: np.int16, 4: np.int32, 8: np.int64}[a.dtype.itemsize]
    ia, ib = a.view(it).astype(np.int64), b.view(it).astype(np.int64)
    top = np.int64(1) << (8 * a.dtype.itemsize - 1)
    ia = np.where(ia < 0, top - ia, ia)
    ib = np.where(ib < 0, top - ib, ib)
    return np.abs(ia - ib)


def compare(a, b, atol=0.0, rtol=0.0):
    """dict of difference statistics for two arrays of one shape (b is the reference)."""
    out = {"shape": list(a.shape), "dtype": str(a.dtype)}
    if a.shape != b.shape:
        return dict(out, error=f"shape {a.shape} vs {b.shape}")
    a = np.ascontiguousarray(a)
    b = np.ascontiguousarray(b.astype(a.dtype)) if a.dtype != b.dtype else np.ascontiguousarray(b)
    neq = a.view(np.uint8).reshape(a.size, -1) != b.view(np.uint8).reshape(b.size, -1) if a.size else np.zeros((0, 1), bool)
    nbits = int(neq.any(-1).sum()) if a.size else 0
    out["not_bitwise_equal"] = nbits
    if nbits:
        out["first"] = int(np.argmax(neq.any(-1)))
    af, bf = a.astype(np.float64).reshape(-1), b.astype(np.float64).reshape(-1)
    both_nan = np.isnan(af) & np.isnan(bf)
    d = np.where(both_nan, 0.0, np.abs(af - bf))
    out["max_abs"] = float(np.nanmax(d)) if d.size else 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        rel = d / np.maximum(np.abs(bf), np.finfo(np.float64).tiny)
    out["median_rel"] = float(np.nanmedian(rel)) if d.size else 0.0
    out["max_rel"] = float(np.nanmax(rel)) if d.size else 0.0
    out["nan_mismatch"] = int((np.isnan(af) != np.isnan(bf)).sum())
    if np.issubdtype(a.dtype, np.floating) and a.size:
        out["max_ulps"] = int(ulps(a.reshape(-1), b.reshape(-1)).max())
    if np.issubdtype(a.dtype, np.integer):
        moved = af != bf
        out["codes_moved"] = int(moved.sum())
        out["max_code_step"] = int(d.max()) if d.size else 0
    out["within_tol"] = bool(np.all((d <= atol + rtol * np.abs(bf)) | both_nan) and out["nan_mismatch"] == 0)
    return out


def fmt(name, s):
    if "error" in s:
        return f"{name}: ERROR {s['error']}"
    if not s["not_bitwise_equal"]:
        return f"{name}: equal ({s['dtype']} {s['shape']})"
    parts = [f"{s['not_bitwise_equal']} elements differ (first flat index {s['first']})", f"max_abs {s['max_abs']:.3g}",
             f"median_rel {s['median_rel']:.3g}", f"max_rel {s['max_rel']:.3g}"]
    if "max_ulps" in s:
        parts.append(f"max_ulps {s['max_ulps']}")
    if "codes_moved" in s:
        parts.append(f"codes moved {s['codes_moved']} (max step {s['max_code_step']})")
    if s["nan_mismatch"]:
        parts.append(f"NaN mismatch {s['nan_mismatch']}")
    return f"{name}: " + ", ".join(parts) + ("" if s["within_tol"] else "  BEYOND TOL")


def pairs(a, b):
    if os.path.isdir(a):
        names = sorted(n for n in os.listdir(a) if n.endswith(".npy") and os.path.exists(os.path.join(b, n)))
        return [(n, os.path.join(a, n), os.path.join(b, n)) for n in names]
    return [(os.path.basename(a), a, b)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--atol", type=float, default=0.0)
    ap.add_argument("--rtol", type=float, default=0.0)
    a = ap.parse_args(argv)
    ps = pairs(a.a, a.b)
    if not ps:
        print("no matching .npy files")
        return 1
    bad = 0
    for name, pa, pb in ps:
        s = compare(np.load(pa), np.load(pb), a.atol, a.rtol)
        bad += not s.get("within_tol", False)
        print(fmt(name, s))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
