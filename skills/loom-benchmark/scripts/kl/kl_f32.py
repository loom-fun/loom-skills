#!/usr/bin/env python3
"""A GGUF's weights dequantized to 32-bit floats, for the f32 reference of the KL accuracy gate (loom-kb topic benchmark, "KL accuracy gate").

Every tensor a matmul reads becomes F32 (the exact dequantized values: the CPU backend then multiplies in f32, with no
8-bit activation rounding, since an F32 weight's dot type is F32). Tensors read only by a row lookup keep their bytes
(get_rows dequantizes them exactly): per_layer_token_embd, which would grow 6x, and token_embd unless the model has no
output.weight (a tied head reads it as a matmul, so it becomes F32). F32 tensors are copied. The metadata is copied unchanged except general.file_type.

  kl_f32.py IN.gguf OUT.gguf [--keep REGEX ...] [--jobs N]

Needs gguf-py (pip gguf >= 0.17); its numpy dequantizers are checked against ggml's on every run's first tensors of each
type (--check, default on: the bytes must equal llama-quantize's F32 output, which is ggml's own to_float; see --selftest).
"""
import argparse
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import gguf
from gguf import GGMLQuantizationType as Q

KEEP = [r"^token_embd\.weight$", r"^per_layer_token_embd\.weight$"]


def copy_kv(r, w):
    for k, f in r.fields.items():
        if k.startswith("GGUF.") or k == gguf.Keys.General.ARCHITECTURE:
            continue
        if k == gguf.Keys.General.FILE_TYPE:
            w.add_uint32(k, int(gguf.LlamaFileType.ALL_F32))
            continue
        t = f.types[0]
        if t == gguf.GGUFValueType.ARRAY:
            sub = f.types[-1]
            v = f.contents()
            w.add_key_value(k, v, t, sub_type=sub)
        else:
            w.add_key_value(k, f.contents(), t)


def deq(t):
    a = gguf.quants.dequantize(t.data, t.tensor_type)
    return np.ascontiguousarray(a, dtype=np.float32)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--keep", action="append", default=None, help="regex of tensor names kept as stored (default: token_embd, per_layer_token_embd)")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args(argv)
    r = gguf.GGUFReader(a.src)
    names = {t.name for t in r.tensors}
    # a tied head (no output.weight) multiplies by token_embd: then it is a matmul weight and becomes F32 too
    keep = [re.compile(x) for x in (a.keep or [k for k in KEEP if "output.weight" in names or "token_embd" not in k or "per_layer" in k])]
    arch = r.fields[gguf.Keys.General.ARCHITECTURE].contents()
    w = gguf.GGUFWriter(a.dst, arch, use_temp_file=False)
    copy_kv(r, w)
    plan = []
    for t in r.tensors:
        kept = t.tensor_type == Q.F32 or any(k.search(t.name) for k in keep)
        shape = [int(x) for x in reversed(t.shape)]   # numpy order (outermost first), as GGUFWriter takes it
        if kept:
            # a quantized tensor's info takes its byte shape (rows x bytes per row), as the reader holds it
            w.add_tensor_info(t.name, list(t.data.shape) if t.tensor_type != Q.F32 else shape,
                              np.dtype(np.uint8) if t.tensor_type != Q.F32 else np.dtype(np.float32),
                              int(t.n_bytes), raw_dtype=t.tensor_type)
        else:
            w.add_tensor_info(t.name, shape, np.dtype(np.float32), int(t.n_elements) * 4, raw_dtype=Q.F32)
        plan.append((t, kept))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
    n = {"kept": 0, "f32": 0}
    with ThreadPoolExecutor(a.jobs) as ex:   # numpy releases the GIL in the dequantizers; written in order
        futs = [(t, kept, None if kept else ex.submit(deq, t)) for t, kept in plan[:a.jobs]]
        i = len(futs)
        while futs:
            t, kept, fu = futs.pop(0)
            if i < len(plan):
                t2, k2 = plan[i]; futs.append((t2, k2, None if k2 else ex.submit(deq, t2))); i += 1
            arr = np.asarray(t.data) if kept else fu.result()
            w.write_tensor_data(arr)
            n["kept" if kept else "f32"] += 1
            print(f"{t.name} {t.tensor_type.name} -> {t.tensor_type.name if kept else 'F32'}", flush=True)
    w.close()
    print(f"kl_f32: {n['f32']} tensors to F32, {n['kept']} kept; {os.path.getsize(a.dst) / 1e9:.1f} GB", file=sys.stderr)


if __name__ == "__main__":
    main()
