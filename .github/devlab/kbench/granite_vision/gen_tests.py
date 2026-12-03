#!/usr/bin/env python3
"""Generate the granite_vision kbench suite: the starter's vision kernel tests (granite4_vision kernels, the shared
norm/GEMM/attention/resize kernels) and the whole granite4_vision encoder on the real projector (loom-fun's own F16
mmproj, converted from ibm-granite/granite-vision-5.0-4b) vs vision/ref_vit.py, as check.case modules for loom-test,
and the encoder case as a benchmark (bench.loom).

usage: gen_tests.py ROOT OUTDIR [VARIANT ...]     (VARIANT: base; old = the encoder before gemm_edge, the im2col patch GEMM
       and the shared row scale: bench_old.loom)
Env: GRANITE_MMPROJ (a local projector instead of the download), GRANITE_SIZE (source image WxH, default 640x480:
an overview + 2 x 2 grid with unpadding and newline rows)."""
import glob, os, shutil, subprocess, sys, urllib.request
ROOT = os.path.abspath(sys.argv[1]); OUT = os.path.abspath(sys.argv[2])
V = os.path.join(ROOT, "skills", "loom-port-llm", "starter", "vision")
URL = "https://huggingface.co/loom-fun/granite-vision-5.0-4b-GGUF/resolve/main/mmproj-granite-vision-5.0-4b-F16.gguf"
env = dict(os.environ, VISION_TEST_DIR=OUT, VISION_GEMM_EDGE="1", VISION_PATCH_GEMM="1", VISION_SCALE_REUSE="1", VISION_ATTN_WMMA="1")
for t in ("test_granite", "test_basic", "test_attn", "test_gemm"):
    subprocess.run([sys.executable, os.path.join(V, "tests", t + ".py")], env=dict(env, VISION_TEST_EMIT=t), check=True, cwd=os.path.join(V, "tests"))
mm = os.environ.get("GRANITE_MMPROJ")
if not mm:
    cache = os.path.join(os.path.expanduser("~"), ".cache", "devlab-granite-vision"); os.makedirs(cache, exist_ok=True)
    mm = os.path.join(cache, os.path.basename(URL))
    if not os.path.exists(mm):
        print("download", URL, flush=True)
        urllib.request.urlretrieve(URL, mm + ".part"); os.replace(mm + ".part", mm)
w, h = os.environ.get("GRANITE_SIZE", "640x480").split("x")
NEW = dict(VISION_GEMM_EDGE="1", VISION_PATCH_GEMM="1", VISION_SCALE_REUSE="1", VISION_ATTN_WMMA="1")   # the choices facet/vision turns on
OLD = {k: "0" for k in NEW}
os.environ.update(NEW)
for v in ["base"] + [v for v in sys.argv[3:] if v == "old"]:
    subprocess.run([sys.executable, os.path.join(V, "test_encoder.py"), "--nowrite", mm, h, w],
                   env=dict(env, VISION_TEST_EMIT="test_encoder", **(OLD if v == "old" else NEW)), check=True, cwd=V)
    enc = os.path.join(OUT, "encoder")
    pre = "" if v == "base" else v + "_"   # each variant's inputs under its own names (the plans number their arrays differently)
    for f in glob.glob(os.path.join(enc, "*.npy")):
        os.replace(f, os.path.join(OUT, pre + os.path.basename(f)))
    text = open(os.path.join(enc, "test_encoder.loom")).read()
    if pre:
        text = text.replace('path("', 'path("' + pre)
    if v == "base":
        open(os.path.join(OUT, "test_encoder.loom"), "w").write(text)
    open(os.path.join(OUT, "bench.loom" if v == "base" else f"bench_{v}.loom"), "w").write(text + "\ncheck.benchmark<@t_encoder_granite4_vision> @encoder_bm\n")
    shutil.rmtree(enc)
# the encoder's main parts alone (timing only, zero inputs) at the same size: T tokens of 5 tiles, M = T / 4 query rows
sys.path.insert(0, V); sys.path.insert(0, os.path.dirname(V))
import gen_vision as G
T, M, E, FF = 5 * 576, 5 * 144, 1152, 4304
def fill(shape, ty="f32"):
    return f"tensor<{'x'.join(map(str, shape))}x{ty}>"
parts = [("attn_tile", G.attention(72, 16, E, 0, 0, 0, 72 ** -0.5, qseg=576, kseg=576), T, [("T", None), ("gw", None), ((T, E), "f32"), ((T, E), "f32"), ((T, E), "f32"), ((T, E), "f32")]),
         ("attn_full_q3072", G.attention(72, 16, 3 * E, 0, E, 2 * E, 72 ** -0.5), 3072, [("R", 3072), ("gw", None), ((3072, 3 * E), "f32"), ((3072, 3 * E), "f32"), ((3072, 3 * E), "f32"), ((3072, E), "f32")]),
         ("attn_full_q3072_wmma", G.attention_seg_wmma(72, 16, 3 * E, 72 ** -0.5, 0, 0, OK=E, OV=2 * E), 3072, [("R", 3072), ("gw", None), ((3072, 3 * E), "f32"), ((3072, 3 * E), "f32"), ((3072, 3 * E), "f32"), ((3072, E), "f32")]),
         ("attn_tile_wmma",G.attention_seg_wmma(72, 16, E, 72 ** -0.5, 576, 576), T, [("T", None), ("gw", None), ((T, E), "f32"), ((T, E), "f32"), ((T, E), "f32"), ((T, E), "f32")]),
         ("attn_tile_lds", G.attention_seg_lds(72, 16, E, 72 ** -0.5, 576, 576), T, [("T", None), ("gw", None), ((T, E), "f32"), ((T, E), "f32"), ((T, E), "f32"), ((T, E), "f32")]),
         ("attn_cross", G.attention(64, 18, E, 0, 0, 0, 0.125, qseg=16, kseg=64), M, [("M", None), ("gw", None), ((M, E), "f32"), ((T, E), "f32"), ((T, E), "f32"), ((M, E), "f32")]),
         ("gemm_qkv", G.gemm("f16", E, E), T, [("T", None), ("K", E), ("N", E), ((T, E), "f16"), ((T, 2), "f32"), ((E * E * 2,), "i8"), ((T, E), "f32")]),
         ("gemm_ffn_up_any", G.gemm_any("f16", E, FF), T, [("T", None), ("K", E), ("N", FF), ((T, E), "f16"), ((T, 2), "f32"), ((E * FF * 2,), "i8"), ((T, FF), "f32")]),
         ("gemm_ffn_down_any", G.gemm_any("f16", FF, E), T, [("T", None), ("K", FF), ("N", E), ((T, FF), "f16"), ((T, 2), "f32"), ((E * FF * 2,), "i8"), ((T, E), "f32")]),
         ("im2col", G.patch_im2col(16, "raster"), T, [("T", None), ("T", T), ("gw", None), ("W", 384), ((5 * 384 * 384 * 3,), "f32"), ((T, 768), "f16"), ((T, 2), "f32")]),
         ("gemm_patch", G.gemm("f16", 768, E), T, [("T", None), ("K", 768), ("N", E), ((T, 768), "f16"), ((T, 2), "f32"), ((E * 768 * 2,), "i8"), ((T, E), "f32")]),
         ("gemm_qkv_3072", G.gemm("f16", E, E), T, [("R", 3072), ("K", E), ("N", E), ((3072, E), "f16"), ((3072, 2), "f32"), ((E * E * 2,), "i8"), ((3072, E), "f32")]),
         ("gemm_qkv_m128", G.gemm_tile("f16", E, E, 128), T, [("R", 3072), ("K", E), ("N", E), ((3072, E), "f16"), ((3072, 2), "f32"), ((E * E * 2,), "i8"), ((3072, E), "f32")]),
         ("gemm_qkv_m256", G.gemm_tile("f16", E, E, 256), T, [("R", 3072), ("K", E), ("N", E), ((3072, E), "f16"), ((3072, 2), "f32"), ((E * E * 2,), "i8"), ((3072, E), "f32")]),
         ("gemm_ffn_up", G.gemm("f16", E, FF), T, [("T", None), ("K", E), ("N", FF), ((T, E), "f16"), ((T, 2), "f32"), ((E * FF * 2,), "i8"), ((T, FF), "f32")]),
         ("gemm_ffn_down", G.gemm("f16", FF, E), T, [("T", None), ("K", FF), ("N", E), ((T, FF), "f16"), ((T, 2), "f32"), ((E * FF * 2,), "i8"), ((T, E), "f32")]),
         ("patch", G.patch_embed(16, E, "f16", "raster", False, True), T, [("T", None), ("gw", None), ("W", 384), ((5 * 384 * 384 * 3,), "f32"), ((E * 768 * 2,), "i8"), ((E,), "f32"), ((T, E), "f32")])]
# head_dim 64 full-image attention (gemma4v 768 x 12, Qwen3.5 fused 1024 x 16) at 4096 tokens: attention_seg_wmma vs the f16 K/V pack +
# attention_flash64 (choice vision.attn.flash64, loom-skills#1687; the flash parts read already packed K/V)
F = 4096
for nm, NH, S, offs in (("g768", 12, 768, (0, 0, 0)), ("q1024_fused", 16, 3072, (0, 1024, 2048))):
    E6 = 64 * NH; sc = 64 ** -0.5; io = [("R", F), ("gw", None)]
    parts += [(f"attn64_{nm}_wmma", G.attention_seg_wmma(64, NH, S, sc, 0, 0, OQ=offs[0], OK=offs[1], OV=offs[2]), F,
               io + [((F, S), "f32")] * 3 + [((F, E6), "f32")]),
              (f"attn64_{nm}_flash", G.attention_flash64(NH, S, sc, offs[0]), F, io + [((F, S), "f32")] + [((F, E6), "f16")] * 2 + [((F, E6), "f32")]),
              (f"attn64_{nm}_pack", G.attention_pack_kv_f16(E6, S, offs[1], offs[2]), F,
               [("R", F)] + [((F, S), "f32")] * 2 + [((F, E6), "f16")] * 2)]
srcs = {}; cases = []
for name, (kn, ks), rows, args in parts:
    srcs[kn] = ks; L = [f"check.case public @{name} {{"]; av, at = [], []
    for i, (a, b) in enumerate(args):
        if b is None or isinstance(b, int):
            v = {"T": T, "M": M, "gw": 24}.get(a, b); L.append(f"  %s{i} = check.literal value({v}) : index"); av.append(f"%s{i}"); at.append("index")
        else:
            L.append(f"  %b{i} = check.generate.fill value({'0' if b == 'i8' else '0.0'}) : {fill(a, b)}"); av.append(f"%b{i}"); at.append(fill(a, b))
    grid = [av[0]] + ([av[2]] if name.startswith("gemm") else [])
    L.append(f"  kernel.launch @{kn}[{', '.join(grid)}]({', '.join(av)}) : [{', '.join('index' for _ in grid)}]({', '.join(at)})")
    L.append("  check.return\n}\n"); L.append(f"check.benchmark<@{name}> @{name}_bm\n"); cases.append("\n".join(L))
hdr = text[:text.index("kernel.def")] if "amdgpu.target" in text[:text.index("kernel.def")] else ""
open(os.path.join(OUT, "bench_parts.loom"), "w").write(hdr + "\n".join(srcs.values()) + "\n" + "\n".join(cases))
print("wrote", sorted(os.path.basename(f) for f in glob.glob(os.path.join(OUT, "*.loom"))))
