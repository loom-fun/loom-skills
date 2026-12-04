#!/usr/bin/env python3
"""Experiment kbench suite (do not merge): the starter's minicpmv4_7 kernel tests and the whole encoder on the real
projector vs vision/ref_vit.py (base = the choices facet/vision turns on; old = all four vision levers off), each also as
a benchmark (bench.loom, bench_old.loom).

usage: gen_tests.py ROOT OUTDIR [VARIANT ...]    Env: MCV_MMPROJ (a local projector), MCV_SIZE (WxH, default 640x480)."""
import glob, os, shutil, subprocess, sys, urllib.request
ROOT = os.path.abspath(sys.argv[1]); OUT = os.path.abspath(sys.argv[2])
V = os.path.join(ROOT, "skills", "loom-port-llm", "starter", "vision")
URL = ("https://huggingface.co/openbmb/MiniCPM-V-4.7-1B-gguf/resolve/e81247fa2eac0d99e43aeac55da199221959af15/"
       "mmproj-model-f16.gguf")
NEW = dict(VISION_GEMM_EDGE="1", VISION_PATCH_GEMM="1", VISION_SCALE_REUSE="1", VISION_ATTN_WMMA="1")
OLD = {k: "0" for k in NEW}
env = dict(os.environ, VISION_TEST_DIR=OUT, **NEW)
for t in ("test_minicpmv", "test_basic", "test_attn", "test_gemm"):
    subprocess.run([sys.executable, os.path.join(V, "tests", t + ".py")], env=dict(env, VISION_TEST_EMIT=t), check=True, cwd=os.path.join(V, "tests"))
mm = os.environ.get("MCV_MMPROJ")
if not mm:
    cache = os.path.join(os.path.expanduser("~"), ".cache", "devlab-mcv-vision"); os.makedirs(cache, exist_ok=True)
    mm = os.path.join(cache, "mmproj-e81247fa.gguf")
    for i in range(4):
        if os.path.exists(mm):
            break
        try:
            print("download", URL, flush=True); urllib.request.urlretrieve(URL, mm + ".part"); os.replace(mm + ".part", mm)
        except Exception as e:  # the runners' HF mirror can time out on a first fetch
            print("download failed", e, flush=True)
w, h = os.environ.get("MCV_SIZE", "640x480").split("x")
VAR = {"old": OLD, "nowmma": dict(NEW, VISION_ATTN_WMMA="0"), "noedge": dict(NEW, VISION_GEMM_EDGE="0"),
       "nopatch": dict(NEW, VISION_PATCH_GEMM="0"), "noscale": dict(NEW, VISION_SCALE_REUSE="0")}
for v in ["base"] + [v for v in sys.argv[3:] if v in VAR]:
    subprocess.run([sys.executable, os.path.join(V, "test_encoder.py"), "--nowrite", mm, h, w],
                   env=dict(env, VISION_TEST_EMIT="test_encoder", **VAR.get(v, NEW)), check=True, cwd=V)
    enc = os.path.join(OUT, "encoder")
    pre = "" if v == "base" else v + "_"
    for f in glob.glob(os.path.join(enc, "*.npy")):
        os.replace(f, os.path.join(OUT, pre + os.path.basename(f)))
    text = open(os.path.join(enc, "test_encoder.loom")).read()
    if pre:
        text = text.replace('path("', 'path("' + pre)
    if v == "base":
        open(os.path.join(OUT, "test_encoder.loom"), "w").write(text)
    else:
        open(os.path.join(OUT, f"test_encoder_{v}.loom"), "w").write(text)
    open(os.path.join(OUT, "bench.loom" if v == "base" else f"bench_{v}.loom"), "w").write(text + "\ncheck.benchmark<@t_encoder_minicpmv4_7> @encoder_bm\n")
    shutil.rmtree(enc)
print("wrote", sorted(os.path.basename(f) for f in glob.glob(os.path.join(OUT, "*.loom"))))
