#!/usr/bin/env python3
"""acc_g15: not a kernel bench. Runs fwd.py (CPU, exact f32 math vs fake-quantized prefill GEMM operands, KL per number format) on the runner. usage: gen.py ROOT RUNDIR VARIANT..."""
import os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__)); run = os.path.abspath(sys.argv[2]); out = os.path.join(os.path.dirname(run), "out")
def sh(c): print("+", c, flush=True); return subprocess.call(c, shell=True)
d = os.path.join(os.path.dirname(run), "acc"); os.makedirs(d, exist_ok=True)
g = os.path.join(d, "m.gguf"); pk = os.path.join(d, "site")
url = "https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/main/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
if not os.path.exists(g): assert sh(f"curl -sSL --retry 5 -o {g} {url}") == 0
print("gguf bytes", os.path.getsize(g), flush=True)
idx = "--index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple"
if sh(f"{sys.executable} -m pip install -q --target {pk} numpy torch {idx}") and sh(f"python3 -m venv {d}/v && {d}/v/bin/pip install -q numpy torch {idx}"):
    assert sh(f"curl -LsSf https://astral.sh/uv/install.sh | UV_INSTALL_DIR={d} sh && {d}/uv venv {d}/v && {d}/uv pip install -p {d}/v/bin/python numpy torch {idx}") == 0
py = f"{d}/v/bin/python" if os.path.exists(f"{d}/v/bin/python") else sys.executable
rc = subprocess.call([py, "-u", os.path.join(here, "fwd.py"), os.path.join(out, "kl.json"), *sys.argv[3:]], env=dict(os.environ, GGUF=g, NT="16", PYTHONPATH="" if "/v/" in py else pk))
print("fwd rc", rc, flush=True); os.remove(g)
