"""A Gufo pin on the Qwen4-35B-A3B card (Strix Halo) for the tests of Gufo jobs and fills: no card of .github/nightly-models.json pins Gufo
at its own quant, so the tests use this fixture, the pin as it last stood (a UD-Q4_K_XL GGUF beside the card's Q4_K_M)."""
import contextlib
import json
import os
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
QWEN4 = "Qwen-Qwen4-35B-A3B-loom"
DEV = "strix-halo"
PIN = json.loads(r'''{
 "image": "ghcr.io/gufo-org/toolboxes/gufo-runtime@sha256:5879bce86eafb25d8fcd2e60098461487b44084f5d31fd932ebf772038e7afec",
 "model": "unsloth/Qwen4-35B-A3B-GGUF@85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
 "draft": "unsloth/Qwen4-35B-A3B-GGUF@85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
 "speculative": "mtp",
 "projector": "unsloth/Qwen4-35B-A3B-GGUF@85a51187d937d87d799be9a10fa30732ee31432c/mmproj-BF16.gguf",
 "context": 65536,
 "version": "0.40.0 (37f2000)",
 "label": "Gufo (UD-Q4_K_XL)",
 "differs": [
  "model: Gufo's own GGUF, unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL @85a51187 (shard 1/2 sha256 c70ce391/419b9385); gufo 0.40.0 cannot load the card's Q4_K_M (Q4_K embedding and attention, Q5_0 per-layer table)",
  "drafting: Gufo's built-in MTP head (blk.40 of its own GGUF, Q5_K re-encoded to Q8_0 at load; --mtp-model = shard 1), not the card's Q4_K_M MTP sidecar",
  "engine: gufo release container 0.40.0, image sha256 5879bce8; 4 streams with --sessions 4, the faster of its drafted and undrafted loads"
 ]
}''')


@contextlib.contextmanager
def pinned(*modules):
    """A copy of nightly-models.json with PIN on QWEN4, set as the NIGHTLY of each of MODULES while the block runs."""
    doc = json.load(open(os.path.join(ROOT, ".github", "nightly-models.json")))
    for m in doc["models"]:
        if m["repo"].endswith("/" + QWEN4):
            m["gufo"] = {DEV: PIN}
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "nightly.json")
        json.dump(doc, open(path, "w"))
        old = [m.NIGHTLY for m in modules]
        for m in modules:
            m.NIGHTLY = path
        try:
            yield path
        finally:
            for m, o in zip(modules, old):
                m.NIGHTLY = o
