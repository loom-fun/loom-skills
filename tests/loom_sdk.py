"""Find a Loom tool (loom-compile, loom-link, loom-opt) for the tests, and only one of the SDK the skills target.

The tests compile kernels with the hrx-loom the skills pin (skills/loom-setup/sdk.json). A loom-compile of another
release (a stale pipx install on PATH, say) rejects or compiles the kernels differently, which is a toolchain mismatch,
not a regression, so such a tool is not used and the test skips with the reason. Order: LOOM_<TOOL> (taken as given),
the tool on PATH, then ~/loom/.venv. The Linux CI job installs the pinned hrx-loom (agent-compatibility.yml), so there they run; Windows CI skips them.
"""
import glob
import json
import os
import shutil
from pathlib import Path

PIN = json.loads((Path(__file__).resolve().parents[1] / "skills/loom-setup/sdk.json").read_text())["sdk"]["hrx_loom"]


def version(tool):
    """The hrx-loom release of the venv a tool belongs to, or None."""
    venv = Path(os.path.realpath(tool)).parent.parent
    for pat in ("lib/python*/site-packages", "Lib/site-packages"):
        for sp in glob.glob(str(venv / pat)):
            for d in glob.glob(os.path.join(sp, "hrx_loom-*.dist-info")):
                return os.path.basename(d)[len("hrx_loom-"):-len(".dist-info")]
    return None


def tool(name):
    env = os.environ.get(name.upper().replace("-", "_"))
    if env and os.path.exists(env):
        return env
    for c in (shutil.which(name), str(Path.home() / "loom/.venv/bin" / name)):
        if c and os.path.exists(c) and version(c) == PIN:
            return c


def why_missing(name):
    return f"{name} of hrx-loom {PIN} not found (set {name.upper().replace('-', '_')}; PATH and ~/loom/.venv are used only at that release)"
