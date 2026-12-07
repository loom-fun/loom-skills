"""A package's build identity as gates.sh computes it (no dependencies: the KL gate's scorer venv imports it too)."""
import glob
import hashlib
import os


def pkg_hash(pkg_dir):
    """gates.sh's build identity: sha256 of model.json and the program/*.loom files, first 12 hex digits."""
    h = hashlib.sha256()
    for f in [os.path.join(pkg_dir, "model.json")] + sorted(glob.glob(os.path.join(pkg_dir, "program", "*.loom"))):
        if os.path.exists(f):
            h.update(open(f, "rb").read())
    return h.hexdigest()[:12]
