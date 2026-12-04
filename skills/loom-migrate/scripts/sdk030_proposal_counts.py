"""The v0.2.0 -> v0.3.0 program migration of a generated speculative package: SDK 0.3 proposal accounting.

The transform belongs to the kit, which emits it for every drafted package pinned to 0.3 or newer
(skills/loom-port-llm/starter/draft/proposal_counts.py); this entry point applies it to a package built or published
before (the SDK uplift: .github/scripts/devlab_perf.sh). Idempotent. usage: sdk030_proposal_counts.py PACKAGE
"""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "loom-port-llm", "starter", "draft"))
from proposal_counts import COUNT, DRAFT_KINDS, EMITTED, apply, migrate  # noqa: E402,F401

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    migrate(parser.parse_args().package)
