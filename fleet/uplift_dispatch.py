#!/usr/bin/env python3
"""Dispatch one model's SDK uplift from loom-skills main."""

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from urllib.request import urlopen

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "skills", "loom-setup", "scripts"))
import sdk_pin  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="production model slug or loom-fun/NAME")
    parser.add_argument("sdk", nargs="?", default=sdk_pin.current()["hrx_loom"],
                        help="target SDK version X.Y.Z (default: the SDK the skills target, skills/loom-setup/sdk.json)")
    parser.add_argument("--gufo-bundle-run", type=int, help="run containing the bundle for the logits gate")
    parser.add_argument("--qualify-only", action="store_true", help="run DevLab without publishing")
    parser.add_argument("--dry-run", action="store_true", help="resolve the baseline and print the dispatch command")
    parser.add_argument("--from-run", type=int, help="publish this finished qualify-only run instead of measuring again "
                        "(the reviewed fix was qualified on its branch and merged; see fleet/uplift_reuse.py)")
    args = parser.parse_args()
    slug = args.model.removeprefix("loom-fun/")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", slug) or ".." in slug or "--" in slug:
        parser.error("expected a model in loom-fun")
    if not re.fullmatch(r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)", args.sdk):
        parser.error("expected a released SDK version X.Y.Z")
    if args.gufo_bundle_run is not None and args.gufo_bundle_run < 1:
        parser.error("the bundle run must be a positive integer")

    repo = f"loom-fun/{slug}"
    import uplift_eligibility
    why = uplift_eligibility.check(repo)
    if why:
        parser.error(f"{repo} is not eligible for an SDK uplift: {why}")
    with urlopen(f"https://huggingface.co/api/models/{repo}", timeout=30) as response:
        model = json.load(response)
    revision = model.get("sha", "")
    if model.get("id") != repo or not re.fullmatch(r"[0-9a-f]{40}", revision):
        parser.error(f"could not resolve the exact production revision of {repo}")
    command = ["gh", "workflow", "run", "devlab-uplift.yml", "--repo", "loom-fun/loom-skills", "--ref", "main",
               "-f", f"repo={repo}", "-f", f"baseline_revision={revision}", "-f", f"candidate_sdk={args.sdk}",
               "-f", f"publish={str(not args.qualify_only).lower()}"]
    if args.gufo_bundle_run:
        command.extend(["-f", f"gufo_bundle_run={args.gufo_bundle_run}"])
    if args.from_run:
        command.extend(["-f", f"from_run={args.from_run}"])
    print(shlex.join(command), flush=True)
    if not args.dry_run:
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
