"""Run the whole unit-test suite (what `python -m unittest discover -s tests` runs) across CPU-count worker processes.

usage: python tests/run_sharded.py [-j N] [--part all|solo|K/N]
  --part solo   only the SOLO tests; --part K/N  the K-th (0-based) of N weight-balanced groups of the rest (one CI job each, so the
  groups run on separate runners); default all: SOLO first, then everything else, over -j processes.

Discovers every test, packs the test ids into N shards (longest first onto the lightest shard; SLOW lists the few tests that
take seconds, every other test counts as FAST), runs each shard (this script with --worker FILE, the ids one per line, so Windows' command-line limit does not matter) in its own process, prints each
shard's output when it ends, and fails when any shard fails or when the shards did not load exactly the tests discovered.
Same tests and the same pass condition as the serial command, in about the time of its longest test plus 1/N of the rest.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TESTS = Path(__file__).resolve().parent
SLOW = {   # seconds on a GitHub Linux runner; only the order of magnitude matters for balancing
    "test_qwen4exp_generator.Qwen4expGenerator.test_text_only_target_only": 105,
    "test_qwen4exp_generator.Qwen4expGenerator.test_published_preset_without_catalog": 100,
    "test_kb_source_nodes.SourceNodeRoutingTests.test_every_fleet_config_loads_none_of_them": 32,
    "test_wait_vram.WaitVram.test_a_gpu_that_holds_memory_by_itself_does_not_block_forever": 22,
    "test_route_load.RouteLoadTests.test_every_fleet_config_routes_and_loads_less_than_the_old_set": 16,
    "test_qwen4exp_generator.Qwen4expGenerator.test_expert_prefill_design": 13,
    "test_qwen4exp_generator.Qwen4expGenerator.test_geometry_guard": 13,
}
SOLO = (   # tests whose peak memory exceeds a CI runner's RAM share (the gemma4 kernel-test generation peaks near 25 GB): run alone, before the rest
    "test_ktest_bigpool.BigPool.test_per_head_dim_chains_of_gemma4",
    "test_ktest_bigpool.BigPool.test_plain_chain",
)
FAST = 0.4


def ids(suite):
    for t in suite:
        if isinstance(t, unittest.TestSuite):
            yield from ids(t)
        else:
            yield t.id()


def worker(path):
    names = Path(path).read_text().split()
    suite = unittest.defaultTestLoader.loadTestsFromNames(names)
    result = unittest.TextTestRunner(verbosity=2, durations=12).run(suite)
    print(f"sharded worker: {suite.countTestCases()} of {len(names)} cases loaded")   # a class whose setUpClass skips runs fewer than it holds, so "Ran N" is no count
    return 0 if result.wasSuccessful() and suite.countTestCases() == len(names) else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-j", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--part", default="all", help="all (default), solo, or K/N")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker:
        sys.path[:0] = [os.getcwd(), str(TESTS)]   # what `python -m unittest discover -s tests` has from the repo root
        return worker(a.worker)
    n = max(1, a.j)
    sys.path.insert(0, str(TESTS))
    every = list(ids(unittest.defaultTestLoader.discover(str(TESTS))))
    skipped_modules = [i for i in every if i.startswith("unittest.loader.ModuleSkipped")]   # a module that skips itself at import: nothing to run
    found = [i for i in every if i not in skipped_modules]
    solo = [i for i in found if i in SOLO]
    bad = [i for i in found if i.startswith("unittest.loader._FailedTest")]

    def pack(items, k):
        groups = [[0.0, []] for _ in range(k)]
        for i in sorted(items, key=lambda i: -SLOW.get(i, FAST)):
            g = min(groups, key=lambda g: g[0])
            g[0] += SLOW.get(i, FAST)
            g[1].append(i)
        return groups

    rest = [i for i in found if i not in SOLO]
    if a.part == "all":
        want, run_solo = found, bool(solo)
    elif a.part == "solo":
        want, run_solo, rest = solo, bool(solo), []
    else:
        k, m = map(int, a.part.split("/"))
        rest = pack(rest, m)[k][1]
        want, run_solo = rest, False
    shards = pack(rest, n)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONPATH=os.pathsep.join(filter(None, [str(TESTS), os.environ.get("PYTHONPATH")])))

    lock = threading.Lock()

    def run(k, shard):
        """Run one shard, echoing its lines as they come (prefixed by shard) so a hung or killed worker shows its last test."""
        if not shard[1]:
            return 0, ""
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "ids.txt"
            f.write_text("\n".join(shard[1]))
            p = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--worker", str(f)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 encoding="utf-8", errors="replace", start_new_session=os.name == "posix")   # a test that signals its process group hits its own worker only
            out = []
            for line in p.stdout:
                out.append(line)
                with lock:
                    print(f"[{k}] {line}", end="", flush=True)
            return p.wait(), "".join(out)

    sys.stdout.reconfigure(errors="replace")
    ran, rc = 0, 1 if bad else 0
    with ThreadPoolExecutor(n) as ex:
        results = [run("solo", [0.0, solo])] if run_solo else []   # finishes before the parallel shards start
        results += ex.map(lambda ks: run(*ks), enumerate(shards))
        for code, out in results:
            rc |= code
            ran += sum(int(x) for x in re.findall(r"^sharded worker: (\d+) of \d+ cases loaded", out, re.M))
    print(f"\nsharded {a.part}: {ran} of {len(want)} selected tests loaded and run in {n} processes ({len(found)} discovered, {len(skipped_modules)} modules skip themselves); {'FAILED' if rc else 'OK'}")
    if ran != len(want):
        print("the shards did not load exactly the discovered tests")
        rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
