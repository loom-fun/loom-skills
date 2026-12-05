"""Run the whole unit-test suite (what `python -m unittest discover -s tests` runs) across CPU-count worker processes.

usage: python tests/run_sharded.py [-j N]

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
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TESTS = Path(__file__).resolve().parent
SLOW = {   # seconds, measured on a 4-core runner; only the order of magnitude matters for balancing
    "test_ktest_bigpool.BigPool.test_per_head_dim_chains_of_gemma4": 83,
    "test_qwen4exp_generator.Qwen4expGenerator.test_text_only_target_only": 22,
    "test_wait_vram.WaitVram.test_a_gpu_that_holds_memory_by_itself_does_not_block_forever": 22,
    "test_qwen4exp_generator.Qwen4expGenerator.test_published_preset_without_catalog": 20,
    "test_route_load.RouteLoadTests.test_every_fleet_config_routes_and_loads_less_than_the_old_set": 16,
    "test_ktest_bigpool.BigPool.test_plain_chain": 15,
}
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
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print(f"sharded worker: {suite.countTestCases()} of {len(names)} cases loaded")   # a class whose setUpClass skips runs fewer than it holds, so "Ran N" is no count
    return 0 if result.wasSuccessful() and suite.countTestCases() == len(names) else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-j", type=int, default=os.cpu_count() or 1)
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
    bad = [i for i in found if i.startswith("unittest.loader._FailedTest")]
    shards = [[0.0, []] for _ in range(n)]
    for i in sorted(found, key=lambda i: -SLOW.get(i, FAST)):
        s = min(shards, key=lambda s: s[0])
        s[0] += SLOW.get(i, FAST)
        s[1].append(i)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONPATH=os.pathsep.join(filter(None, [str(TESTS), os.environ.get("PYTHONPATH")])))

    def run(shard):
        if not shard[1]:
            return 0, ""
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "ids.txt"
            f.write_text("\n".join(shard[1]))
            p = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", str(f)], env=env, capture_output=True, encoding="utf-8", errors="replace", start_new_session=os.name == "posix")   # a test that signals its process group hits its own worker only
        return p.returncode, p.stdout + p.stderr

    sys.stdout.reconfigure(errors="replace")
    if os.name == "posix":   # DEBUG: who signals the parent
        import signal, threading
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
        def watch():
            info = signal.sigwaitinfo({signal.SIGTERM})
            cmd = ""
            try:
                cmd = open(f"/proc/{info.si_pid}/cmdline").read().replace("\0", " ")
            except OSError:
                pass
            print(f"DEBUG parent got SIGTERM from pid {info.si_pid} uid {info.si_uid} cmd {cmd!r}", flush=True)
            os._exit(143)
        threading.Thread(target=watch, daemon=True).start()
    ran, rc = 0, 1 if bad else 0
    with ThreadPoolExecutor(n) as ex:
        for code, out in ex.map(run, shards):
            print(out, end="")
            rc |= code
            ran += sum(int(x) for x in re.findall(r"^sharded worker: (\d+) of \d+ cases loaded", out, re.M))
    print(f"\nsharded: {ran} of {len(found)} discovered tests loaded and run in {n} processes ({len(skipped_modules)} modules skip themselves); {'FAILED' if rc else 'OK'}")
    if ran != len(found):
        print("the shards did not load exactly the discovered tests")
        rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
