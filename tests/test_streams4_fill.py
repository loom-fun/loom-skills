"""The 4-stream row comes from one job (methodology rules 4 and 5), end to end on the Qwen4 Strix Halo card: its fill with Gufo's 4 streams
missing (job_presets.apply re-runs every engine's 4-stream steps with Loom's), the job's files ingested by regen.py ingest_full as one
4-stream-only session (make_info.py perf --metrics streams4; Vulkan and Gufo --merge-rows), and the card built and rendered from them: every
engine's 4-stream value names that one job."""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "fleet"))
sys.path.insert(0, os.path.join(ROOT, ".github", "scripts"))
import regen  # noqa: E402
from test_ab_jobs import run_script  # noqa: E402

QWEN4 = "Qwen-Qwen4-35B-A3B-loom"
DEV = "strix-halo"
C = os.path.join(ROOT, "skills", "loom-benchmark", "scripts", "card")
F = os.path.join(C, "test", "flint")   # a hermetic package and its evidence (check.sh)
RUN = "6001"


def c4_log(path, rates, tag):
    """a c4_steady.py log (devlab_perf.sh appends one line per timed run, then the session end)"""
    with open(path, "a") as f:
        for r in rates:
            f.write(json.dumps({"streams": 4, "window_s": 8, "agg_tps": r, "time": "2026-12-06T11:00:00Z"}) + "\n")
        f.write(json.dumps({"session_end": tag}) + "\n")


# the files each step of the fill leaves in the job's output (devlab_perf.sh): Loom 140, llama.cpp ROCm 90 / 95 drafted, Vulkan 70 / 72,
# Gufo 100 / 120 drafted
STEP_FILES = {
    "c4:staging": lambda d: c4_log(f"{d}/c4_staging.txt", [139.0, 140.0, 141.0], "staging"),
    "gufoc4": lambda d: c4_log(f"{d}/c4_gufo.txt", [99.0, 100.0, 101.0], "gufo"),
    "gufoc4d": lambda d: c4_log(f"{d}/c4_gufo_drafted.txt", [119.0, 120.0, 121.0], "gufo"),
    "llamac4@rocm.nodraft": lambda d: c4_log(f"{d}/c4_llamacpp-rocm.nodraft_n3.txt", [89.0, 90.0, 91.0], "llamacpp-rocm.nodraft-n3"),
    "llamac4@rocm": lambda d: c4_log(f"{d}/c4_llamacpp-rocm_n3.txt", [94.0, 95.0, 96.0], "llamacpp-rocm-n3"),
    "llamac4@vulkan.perslot.nodraft": lambda d: c4_log(f"{d}/c4_llamacpp-vulkan.perslot.nodraft_n3.txt", [69.0, 70.0, 71.0], "v"),
    "llamac4@vulkan": lambda d: c4_log(f"{d}/c4_llamacpp-vulkan_n3.txt", [71.0, 72.0, 73.0], "v"),
    "longout:staging": lambda d: None,
}


def tool(*args, cwd=None):
    r = subprocess.run([sys.executable, "-I", *map(str, args)], cwd=cwd, capture_output=True, text=True)
    if r.returncode:
        raise AssertionError(" ".join(map(str, args))[:200] + "\n" + r.stderr[-1500:])


class GufoMissingFill(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        os.environ.setdefault("LOOM_CARD_UPSTREAM", "none")
        os.environ.setdefault("LOOM_DEVICE_RESULTS", "none")

    def fill_job(self):
        """Qwen4's Strix fill: every row stored except Gufo's 4 streams (gufo_c4)"""
        have = os.path.join(self.tmp, "have.json")
        rows = ["func", "ktest", "gates:dev", "perf", "perf_long", "c4", "llama_rocm:b1397", "llama_vulkan:b12211", "llama_rocm_c4:b1397",
                "llama_vulkan_c4:b12211", "gufoperf:0.40.0 (37f2000)"]
        json.dump({QWEN4: {DEV: {"have": rows, "add": []}}}, open(have, "w"))
        return json.loads(run_script("strix_ab_jobs.py", ["--baselines", "--preset", "fill", "--have", have, QWEN4]))["jobs"][0]

    def published_card(self):
        """the card before the fill: Loom and llama.cpp ROCm (run 5001), llama.cpp Vulkan (5002) and Gufo (5003) sessions"""
        t, pkg = self.tmp, os.path.join(self.tmp, "card")
        shutil.copytree(os.path.join(F, "pkg"), pkg)
        src = ["--device", f"{F}/evidence/device.json", "--hrx-loom", f"{F}/evidence/hrx_loom.json", "--package", f"{F}/pkg", "--gpu", DEV,
               "--source-kind", "devlab", "--date", "2026-11-20"]
        tool(f"{C}/make_info.py", "perf", "--loom-jsonl", f"{F}/evidence/loom.jsonl", "--llama-jsonl", f"{F}/evidence/llama.jsonl",
             "--c4-loom", f"{F}/evidence/c4_loom_runs.txt", "--c4-llama", f"{F}/evidence/c4_llama_runs.txt", "--baseline-version", "b1397",
             "--baseline-args", "-ngl 99 -c 65536 -np 1", *src, "--run", "5001", "-o", f"{t}/p_rocm.json")
        ext = ["--device", "none", "--hrx-loom", "none", "--package", f"{F}/pkg", "--gpu", DEV, "--source-kind", "devlab", "--date", "2026-11-20"]
        tool(f"{C}/make_info.py", "perf", "--llama-jsonl", f"{F}/evidence/verify_llama.jsonl", "--c4-llama", f"{F}/evidence/c4_llama_runs.txt",
             "--backend", "vulkan", "--baseline-version", "b12211", "--baseline-sha256", "ab" * 32, "--baseline-args", "-ngl 99 -c 36864 -np 1",
             *ext, "--run", "5002", "-o", f"{t}/p_vk.json")
        tool(f"{C}/make_info.py", "perf", "--llama-jsonl", f"{F}/evidence/verify_llama.jsonl", "--c4-llama", f"{F}/evidence/c4_llama_runs.txt",
             "--backend", "gufo", "--baseline-name", "Gufo", "--baseline-version", "0.40.0 (37f2000)",
             "--baseline-model", "unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
             "--baseline-label", "Gufo (UD-Q4_K_XL)", "--baseline-args", "--speculative off --sessions 4",
             "--differs", "engine: gufo release container 0.40.0; 4 streams undrafted with --sessions 4", *ext, "--run", "5003", "-o", f"{t}/p_gf.json")
        tool(f"{C}/make_info.py", "build", pkg, "--repo", f"loom-fun-staging/{QWEN4}", "--gpus", DEV, "--memory-bytes", "67000000000",
             "--evidence", f"{t}/p_rocm.json", f"{t}/p_vk.json", f"{t}/p_gf.json", f"{F}/evidence/roofline.json", "-o", f"{pkg}/info.json")
        return pkg

    def job_dir(self, steps):
        d = os.path.join(self.tmp, "job")
        os.makedirs(d)
        for s in steps:
            STEP_FILES[s](d)
        open(f"{d}/programs_sha256.txt", "w").write(regen.card_lib.programs_sha256(os.path.join(F, "pkg")) + "\n")
        open(f"{d}/llamacpp_release-vulkan.perslot.nodraft.sha256", "w").write("ab" * 32 + "\n")
        open(f"{d}/gufo_args_off.txt", "w").write("--model /hf/hub/m-00001-of-00002.gguf --speculative off --sessions 4\n")
        open(f"{d}/gufo_args_c4on.txt", "w").write("--model /hf/hub/m-00001-of-00002.gguf --speculative mtp --sessions 4\n")
        return d

    def ingest(self, d, card):
        st = types.SimpleNamespace(d={"mode": "ab", "opts": {"new_org": "loom-fun-staging"}})
        e = {"dir": d, "device": DEV, "slug": QWEN4, "card_revision": f"loom-fun-staging/{QWEN4}@" + "c" * 40, "run": RUN,
             "job_url": f"https://github.com/loom-fun/loom-skills/actions/runs/{RUN}/job/1", "completed": "2026-12-06T12:00:00Z"}
        W = os.path.join(self.tmp, "W")
        os.makedirs(W)
        calls = []

        def run_tool(args, cwd):
            calls.append([str(a) for a in args])
            name = os.path.basename(str(args[0]))
            if name == "pull_devlab.py":   # the runner's identity (offline: the fixture's)
                shutil.copy(f"{F}/evidence/device.json", os.path.join(cwd, "dev.json"))
                shutil.copy(f"{F}/evidence/hrx_loom.json", os.path.join(cwd, "hrx.json"))
            elif name == "make_info.py" and args[1] == "roofline":   # needs the GGUF: the fixture's roofline evidence
                shutil.copy(f"{F}/evidence/roofline.json", os.path.join(cwd, "ev_roof.json"))
            else:
                tool(*args, cwd=cwd)
        with mock.patch.object(regen, "hf_snapshot", lambda repo, rev, out: shutil.copytree(card, out)), \
                mock.patch.object(regen, "hf_head", lambda r: "h" * 40), mock.patch.object(regen, "run_tool", run_tool):
            out, _, _ = regen.ingest_full(st, "job", e, W)
        tool(f"{C}/render_card.py", out)
        return out, calls

    def test_the_fill_is_ingested_as_one_job(self):
        j = self.fill_job()
        self.assertEqual(j["steps"], ["c4:staging"] * 2 + ["gufoc4", "gufoc4d", "llamac4@rocm.nodraft", "llamac4@rocm",
                                                              "llamac4@vulkan.perslot.nodraft", "llamac4@vulkan"])
        out, calls = self.ingest(self.job_dir(j["steps"]), self.published_card())
        perf = [c for c in calls if os.path.basename(c[0]) == "make_info.py" and c[1] == "perf"]
        self.assertEqual(len(perf), 3)   # one session per engine table: Loom with llama.cpp ROCm, Vulkan, Gufo
        for c in perf:
            self.assertEqual(c[c.index("--metrics") + 1], "streams4")
            self.assertEqual(c[c.index("--run") + 1], RUN)
        self.assertNotIn("--merge-rows", perf[0])
        self.assertIn("--merge-rows", perf[1])
        self.assertIn("--merge-rows", perf[2])
        info = json.load(open(os.path.join(out, "info.json"), encoding="utf-8"))
        p = info["devices"][DEV]["performance"]
        srcs = info["sources"]
        rocm = [s for s in p["sessions"] if "streams4" in s["metrics"]][-1]   # the row's latest Loom / llama.cpp ROCm session
        self.assertEqual((rocm["metrics"]["streams4"]["loom"], rocm["metrics"]["streams4"]["baseline"]), (140.0, 95.0))
        names = {rocm["source"]}
        for b, want in (("vulkan", 72.0), ("gufo", 120.0)):
            m = p["baselines"][b]["session"]["metrics"]
            self.assertEqual(m["streams4"]["baseline"], want)   # each engine's faster load (rule 4)
            names.add(m["streams4"]["baseline_from"]["source"])
            self.assertNotIn("baseline_from", m["decode"])   # the stored 1-stream rows stay
        # the 4-stream row names one job (a baseline-only session is its own source entry of the same run: no device identity)
        self.assertEqual({(srcs[n]["run"], srcs[n]["url"]) for n in names}, {(RUN, f"https://github.com/loom-fun/loom-skills/actions/runs/{RUN}/job/1")})
        self.assertEqual(p["baseline"]["version"], "llamacpp-rocm/b1397")   # the card's own build (nightly-models.json llamacpp)
        g = p["baselines"]["gufo"]["baseline"]
        self.assertEqual([x for x in g["differs"] if x.startswith("engine:")],   # the entry's engine line replaces the stored one
                         [x for x in regen.gufo_pin(QWEN4, DEV)["differs"] if x.startswith("engine:")])
        readme = open(os.path.join(out, "README.md"), encoding="utf-8").read()
        job = rf"\[DevLab Dispatch run {RUN}\]\(https://github.com/loom-fun/loom-skills/actions/runs/{RUN}/job/1\)"
        self.assertRegex(readme, r"\| 4 streams, aggregate decode tok/s \| 140\.0 ¹ \|")   # Loom's and llama.cpp ROCm's value: the footnote's job
        self.assertRegex(readme, rf"\n- ¹ Measured 2026-12-06; .*source: {job}\.\n")
        for label in ("llama.cpp Vulkan", "Gufo (UD-Q4_K_XL)"):
            line = next(x for x in readme.split("\n") if x.startswith(f"- {label}: "))
            self.assertRegex(line, rf"; streams4 measured 2026-12-06; source: {job}")
        self.assertEqual(set(re.findall(r"streams4 measured (\S+); source: \[([^]]+)\]", readme)), {("2026-12-06", f"DevLab Dispatch run {RUN}")})


    def test_a_fill_missing_an_engine_is_refused(self):
        steps = [s for s in self.fill_job()["steps"] if not s.startswith("gufoc4")]   # an older fill: Gufo's 4 streams not re-run
        with self.assertRaisesRegex(RuntimeError, r"every engine of the 4-stream row .*Gufo"):
            self.ingest(self.job_dir(steps), self.published_card())


if __name__ == "__main__":
    unittest.main()
