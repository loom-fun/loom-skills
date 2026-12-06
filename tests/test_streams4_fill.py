"""A fill re-measures only the stale or missing 4-stream loads (methodology rule 17: never a row re-run only to share a job), end to end on
the Strix Halo card with a Gufo column: the fill job generated, its files ingested by regen.py ingest_full (each engine's row merged on its
own: Vulkan and Gufo --merge-rows, llama.cpp ROCm --merge-rows into the row the card shows, Loom alone with --baseline-from-info), and the
card built and rendered: it names each side's job."""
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
sys.path.insert(0, os.path.join(ROOT, "skills", "loom-benchmark", "scripts", "card"))
import make_info  # noqa: E402
import render_card  # noqa: E402,F401
import regen  # noqa: E402
from test_ab_jobs import run_script  # noqa: E402

QWEN4 = "Qwen-Qwen4-35B-A3B-loom"
DEV = "strix-halo"
C = os.path.join(ROOT, "skills", "loom-benchmark", "scripts", "card")
F = os.path.join(C, "test", "flint")   # a hermetic package and its evidence (check.sh)
RUN = "6001"
ST_SLUG = "amd-Qwen3.8-27B-Quark-AWQ-MXFP4-loom"   # a safetensors card (vLLM baseline) on the R9700
R9 = "radeon-r9700"
R9F = os.path.join(C, "test", "r9700", "evidence")


def c4_log(path, rates, tag):
    """a c4_steady.py log (devlab_perf.sh appends one line per timed run, then the session end)"""
    with open(path, "a") as f:
        for r in rates:
            f.write(json.dumps({"streams": 4, "window_s": 8, "agg_tps": r, "time": "2026-12-06T11:00:00Z"}) + "\n")
        f.write(json.dumps({"session_end": tag}) + "\n")


# the files each step of the fill leaves in the job's output (devlab_perf.sh): Loom 140 (the old package 130, undrafted 120), llama.cpp ROCm
# 90 / 95 drafted, Vulkan 70 / 72,
# Gufo 100 / 120 drafted
STEP_FILES = {
    "c4:staging": lambda d: c4_log(f"{d}/c4_staging.txt", [139.0, 140.0, 141.0], "staging"),
    "c4:fun": lambda d: c4_log(f"{d}/c4_fun.txt", [129.0, 130.0, 131.0], "fun"),
    "c4:stagingnd": lambda d: c4_log(f"{d}/c4_stagingnd.txt", [119.0, 120.0, 121.0], "stagingnd"),
    "gufoc4": lambda d: c4_log(f"{d}/c4_gufo.txt", [99.0, 100.0, 101.0], "gufo"),
    "gufoc4d": lambda d: c4_log(f"{d}/c4_gufo_drafted.txt", [119.0, 120.0, 121.0], "gufo"),
    "llamac4@rocm.nodraft": lambda d: c4_log(f"{d}/c4_llamacpp-rocm.nodraft_n3.txt", [89.0, 90.0, 91.0], "llamacpp-rocm.nodraft-n3"),
    "llamac4@rocm": lambda d: c4_log(f"{d}/c4_llamacpp-rocm_n3.txt", [94.0, 95.0, 96.0], "llamacpp-rocm-n3"),
    "llamac4@vulkan.perslot.nodraft": lambda d: c4_log(f"{d}/c4_llamacpp-vulkan.perslot.nodraft_n3.txt", [69.0, 70.0, 71.0], "v"),
    "llamac4@vulkan": lambda d: c4_log(f"{d}/c4_llamacpp-vulkan_n3.txt", [71.0, 72.0, 73.0], "v"),
    "longout:staging": lambda d: None,
}


def loom_rows(d):
    """perf_staging.jsonl: Loom's 1-stream rows of the new package (the fixture's, measured on the job's day)"""
    if not os.path.exists(f"{d}/perf_staging.jsonl"):
        rows = open(os.path.join(F, "evidence", "loom.jsonl"), encoding="utf-8").read()
        open(f"{d}/perf_staging.jsonl", "w", encoding="utf-8").write(re.sub(r'"time": "\d{4}-\d\d-\d\d', '"time": "2026-12-06', rows))


STEP_FILES.update({"perf:staging:1": loom_rows, "perf:staging:1:long": loom_rows})   # the old package's and text-match steps leave nothing used


def tool(*args, cwd=None):
    r = subprocess.run([sys.executable, "-I", *map(str, args)], cwd=cwd, capture_output=True, text=True)
    if r.returncode:
        raise AssertionError(" ".join(map(str, args))[:200] + "\n" + r.stderr[-1500:])


class StaleLoadFill(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        os.environ.setdefault("LOOM_CARD_UPSTREAM", "none")
        os.environ.setdefault("LOOM_DEVICE_RESULTS", "none")

    def fill_job(self, missing):
        """the card's Strix fill: every row stored except MISSING (evidence_fill.py classes)"""
        have = os.path.join(self.tmp, "have.json")
        rows = ["func", "ktest", "gates:dev", "perf", "perf_long", "c4", "llama_rocm:b1397", "llama_vulkan:b12211", "llama_rocm_c4:b1397",
                "llama_vulkan_c4:b12211", "gufoperf:0.40.0 (37f2000)", "gufo_c4:0.40.0 (37f2000)"]
        json.dump({QWEN4: {DEV: {"have": [r for r in rows if r.split(":")[0] not in missing], "add": []}}}, open(have, "w"))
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
            STEP_FILES.get(s, lambda d: None)(d)
        open(f"{d}/programs_sha256.txt", "w").write(regen.card_lib.programs_sha256(os.path.join(F, "pkg")) + "\n")
        open(f"{d}/llamacpp_release-vulkan.perslot.nodraft.sha256", "w").write("ab" * 32 + "\n")
        open(f"{d}/gufo_args_off.txt", "w").write("--model /hf/hub/m-00001-of-00002.gguf --speculative off --sessions 4\n")
        open(f"{d}/gufo_args_c4on.txt", "w").write("--model /hf/hub/m-00001-of-00002.gguf --speculative mtp --sessions 4\n")
        return d

    def ingest(self, d, card, mode="ab", slug=QWEN4, dev=DEV, ev=os.path.join(F, "evidence"), render=True):
        st = types.SimpleNamespace(d={"mode": mode, "opts": {"new_org": "loom-fun-staging"}})
        e = {"dir": d, "device": dev, "slug": slug, "card_revision": f"loom-fun-staging/{slug}@" + "c" * 40, "run": RUN,
             "job_url": f"https://github.com/loom-fun/loom-skills/actions/runs/{RUN}/job/1", "completed": "2026-12-06T12:00:00Z"}
        W = os.path.join(self.tmp, "W")
        os.makedirs(W)
        calls = []

        def run_tool(args, cwd):
            calls.append([str(a) for a in args])
            name = os.path.basename(str(args[0]))
            if name == "pull_devlab.py":   # the runner's identity (offline: the fixture's)
                shutil.copy(f"{ev}/device.json", os.path.join(cwd, "dev.json"))
                shutil.copy(f"{ev}/hrx_loom.json", os.path.join(cwd, "hrx.json"))
            elif name == "make_info.py" and args[1] == "roofline":   # needs the GGUF: the fixture's roofline evidence
                shutil.copy(f"{ev}/roofline.json", os.path.join(cwd, "ev_roof.json"))
            else:
                tool(*args, cwd=cwd)
        with mock.patch.object(regen, "hf_snapshot", lambda repo, rev, out: shutil.copytree(card, out)), \
                mock.patch.object(regen, "hf_head", lambda r: "h" * 40), mock.patch.object(regen, "run_tool", run_tool):
            out, _, _ = regen.ingest_full(st, "job", e, W)
        if render:
            tool(f"{C}/render_card.py", out)
        return out, calls

    def filled(self, missing, steps):
        j = self.fill_job(missing)
        self.assertEqual(j["steps"], steps)   # only the stale or missing loads (rule 17)
        out, calls = self.ingest(self.job_dir(j["steps"]), self.published_card())
        info = json.load(open(os.path.join(out, "info.json"), encoding="utf-8"))
        readme = open(os.path.join(out, "README.md"), encoding="utf-8").read()
        perf = [c for c in calls if os.path.basename(c[0]) == "make_info.py" and c[1] == "perf"]
        return info, info["devices"][DEV]["performance"], readme, perf, calls

    def src(self, info, sid):
        s = info["sources"][sid]
        return s["run"]

    def test_gufo_only_fill_merges_gufo_alone(self):
        info, p, readme, perf, calls = self.filled({"gufo_c4"}, ["gufoc4", "gufoc4d"])
        self.assertEqual(len(perf), 1)
        self.assertEqual(perf[0][perf[0].index("--backend") + 1], "gufo")
        self.assertIn("--merge-rows", perf[0])
        self.assertFalse([c for c in calls if c[1:2] == ["roofline"]])   # no Loom row measured: the card's roofline stays
        m = p["baselines"]["gufo"]["session"]["metrics"]
        self.assertEqual((m["streams4"]["baseline"], m["streams4"]["baseline_drafting"]), (120.0, "drafted"))   # its faster load (rule 4)
        self.assertEqual(self.src(info, m["streams4"]["baseline_from"]["source"]), RUN)
        self.assertNotIn("baseline_from", m["decode"])   # its 1-stream rows stay
        rocm = p["sessions"][-1]
        self.assertEqual((self.src(info, rocm["source"]), "baseline_from" in rocm["metrics"]["streams4"]), ("5001", False))   # Loom and ROCm stay
        self.assertNotIn("baseline_from", p["baselines"]["vulkan"]["session"]["metrics"]["streams4"])
        engine = [x for x in p["baselines"]["gufo"]["baseline"]["differs"] if x.startswith("engine:")]   # the entry's line replaced the stored one
        self.assertEqual(engine, [x for x in regen.gufo_pin(QWEN4, DEV)["differs"] if x.startswith("engine:")])
        line = next(x for x in readme.split("\n") if x.startswith("- Gufo (UD-Q4_K_XL): "))   # the card names both jobs
        self.assertRegex(line, r"measured 2026-11-20; source: DevLab Dispatch run 5003; streams4 measured 2026-12-06; source: "
                               rf"\[DevLab Dispatch run {RUN}\]")

    def test_llama_rocm_fill_replaces_the_rows_baseline(self):
        info, p, readme, perf, _ = self.filled({"llama_rocm_c4"}, ["llamac4@rocm.nodraft", "llamac4@rocm"])
        self.assertEqual(len(perf), 1)
        self.assertIn("--merge-rows", perf[0])
        self.assertNotIn("--backend", perf[0])
        self.assertEqual(perf[0][perf[0].index("--baseline-version") + 1], "llamacpp-rocm/b1397")   # the card's own build
        self.assertEqual(len(p["sessions"]), 1)   # no new session: the row the card shows gets the baseline
        m = p["sessions"][0]["metrics"]["streams4"]
        self.assertEqual((m["baseline"], m["baseline_drafting"], m["loom"]), (95.0, "drafted", 134.2))
        self.assertEqual(self.src(info, m["baseline_from"]["source"]), RUN)
        self.assertNotIn("baseline_from", p["sessions"][0]["metrics"]["decode"])
        self.assertRegex(readme, rf"\n- llama\.cpp measured on 2026-12-06 \(\[DevLab Dispatch run {RUN}\].*\), Loom on 2026-11-20 "
                                 r"\(DevLab Dispatch run 5001\): same runner type, different jobs \(llama\.cpp re-measured in a later job, except ")   # the reuse note names both jobs

    def test_loom_fill_reuses_the_baselines(self):
        info, p, readme, perf, _ = self.filled({"c4"}, ["c4:fun", "c4:staging", "c4:staging", "c4:fun", "c4:stagingnd"])   # an A/B: old and new package
        self.assertEqual(len(perf), 1)
        self.assertIn("--baseline-from-info", perf[0])
        self.assertEqual(perf[0][perf[0].index("--metrics") + 1], "streams4")
        m = p["sessions"][-1]["metrics"]["streams4"]
        self.assertEqual((self.src(info, p["sessions"][-1]["source"]), m["loom"]), (RUN, 140.0))
        self.assertEqual(self.src(info, m["baseline_from"]["source"]), "5001")
        self.assertRegex(readme, rf"\n- llama\.cpp measured on 2026-11-20 \(DevLab Dispatch run 5001\), Loom on 2026-12-06 \(\[DevLab Dispatch run {RUN}\]")

    PACKAGE = ["perf:fun:1", "perf:staging:1", "perf:staging:1", "perf:fun:1", "perf:fun:1", "perf:staging:1", "perf:staging:1:long",
               "perf:fun:1:long", "perf:fun:1:long", "perf:staging:1:long", "perf:staging:1:long", "perf:fun:1:long", "c4:fun", "c4:staging",
               "c4:staging", "c4:fun", "c4:stagingnd", "textmatch:fun", "textmatch:staging"]   # an A/B of Loom's rows: old and new package

    def test_package_change_keeps_loom_rows_and_reuses_the_baselines(self):
        info, p, readme, perf, _ = self.filled({"perf", "perf_long", "c4"}, self.PACKAGE)
        self.assertEqual(len(perf), 1)
        self.assertIn("--loom-jsonl", perf[0])   # Loom's new 1-stream rows are ingested, not dropped
        self.assertIn("--baseline-from-info", perf[0])
        self.assertNotIn("--metrics", perf[0])
        new = p["sessions"][-1]
        self.assertEqual(self.src(info, new["source"]), RUN)
        for k in ("decode", "streams4"):
            self.assertIsNotNone(new["metrics"][k]["loom"])
            self.assertEqual(self.src(info, new["metrics"][k]["baseline_from"]["source"]), "5001")
        self.assertRegex(readme, rf"\n- llama\.cpp measured on 2026-11-20 \(DevLab Dispatch run 5001\), Loom on 2026-12-06 \(\[DevLab Dispatch run {RUN}\]")

    def test_package_change_with_llama_4_streams(self):
        info, p, readme, perf, calls = self.filled({"perf", "perf_long", "c4", "llama_rocm_c4"},
                                                   self.PACKAGE + ["llamac4@rocm.nodraft", "llamac4@rocm"])
        roof = next(c for c in calls if c[1:2] == ["roofline"])   # both Loom sessions: the drafted 4-stream ceiling needs the streams4 one
        self.assertEqual(roof[roof.index("--evidence") + 1:roof.index("-o")], ["ev_perf.json", "ev_perf_c4.json"])
        self.assertEqual(len(perf), 2)
        rows, c4 = perf
        self.assertIn("--loom-jsonl", rows)
        self.assertIn("--baseline-from-info", rows)
        self.assertNotIn("--c4-loom", rows)   # Loom's 4 streams go with llama.cpp's, measured in this job
        self.assertNotIn("--metrics", rows)
        self.assertEqual(c4[c4.index("--metrics") + 1], "streams4")
        self.assertIn("--c4-loom", c4)
        self.assertIn("--c4-llama", c4)
        self.assertNotIn("--loom-jsonl", c4)
        s4 = p["sessions"][-1]
        self.assertEqual((self.src(info, s4["source"]), list(s4["metrics"])), (RUN, ["streams4"]))
        self.assertEqual((s4["metrics"]["streams4"]["loom"], s4["metrics"]["streams4"]["baseline"]), (140.0, 95.0))
        self.assertNotIn("baseline_from", s4["metrics"]["streams4"])   # both engines in this job
        rows1 = p["sessions"][-2]
        self.assertEqual(self.src(info, rows1["source"]), RUN)
        self.assertEqual(self.src(info, rows1["metrics"]["decode"]["baseline_from"]["source"]), "5001")
        self.assertNotIn("streams4", rows1["metrics"])

    def safetensors_card(self):
        """a safetensors card on the R9700 (modelled on ST_SLUG): its baseline engine is vLLM ROCm (methodology rule 15), run 5001"""
        pkg = os.path.join(self.tmp, "st_card")
        shutil.copytree(os.path.join(F, "pkg"), pkg)
        tool(f"{C}/make_info.py", "perf", "--loom-jsonl", f"{R9F}/loom.jsonl", "--llama-jsonl", f"{R9F}/llama.jsonl", "--c4-loom", f"{R9F}/c4_loom_runs.txt",
             "--c4-llama", f"{R9F}/c4_llama_runs.txt", "--baseline-name", "vLLM", "--baseline-version", "vllm/0.11.0", "--baseline-args", "--max-model-len 32768",
             "--device", f"{R9F}/device.json", "--hrx-loom", f"{R9F}/hrx_loom.json", "--package", f"{F}/pkg", "--gpu", R9, "--source-kind", "devlab",
             "--date", "2026-11-20", "--run", "5001", "-o", f"{self.tmp}/st_perf.json")
        tool(f"{C}/make_info.py", "build", pkg, "--repo", f"loom-fun-staging/{ST_SLUG}", "--gpus", R9, "--memory-bytes", "30000000000",
             "--evidence", f"{self.tmp}/st_perf.json", f"{R9F}/roofline.json", "-o", f"{pkg}/info.json")
        return pkg

    def st_job(self, failed=False):
        have = os.path.join(self.tmp, "have.json")   # the package changed: Loom's rows re-measured; vLLM's stored rows are current (rule 17)
        json.dump({ST_SLUG: {R9: {"have": ["func", "ktest", "gates:dev", "vllm:0.11.0"], "add": []}}}, open(have, "w"))
        j = json.loads(run_script("device_jobs.py", ["--device", R9, "--preset", "fill", "--have", have, ST_SLUG]))["jobs"][0]
        self.assertFalse([x for x in j["steps"] if x.startswith("vllm")])
        self.assertIn("perf:card:1", j["steps"])
        d = os.path.join(self.tmp, "job")
        os.makedirs(d)
        open(f"{d}/perf_card.jsonl", "w", encoding="utf-8").write(
            re.sub(r'"time": "\d{4}-\d\d-\d\d', '"time": "2026-12-06', open(f"{R9F}/loom.jsonl", encoding="utf-8").read()))
        c4_log(f"{d}/c4_card.txt", [139.0, 140.0, 141.0], "card")
        open(f"{d}/programs_sha256.txt", "w").write(regen.card_lib.programs_sha256(os.path.join(F, "pkg")) + "\n")
        if failed:   # devlab_perf.sh: the vLLM server did not start
            open(f"{d}/vllm_error.txt", "w").write("vLLM server exited: out of memory\n")
        return d

    def test_safetensors_package_change_keeps_the_vllm_rows(self):
        # (not rendered: the device's fit table names the real card's served context, which the fixture package does not have)
        out, calls = self.ingest(self.st_job(), self.safetensors_card(), mode="card", slug=ST_SLUG, dev=R9, ev=R9F, render=False)
        perf = [c for c in calls if os.path.basename(c[0]) == "make_info.py" and c[1] == "perf"]
        self.assertEqual(len(perf), 1)
        self.assertIn("--loom-jsonl", perf[0])
        self.assertIn("--baseline-from-info", perf[0])
        self.assertNotIn("--differs", perf[0])
        info = json.load(open(os.path.join(out, "info.json"), encoding="utf-8"))
        p = info["devices"][R9]["performance"]
        self.assertEqual((p["baseline"]["name"], p["baseline"]["version"]), ("vLLM", "vllm/0.11.0"))   # the stored column stays
        new = p["sessions"][-1]
        self.assertEqual(info["sources"][new["source"]]["run"], RUN)
        for k in ("decode", "streams4"):
            self.assertIsNotNone(new["metrics"][k]["baseline"])
            self.assertEqual(info["sources"][new["metrics"][k]["baseline_from"]["source"]]["run"], "5001")
        self.assertFalse([x for x in p["baseline"].get("differs") or [] if "not measured" in x or "failed" in x])
        old = p["sessions"][0]
        self.assertEqual((info["sources"][old["source"]]["run"], old["metrics"]["decode"]["baseline"] is not None), ("5001", True))

    def test_safetensors_failed_vllm_step_says_so(self):   # the job's vLLM step ran and failed: the full route states why, as on main
        _, calls = self.ingest(self.st_job(failed=True), self.safetensors_card(), mode="card", slug=ST_SLUG, dev=R9, ev=R9F, render=False)
        perf = next(c for c in calls if os.path.basename(c[0]) == "make_info.py" and c[1] == "perf")
        self.assertNotIn("--baseline-from-info", perf)
        self.assertIn("the job's vLLM step failed: vLLM server exited: out of memory", perf[perf.index("--differs") + 1])

    def test_a_4_stream_fill_makes_the_table(self):   # not the A/B's within-the-band line (ingest_strix)
        d = self.job_dir(["gufoc4", "gufoc4d"])
        self.assertTrue(regen.full_ingest("ab", d))
        c4_log(f"{d}/c4_staging.txt", [1.0], "staging")
        open(f"{d}/perf_staging.jsonl", "w").write("{}\n")   # an A/B's 1-stream rows
        self.assertFalse(regen.full_ingest("ab", d))

    def test_a_job_without_rows_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, "nothing to ingest"):
            self.ingest(self.job_dir(["longout:staging"]), self.published_card())

    def test_the_reuse_note_orders_jobs_by_run(self):   # a same-day fill, and rows reused one way and the other
        dl = lambda run: {"kind": "devlab", "run": run}
        self.assertTrue(render_card.later_job(dl("6001"), "2026-11-20", dl("5001"), "2026-11-20"))
        self.assertFalse(render_card.later_job(dl("5001"), "2026-11-20", dl("6001"), "2026-11-20"))
        cross = {"llama": [("2026-11-20", dl("5001")), ("2026-11-20", dl("6001"))], "loom": [("2026-11-20", dl("5001")), ("2026-11-20", dl("6002"))],
                 "reused": ["decode", "streams4"], "later": ["streams4"], "same_job": []}
        self.assertIn("(llama.cpp re-measured in a later job for streams4, not re-measured for this package for the other rows).",
                      render_card.baseline_reuse_note({"name": "llama.cpp"}, cross))

    def test_differs_replace_one_line_of_the_engine(self):
        stored = ["model: a", "engine: old", "engine: second note"]
        self.assertEqual(make_info.merged_differs(stored, ["engine: new", "drafting: x"]),
                         ["model: a", "engine: new", "engine: second note", "drafting: x"])


if __name__ == "__main__":
    unittest.main()
