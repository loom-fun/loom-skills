"""job_presets.py + ab_jobs.py / device_jobs.py --preset: iterate (no gates, smoke for func), final (func + ktest + gates once, new variant only),
full (the default, unchanged), profile on R9700 final jobs; the R9700 runner count comes from device.json."""
import json
import os
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPTS = os.path.join(ROOT, ".github", "scripts")
sys.path.insert(0, SCRIPTS)
import job_presets  # noqa: E402
from test_ab_jobs import run_script  # noqa: E402

SLUG = "amd-Qwen3.8-27B-Quark-AWQ-MXFP4-loom"
R9 = "radeon-r9700"


def gen(script, *args):
    # Preset tests use the existing synthetic-rate helper, never live metadata.
    return json.loads(run_script(script, ["--device", R9, *args]))["jobs"][0]


class Presets(unittest.TestCase):
    FULL = ["func:staging", "ktest:staging", "gates:staging:dev", "perf:fun:1", "perf:staging:1", "c4:stagingnd", "textmatch:fun",
            "llama@rocm.np1:3", "llamac4@rocm.nodraft", "vllm:3", "vllmc4:3"]

    def test_full_is_identity(self):
        self.assertEqual(job_presets.apply("full", self.FULL, "staging"), self.FULL)

    def test_iterate_has_no_gates_no_func_no_baselines(self):
        s = job_presets.apply("iterate", self.FULL, "staging")
        self.assertEqual(s, ["smoke:staging", "ktest:staging", "perf:fun:1", "perf:staging:1", "c4:stagingnd", "textmatch:fun"])

    def test_final_is_func_ktest_gates_once(self):
        self.assertEqual(job_presets.apply("final", self.FULL, "staging", "dev"), ["func:staging", "ktest:staging", "gates:staging:dev"])
        self.assertEqual(job_presets.apply("final", self.FULL, "card", ""), ["func:card", "ktest:card", "gates:card:dev"])

    def test_final_profiles_r9700_only(self):
        self.assertEqual(job_presets.apply("final", self.FULL, "card", "dev", "r9700")[-1], "profile:card")
        self.assertNotIn("profile:card", job_presets.apply("final", self.FULL, "card", "dev", "strix"))
        self.assertNotIn("profile:staging", job_presets.apply("iterate", self.FULL, "staging", "dev", "r9700"))

    def test_kl_runs_whenever_the_gates_do(self):
        kl = {"base": "fun", "short": True}
        want = ["func:staging", "ktest:staging", "kl:fun:decode", "kl:fun:prefill", "kl:fun:short", "kl:staging:decode",
                "kl:staging:prefill", "kl:staging:short", "klverdict:staging:fun", "gates:staging:dev"]
        self.assertEqual(job_presets.apply("final", self.FULL, "staging", "dev", kl=kl), want)
        full = job_presets.apply("full", self.FULL, "staging", kl=kl)
        self.assertEqual(job_presets.apply("fill", full, "staging", "dev", kl=kl)[:len(want)], want)   # never twice
        self.assertFalse(any(x.startswith("kl") for x in job_presets.apply("iterate", self.FULL, "staging", kl=kl)))
        self.assertEqual(job_presets.apply("final", self.FULL, "staging", "dev", kl=None), ["func:staging", "ktest:staging", "gates:staging:dev"])

    def test_unknown_preset(self):
        with self.assertRaises(ValueError):
            job_presets.apply("fast", [], "x")

    def test_generators(self):
        it = gen("ab_jobs.py", "--preset", "iterate", "--old-org", "loom-fun-staging", SLUG)
        self.assertFalse([s for s in it["steps"] if s.startswith(("gates", "func"))])
        self.assertIn("smoke:staging", it["steps"])
        fin = gen("ab_jobs.py", "--preset", "final", "--old-org", "loom-fun-staging", SLUG)
        self.assertEqual(fin["steps"], ["func:staging", "ktest:staging", "gates:staging:dev", "profile:staging"])
        self.assertEqual([v["name"] for v in fin["variants"]], ["staging"])   # the unchanged base is not built, let alone gated
        full = gen("ab_jobs.py", "--old-org", "loom-fun-staging", "--gates", "dev", SLUG)
        self.assertIn("func:staging", full["steps"])
        self.assertIn("gates:staging:dev", full["steps"])
        c_it = gen("device_jobs.py", "--preset", "iterate", SLUG)
        self.assertEqual([s.split(":")[0] for s in c_it["steps"]][:2], ["smoke", "ktest"])
        self.assertFalse([s for s in c_it["steps"] if s.startswith(("gates", "func", "vllm", "llama"))])
        c_fin = gen("device_jobs.py", "--preset", "final", SLUG)
        self.assertEqual(c_fin["steps"], ["func:card", "ktest:card", "gates:card:dev", "profile:card"])
        self.assertEqual([v["name"] for v in c_fin["variants"]], ["card"])

    def test_fill_drops_what_the_card_has(self):
        full = self.FULL + ["perf:staging:1:long", "llama@vulkan.np1:3"]
        self.assertEqual(job_presets.apply("fill", full, "staging", "dev"),   # nothing covered: final + every row
                         ["func:staging", "ktest:staging", "gates:staging:dev", "perf:fun:1", "perf:staging:1", "c4:stagingnd", "textmatch:fun",
                          "llama@rocm.np1:3", "llamac4@rocm.nodraft", "vllm:3", "vllmc4:3", "perf:staging:1:long", "llama@vulkan.np1:3"])
        have = {"func", "ktest", "gates:quick", "perf", "perf_long", "c4", "llama_rocm", "llama_rocm_c4", "llama_vulkan", "vllm", "profile"}
        self.assertEqual(job_presets.apply("fill", full, "staging", "dev", "r9700", have), [])
        self.assertEqual(job_presets.apply("fill", full, "staging", "dev", "r9700", have, ["longout"]), ["longout:staging"])
        self.assertEqual(job_presets.apply("fill", full, "staging", "full", "r9700", have - {"llama_vulkan"}),   # quick gates do not cover full
                         ["gates:staging:full", "llama@vulkan.np1:3"])
        self.assertEqual(job_presets.have_for({"have": ["llama_rocm:b1397", "gates:dev"], "add": ["longout"]}),
                         ({"llama_rocm", "gates:dev"}, ["longout"]))
        self.assertEqual(job_presets.apply("fill", full, "staging", "dev", "r9700", have - {"llama_rocm_c4"}),   # 4 streams both ways (rule 4)
                         ["llamac4@rocm.nodraft"])
        self.assertEqual(job_presets.have_for({"have": ["llama_rocm_c4:b1397"]}), ({"llama_rocm_c4"}, []))

    def test_fill_generators(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        have = os.path.join(d, "have.json")
        json.dump({SLUG: {R9: {"have": ["func", "ktest", "gates:dev", "perf", "perf_long", "vllm"], "add": ["longout"]}}}, open(have, "w"))
        c = gen("device_jobs.py", "--preset", "fill", "--have", have, SLUG)
        self.assertEqual(c["steps"], ["profile:card", "c4:card", "c4:nodraft", "longout:card"])   # 4 streams as shipped, then undrafted (diagnostic)
        self.assertEqual([v["name"] for v in c["variants"]], ["card", "nodraft"])
        ab = gen("ab_jobs.py", "--preset", "fill", "--have", have, "--old-org", "loom-fun-staging", SLUG)
        self.assertEqual(ab["steps"], ["profile:staging", "c4:fun", "c4:staging", "c4:staging", "c4:fun", "c4:stagingnd", "longout:staging"])

    def test_build_carries_the_device_preset(self):
        c = gen("device_jobs.py", "--build", SLUG)   # the built variant gets the preset make_info.py build --fit writes
        v = {x["name"]: x for x in c["variants"]}
        self.assertTrue(c["require_preset_r9700"])
        self.assertIn("r9700_execution", v["card"]["gpu_preset"]["row"])
        self.assertEqual(v["card"]["gpu_preset"], v["nodraft"]["gpu_preset"])

    def test_runner_count_is_the_measured_one(self):
        d = json.load(open(os.path.join(ROOT, "skills", "loom-kb", "device", "rdna4", "radeon-r9700", "device.json")))
        self.assertEqual(d["runner"]["concurrent_runners"], 8)
        self.assertNotIn("about 3 concurrent runners", open(os.path.join(ROOT, "skills", "loom-fleet", "reference", "campaign.md")).read())


if __name__ == "__main__":
    unittest.main()
