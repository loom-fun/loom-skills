"""baseline_cache.py: hit / miss / refresh / key mismatch of the baseline perf cache, and the committed store's invariants."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "skills", "loom-benchmark", "scripts"))
import baseline_cache as bc  # noqa: E402

SESSION = '{"label": "gufo", "decode_tps": %s}\n{"session_end": "gufo"}\n'


def key(**kw):
    base = dict(engine="gufo", build="img@sha256:aa", model="o/r@rev/f.gguf", device="strix", workload="gufoperf:1", config="thinking=off", sampling="greedy")
    return bc.make_key(**{**base, **kw})


class Cache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store, self.job, self.job2 = (os.path.join(self.tmp.name, n) for n in ("store", "job", "job2"))
        for d in (self.store, self.job, self.job2):
            os.makedirs(d)

    def tearDown(self):
        self.tmp.cleanup()

    def record(self, k, tps=(80,), **kw):
        for v in tps:
            bc.put(k, self.job, "perf_gufo.jsonl", SESSION % v, "111", "runnerA", "2026-12-06", **kw)
        bc.merge([self.job], self.store)

    def test_miss_measure_then_hit(self):
        k = key()
        self.assertFalse(bc.get(k, self.job2, self.store))   # miss: the job measures
        self.record(k, tps=(80, 81, 82))
        self.assertTrue(bc.get(k, self.job2, self.store))     # hit: rows restored, no engine
        rows = open(os.path.join(self.job2, "perf_gufo.jsonl")).read()
        self.assertEqual(rows.count("session_end"), 3)
        hit = json.load(open(os.path.join(self.job2, bc.HITS)))[0]
        self.assertEqual((hit["run_id"], hit["runner"], hit["date"], hit["repeats"]), ("111", "runnerA", "2026-12-06", 3))

    def test_a_step_listed_three_times_restores_once(self):
        k = key()
        self.record(k, tps=(80, 81, 82))
        for _ in range(3):
            self.assertTrue(bc.get(k, self.job2, self.store))
        self.assertEqual(open(os.path.join(self.job2, "perf_gufo.jsonl")).read().count("session_end"), 3)
        self.assertEqual(len(json.load(open(os.path.join(self.job2, bc.HITS)))), 1)

    def test_refresh_replaces_the_entry(self):
        k = key()
        self.record(k, tps=(80,))
        os.remove(bc.entry_path(k, os.path.join(self.job, bc.NEW)))   # a new job measures again (BASELINE_REFRESH=1) into its own artifact
        bc.put(k, self.job2, "perf_gufo.jsonl", SESSION % 99, "222", "runnerB", "2026-12-07")
        bc.merge([self.job2], self.store)
        e = bc.lookup(k, self.store)
        self.assertEqual(e["provenance"]["run_id"], "222")
        self.assertIn("99", e["rows"]["perf_gufo.jsonl"])
        self.assertNotIn('"decode_tps": 80', e["rows"]["perf_gufo.jsonl"])

    def test_every_key_field_is_part_of_the_key(self):
        self.record(key())
        for field, other in (("build", "img@sha256:bb"), ("model", "o/r@rev2/f.gguf"), ("device", "r9700"), ("workload", "gufoperf:1:long"),
                             ("config", "thinking=on"), ("sampling", "t1_p0.95_k20"), ("engine", "llama.cpp-rocm")):
            self.assertIsNone(bc.lookup(key(**{field: other}), self.store), field)
            self.assertFalse(bc.get(key(**{field: other}), self.job2, self.store), field)
        self.assertIsNotNone(bc.lookup(key(), self.store))

    def test_a_different_build_is_a_miss_but_keeps_the_old_entry(self):
        self.record(key(build="b1397"))
        self.assertFalse(bc.get(key(build="b1400"), self.job2, self.store))
        bc.put(key(build="b1400"), self.job, "perf_gufo.jsonl", SESSION % 90, "333", "runnerA", "2026-12-08")
        bc.merge([self.job], self.store)
        self.assertEqual(bc.lookup(key(build="b1397"), self.store)["provenance"]["run_id"], "111")
        self.assertEqual(bc.lookup(key(build="b1400"), self.store)["provenance"]["run_id"], "333")

    def test_unidentified_build_or_model_is_never_cached(self):
        for field in ("build", "model"):
            for v in ("", "-"):
                with self.assertRaises(ValueError):
                    key(**{field: v})

    def test_whole_files_replace_and_rows_accumulate(self):
        k = key()
        bc.put(k, self.job, "gufo_args_on.txt", "a\n", "1", "r", "2026-12-06", replace=True)
        bc.put(k, self.job, "gufo_args_on.txt", "b\n", "1", "r", "2026-12-06", replace=True)
        bc.put(k, self.job, "perf_gufo.jsonl", SESSION % 1, "1", "r", "2026-12-06")
        bc.put(k, self.job, "perf_gufo.jsonl", SESSION % 2, "1", "r", "2026-12-06")
        e = bc._load(bc.entry_path(k, os.path.join(self.job, bc.NEW)))
        self.assertEqual(e["rows"]["gufo_args_on.txt"], "b\n")
        self.assertEqual(e["provenance"]["repeats"], 2)

    def test_cli_exit_codes(self):
        cli = [sys.executable, "-I", os.path.join(ROOT, "skills", "loom-benchmark", "scripts", "baseline_cache.py")]
        args = ["--engine", "gufo", "--build", "x@sha256:1", "--model", "o/r@v/f", "--device", "strix", "--workload", "gufoc4", "--store", self.store]
        run = lambda *a: subprocess.run(cli + list(a), capture_output=True, text=True)  # noqa: E731
        self.assertEqual(run("get", *args, "--into", self.job2).returncode, 1)
        rows = os.path.join(self.tmp.name, "rows.txt")
        open(rows, "w").write('{"agg_tps": 1}\n{"session_end": "gufo"}\n')
        self.assertEqual(run("put", *args, "--out", self.job, "--file", "c4_gufo.txt", "--rows", rows, "--run-id", "9", "--runner", "r").returncode, 0)
        self.assertEqual(run("merge", self.job, "--store", self.store).returncode, 0)
        r = run("get", *args, "--into", self.job2)
        self.assertEqual(r.returncode, 0)
        self.assertIn("run 9", r.stdout)
        self.assertEqual(run("get", *args[:2], "-", *args[3:], "--into", self.job2).returncode, 2)   # build "-": not identified

    def test_harness_wires_every_baseline_step(self):
        sh = open(os.path.join(ROOT, ".github", "scripts", "devlab_perf.sh")).read()
        for step in ("llama)", "llamac4)", "gufoperf)", "gufoc4)", "gufoc4d)"):
            body = sh.split("    " + step, 1)[1][:600]
            self.assertIn("bc_try", body, step)
        self.assertIn("BASELINE_REFRESH", sh)


class Hard(unittest.TestCase):
    """An empty or corrupt entry is a hard failure (exit 3, the step is an ERROR), never a miss that measures over it."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store, self.job, self.out = (os.path.join(self.tmp.name, n) for n in ("store", "job", "out"))
        for d in (self.store, self.job, self.out):
            os.makedirs(d)
        self.k = key()
        bc.put(self.k, self.job, "perf_gufo.jsonl", SESSION % 80, "1", "r", "2026-12-06")
        bc.merge([self.job], self.store)
        self.path = bc.entry_path(self.k, self.store)

    def tearDown(self):
        self.tmp.cleanup()

    def edit(self, fn):
        e = bc._load(self.path)
        fn(e)
        json.dump(e, open(self.path, "w"))

    def test_valid_entry_is_a_hit(self):
        self.assertTrue(bc.get(self.k, self.out, self.store))

    def test_every_corruption_raises(self):
        cases = {"empty rows": lambda e: e.update(rows={}), "empty row file": lambda e: e["rows"].update({"perf_gufo.jsonl": " \n"}),
                 "zero repeats": lambda e: e["provenance"].update(repeats=0), "repeats not the sessions": lambda e: e["provenance"].update(repeats=5),
                 "row file missing (only an arguments file)": lambda e: e.update(rows={"gufo_args_on.txt": "x\n"}),
                 "no provenance": lambda e: e.pop("provenance")}
        for name, fn in cases.items():
            self.setUp()
            self.edit(fn)
            with self.assertRaises(bc.CorruptEntry, msg=name):
                bc.get(self.k, self.out, self.store)
        self.setUp()
        open(self.path, "w").write("{not json")
        with self.assertRaises(bc.CorruptEntry):
            bc.lookup(self.k, self.store)

    def test_cli_codes_and_visible_miss(self):
        cli = [sys.executable, "-I", os.path.join(ROOT, "skills", "loom-benchmark", "scripts", "baseline_cache.py"), "get", "--engine", "gufo",
               "--build", self.k["build"], "--model", self.k["model"], "--device", "strix", "--config", "thinking=off", "--store", self.store, "--into", self.out]
        r = subprocess.run(cli + ["--workload", "gufoperf:1"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        r = subprocess.run(cli + ["--workload", "gufoperf:1:long"], capture_output=True, text=True)
        self.assertEqual((r.returncode, "baseline cache MISS" in r.stdout), (1, True))
        self.edit(lambda e: e["provenance"].update(repeats=0))
        r = subprocess.run(cli + ["--workload", "gufoperf:1"], capture_output=True, text=True)
        self.assertEqual(r.returncode, bc.EXIT_CORRUPT)
        self.assertIn("baseline cache ERROR", r.stderr)

    def test_harness_turns_a_corrupt_entry_into_a_step_error(self):
        sh = open(os.path.join(ROOT, ".github", "scripts", "devlab_perf.sh")).read()
        self.assertIn('3) BCRES="ERROR (baseline cache entry unusable', sh)
        self.assertEqual(sh.count("bc_try && { res[$s]=$BCRES; continue; }"), 5)


def bash_keys(env, job, body):
    """Runs the harness's own bc_* key functions on a job JSON; prints BCOK and the key's build/model/config."""
    sh = open(os.path.join(ROOT, ".github", "scripts", "devlab_perf.sh")).read()
    funcs = "\n".join(sh[sh.index(n + "() {"):].split("\n}\n", 1)[0] + "\n}" for n in ("bc_key", "bc_gufo", "bc_llama"))
    with tempfile.TemporaryDirectory() as d:
        json.dump({"jobs": [job]}, open(os.path.join(d, "e.json"), "w"))
        script = f"""
exp={d}/e.json; job=j; T=python3; B={ROOT}/skills/loom-benchmark/scripts; RUNNER=strix; TH=off; SN=; MODS=; BK=rocm; tag=b1397; vtag=-; lkv=; lvkv=
gguf=x.gguf; safetensors=; card={d}; s=x
q() {{ python3 -c "import json,sys; e=json.load(open('$exp')); j=next(j for j in e['jobs'] if j['name']=='$job'); $1"; }}
llama_spec_raw() {{ echo "$SPEC"; }}
{funcs}
{body}
echo "BCOK=$BCOK ${{BCA[*]:-}}"
"""
        return subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=dict(os.environ, **env)).stdout


@unittest.skipUnless(sys.platform.startswith("linux"), "DevLab shell runs only on Linux")
class KeyGaps(unittest.TestCase):
    SHA = "a" * 40
    LOCK = {"files": [{"origin": "@checkpoint/m.gguf", "sha256": "b" * 64}]}

    def llama(self, spec, env=None, vk=None):
        with tempfile.TemporaryDirectory() as d:
            json.dump(self.LOCK, open(os.path.join(d, "model.json.lock"), "w"))
            job = {"name": "j", "card": "o/r", **({"vulkan_kv": vk} if vk else {})}
            return bash_keys({"SPEC": spec, **(env or {})}, job, f"card={d}; bc_llama ''")

    def test_llama_key_includes_extra_args_and_job_kv(self):
        a = self.llama("-ngl 99", {"LLAMACPP_EXTRA_ARGS": "--skip-chat-parsing"})
        b = self.llama("-ngl 99", {})
        self.assertIn("BCOK=1", a)
        self.assertIn("extra=--skip-chat-parsing", a)
        self.assertNotEqual(a, b)
        self.assertIn("kv=//per-slot", self.llama("-ngl 99", vk="per-slot"))   # the job's vulkan_kv, whatever a step set the global to

    def test_unpinned_hf_drafter_is_not_cacheable(self):
        self.assertIn("BCOK=0", self.llama("--spec-draft-model {hf:o/r/f.gguf}"))
        self.assertIn("BCOK=0", self.llama("--spec-draft-model {hf:o/r@main/f.gguf#" + "c" * 64 + "}"))
        self.assertIn("BCOK=1", self.llama("--spec-draft-model {hf:o/r@" + self.SHA + "/f.gguf#" + "c" * 64 + "}"))

    def gufo(self, **kw):
        g = {"image": "i@sha256:" + "d" * 64, "model": f"o/r@{self.SHA}/f.gguf", "draft": f"o/r@{self.SHA}/f.gguf", "speculative": "mtp", **kw}
        return bash_keys({}, {"name": "j", "gufo": g}, "bc_gufo on")

    def test_gufo_models_need_a_commit_sha(self):
        self.assertIn("BCOK=1", self.gufo())
        self.assertIn("BCOK=0", self.gufo(model="o/r@main/f.gguf"))
        self.assertIn("BCOK=0", self.gufo(model="o/r/f.gguf"))
        self.assertIn("BCOK=0", self.gufo(draft="o/r@main/d.gguf"))
        self.assertIn("BCOK=0", self.gufo(projector="o/r@v1/p.gguf"))
        self.assertIn("BCOK=1", self.gufo(projector=f"o/r@{self.SHA}/p.gguf"))

    def test_vllm_step_leaves_the_vulkan_kv_setting_alone(self):
        sh = open(os.path.join(ROOT, ".github", "scripts", "devlab_perf.sh")).read()
        blk = sh.split("    vllm)   #", 1)[1].split("    vllmc4)   #", 1)[0]
        self.assertNotIn("vkv=", blk.replace("vllmkv=", ""))

    def test_perf_workloads_name_the_prompt_set(self):
        """A perf.py step's key carries the prompt set (rows of another set miss); a 4-stream step's does not; an unreadable set is not cached."""
        from prompt_set import PERF_PROMPT_SET
        key = lambda step, env=None, b=None: bash_keys(env or {}, {"name": "j"}, (f"B={b}; " if b else "") + f"s='{step}'; bc_key llama.cpp-rocm b1 m c")
        self.assertIn(f"--workload llama@rocm.np1:3:long;prompts={PERF_PROMPT_SET} ", key("llama@rocm.np1:3:long"))
        self.assertIn(f"--workload gufoperf:1;prompts={PERF_PROMPT_SET} ", key("gufoperf:1+s"))
        self.assertIn("--workload llamac4@rocm.nodraft ", key("llamac4@rocm.nodraft"))
        slow = lambda step: bash_keys({}, {"name": "j"}, f"p2k=2; s='{step}'; bc_key llama.cpp-rocm b1 m c")   # a slow model's job
        self.assertIn(f"--workload llama@rocm.np1:3;prompts={PERF_PROMPT_SET}-2k2 ", slow("llama@rocm.np1:3"))   # the label its rows log
        self.assertIn(f"--workload gufoperf:1;prompts={PERF_PROMPT_SET} ", bash_keys({}, {"name": "j"}, "p2k=; rrows=3; s='gufoperf:1'; bc_key g b m c"))
        self.assertIn("--workload gufoc4d ", key("gufoc4d"))
        self.assertIn("BCOK=0", key("gufoperf:1", b="/nonexistent"))


class RegenPassesTheHits(unittest.TestCase):
    def test_with_sampled_adds_the_hits_file_of_the_job_dir(self):
        sys.path.insert(0, os.path.join(ROOT, "fleet"))
        import regen
        with tempfile.TemporaryDirectory() as d:
            args = ["perf", "--llama-jsonl", os.path.join(d, "perf_x.jsonl")]
            self.assertNotIn("--baseline-cache-hits", regen.with_sampled(args))
            open(os.path.join(d, "baseline_cache_hits.json"), "w").write("[]")
            out = regen.with_sampled(args)
            self.assertEqual(out[-2:], ["--baseline-cache-hits", os.path.join(d, "baseline_cache_hits.json")])
            self.assertIn("--baseline-cache-hits", regen.with_sampled([*args, "--merge-rows"]))


class Committed(unittest.TestCase):
    def test_store_entries(self):
        n = 0
        for dp, _, fs in os.walk(bc.STORE):
            for f in fs:
                e = bc._load(os.path.join(dp, f))
                n += 1
                self.assertEqual(f, bc.key_id(e["key"]) + ".json")
                self.assertEqual(os.path.basename(dp), e["key"]["engine"])
                for k, v in e["key"].items():
                    self.assertTrue(k == "config" or (v and v != "-"), k)
                pv = e["provenance"]
                self.assertTrue(pv["run_id"] and pv["runner"] and pv["date"][:2] == "20")
                self.assertTrue(e["rows"] and all(e["rows"].values()))
                if any(name.startswith(("perf_", "c4_")) for name in e["rows"]):
                    self.assertEqual(pv["repeats"], bc.repeats(e["rows"]))
                    self.assertGreaterEqual(pv["repeats"], 1)
        self.assertGreater(n, 0)


if __name__ == "__main__":
    unittest.main()
