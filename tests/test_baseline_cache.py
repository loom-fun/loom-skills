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
