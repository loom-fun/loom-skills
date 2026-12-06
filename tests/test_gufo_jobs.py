"""A card whose .github/nightly-models.json entry has a "gufo" block for a GPU gets its Gufo column measured by every full and fill job of
the generators (ab_jobs.py --baselines, device_jobs.py): the job field "gufo" (devlab_perf.sh's keys only) and gufoperf / gufoc4 steps
interleaved with the new variant's rows; iterate and final jobs carry none; a card that already shows Gufo rows is not re-measured."""
import contextlib
import io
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
import ab_jobs  # noqa: E402
import device_jobs  # noqa: E402
import evidence_fill  # noqa: E402
from test_ab_jobs import run_script  # noqa: E402

QWEN4 = "Qwen-Qwen4-35B-A3B-loom"
C4_LLAMA = ["llamac4@rocm.nodraft", "llamac4@rocm", "llamac4@vulkan.perslot.nodraft", "llamac4@vulkan"]   # llama.cpp's 4 streams, both backends and loads
GUFO = {"image": "ghcr.io/o/gufo-runtime@sha256:" + "a" * 64, "model": "o/r@" + "b" * 40 + "/m-00001-of-00002.gguf",
        "draft": "o/r@" + "b" * 40 + "/m-00001-of-00002.gguf", "speculative": "mtp", "projector": "o/r@" + "b" * 40 + "/mmproj.gguf",
        "context": 65536, "version": "0.40.0 (37f2000)", "label": "Gufo (Q4)", "differs": ["model: its own file"]}


def strix(*args):
    return json.loads(run_script("strix_ab_jobs.py", list(args)))["jobs"][0]


class Helpers(unittest.TestCase):
    def test_setup_is_the_job_field_only(self):
        entry = {"gufo": {"strix-halo": GUFO}}
        self.assertEqual(job_presets.gufo_setup(entry, "strix-halo"), {k: GUFO[k] for k in job_presets.GUFO_KEYS})
        self.assertIsNone(job_presets.gufo_setup(entry, "radeon-r9700"))
        self.assertIsNone(job_presets.gufo_setup({}, "strix-halo"))

    def test_interleaved_with_the_new_variant(self):
        full = ["perf:fun:1", "perf:staging:1", "perf:staging:1", "perf:fun:1", "perf:fun:1:long", "perf:staging:1:long",
                "c4:funnd", "c4:stagingnd", "func:staging", "llama@rocm.np1:2"]
        self.assertEqual(job_presets.with_gufo(full, "staging"),
                         ["perf:fun:1", "perf:staging:1", "gufoperf:1", "perf:staging:1", "gufoperf:1", "perf:fun:1", "perf:fun:1:long",
                          "perf:staging:1:long", "gufoperf:1:long", "c4:funnd", "c4:stagingnd", "gufoc4", "gufoc4d", "func:staging", "llama@rocm.np1:2"])
        self.assertEqual(job_presets.with_gufo(["perf:card:1"], "card"), ["perf:card:1", "gufoperf:1", "gufoc4", "gufoc4d"])

    def test_class_and_presets(self):
        for s in ("gufoperf:1", "gufoperf:1:long"):
            self.assertEqual(job_presets.step_class(s), "gufoperf")
        for s in ("gufoc4", "gufoc4:3", "gufoc4d", "gufoc4d:3"):   # Gufo's 4 streams, both loads (methodology rule 4)
            self.assertEqual(job_presets.step_class(s), "gufo_c4")
        self.assertIn("gufo_c4", job_presets.ROW_CLASSES)
        self.assertEqual(job_presets.step_class("gufo:card"), "gufo")   # the conformance check of a Loom package is not a Gufo row
        self.assertIn("gufoperf", job_presets.ROW_CLASSES)
        full = job_presets.with_gufo(["func:card", "ktest:card", "perf:card:1", "c4:nodraft"], "card")
        self.assertEqual(job_presets.apply("iterate", full, "card"), ["smoke:card", "ktest:card", "perf:card:1", "c4:nodraft"])
        self.assertEqual(job_presets.apply("fill", full, "card", have={"func", "ktest", "gates:dev", "perf", "c4"}), ["gufoperf:1", "gufoc4", "gufoc4d"])
        self.assertEqual(job_presets.apply("fill", full, "card", have={"func", "ktest", "gates:dev", "perf", "c4", "gufoperf"}), ["gufoc4", "gufoc4d"])
        self.assertEqual(job_presets.apply("fill", full, "card", have={"func", "ktest", "gates:dev", "perf", "c4", "gufoperf", "gufo_c4"}), [])
        shipped = job_presets.with_gufo(["func:card", "perf:card:1", "c4:card", "c4:nodraft"], "card")   # Gufo-only 4-stream fill:
        self.assertEqual(job_presets.apply("fill", shipped, "card", have={"func", "ktest", "gates:dev", "perf", "c4", "gufoperf"}),
                         ["c4:card", "gufoc4", "gufoc4d"])   # Loom's shipped preset re-runs beside it (the diagnostic c4:nodraft does not)
        rows = {"have": ["gufoperf:0.40.0 (37f2000)"]}
        self.assertEqual(job_presets.have_for(rows, "0.40.0 (37f2000)"), ({"gufoperf"}, []))   # the pinned release: kept
        self.assertEqual(job_presets.have_for(rows, "0.41.0 (1234567)"), (set(), []))   # the pin moved on: re-measured
        self.assertEqual(job_presets.have_for(rows), (set(), []))   # no pin: no Gufo column to keep
        self.assertEqual(job_presets.gufo_version({"gufo": {"strix-halo": GUFO}}, "strix-halo"), "0.40.0 (37f2000)")

    def test_trim_drops_the_field_without_gufo_steps(self):
        job = {"gufo": GUFO, "variants": [{"name": "card"}], "steps": ["gufoperf:1"]}
        job_presets.trim_variants(job)
        self.assertEqual((job["variants"], job["gufo"]), ([], GUFO))   # Gufo alone serves no Loom variant
        job["steps"] = ["func:card"]
        job_presets.trim_variants(job)
        self.assertNotIn("gufo", job)
        job = {"gufo": GUFO, "steps": ["perf:card:1"]}
        self.assertNotIn("gufo", job_presets.drop_unused_gufo(job))


class StrixCard(unittest.TestCase):
    """The Qwen4-35B-A3B card's own entry (Strix Halo): every full and fill Strix job with the baselines measures its Gufo column."""

    def test_entry_pins_image_and_files(self):
        m = next(m for m in json.load(open(os.path.join(ROOT, ".github", "nightly-models.json")))["models"] if m["repo"].endswith("/" + QWEN4))
        g = m["gufo"]["strix-halo"]
        self.assertRegex(g["image"], r"@sha256:[0-9a-f]{64}$")
        for k in ("model", "draft", "projector"):
            self.assertRegex(g[k], r"^[^/@]+/[^/@]+@[0-9a-f]{40}/.+\.gguf$")
        self.assertEqual(g["speculative"], "mtp")
        self.assertRegex(g["version"], r"^\d+\.\d+\.\d+ \([0-9a-f]{7}\)$")
        self.assertTrue(g["label"] and g["differs"])

    def test_every_caveat_passes_the_card_text_check(self):   # make_info.py rejects a caveat the card cannot show (card_lib.CAVEAT_MAX)
        sys.path.insert(0, os.path.join(ROOT, "skills", "loom-benchmark", "scripts", "card"))
        import card_lib
        for m in json.load(open(os.path.join(ROOT, ".github", "nightly-models.json")))["models"]:
            for gpu, g in (m.get("gufo") or {}).items():
                for i, x in enumerate(g.get("differs") or []):
                    self.assertEqual(card_lib.text_errors(f"{m['repo']} {gpu} differs[{i}]", x, card_lib.CAVEAT_MAX), [])

    def test_full_job(self):
        j = strix("--baselines", QWEN4)
        self.assertEqual(set(j["gufo"]), set(job_presets.GUFO_KEYS))
        s = j["steps"]
        self.assertEqual(s.count("gufoperf:1"), s.count("perf:staging:1"))
        self.assertEqual(s.count("gufoperf:1:long"), s.count("perf:staging:1:long"))
        self.assertEqual(s.count("gufoc4"), 1)
        self.assertEqual(s[s.index("gufoc4") + 1], "gufoc4d")   # the drafted load beside it (methodology rule 4)
        for i, x in enumerate(s):
            if x.startswith("gufoperf"):
                self.assertEqual(s[i - 1], "perf:staging:1" + x[len("gufoperf:1"):])

    def test_no_gufo_without_baselines_or_in_iterate_and_final(self):
        for args in ([QWEN4], ["--baselines", "--preset", "iterate", QWEN4], ["--baselines", "--preset", "final", QWEN4]):
            j = strix(*args)
            self.assertNotIn("gufo", j)
            self.assertFalse([x for x in j["steps"] if job_presets.step_class(x) in ("gufoperf", "gufo_c4")])

    def test_other_cards_unchanged(self):
        self.assertNotIn("gufo", strix("--baselines", "ggml-org-Qwen3-4B-loom"))

    def test_fill(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        have = os.path.join(d, "have.json")
        loom = ["func", "ktest", "gates:dev", "perf", "perf_long", "c4", "llama_rocm:b1397", "llama_vulkan:b12211"]
        json.dump({QWEN4: {"strix-halo": {"have": loom, "add": []}}}, open(have, "w"))
        j = strix("--baselines", "--preset", "fill", "--have", have, QWEN4)   # llama.cpp's 4 streams not yet measured both ways (rule 4)
        # Loom's 4 streams (the shipped preset, c4:staging) are re-run with them although stored: every engine of the row from one job
        self.assertEqual(j["steps"], ["gufoperf:1"] * 3 + ["gufoperf:1:long"] * 3 + ["c4:staging"] * 2 + ["gufoc4", "gufoc4d"] + C4_LLAMA)
        self.assertEqual([v["name"] for v in j["variants"]], ["staging"])
        loom += ["llama_rocm_c4:b1397", "llama_vulkan_c4:b12211"]
        json.dump({QWEN4: {"strix-halo": {"have": loom, "add": []}}}, open(have, "w"))
        j = strix("--baselines", "--preset", "fill", "--have", have, QWEN4)
        # Gufo's rows not measured: its 4 streams re-measure the whole 4-stream row (Loom's, llama.cpp's both backends and loads, Gufo's)
        self.assertEqual(j["steps"], ["gufoperf:1"] * 3 + ["gufoperf:1:long"] * 3 + ["c4:staging"] * 2 + ["gufoc4", "gufoc4d"] + C4_LLAMA)
        self.assertIn("gufo", j)
        json.dump({QWEN4: {"strix-halo": {"have": loom + ["gufoperf:0.40.0 (37f2000)"], "add": ["longout"]}}}, open(have, "w"))
        j = strix("--baselines", "--preset", "fill", "--have", have, QWEN4)   # 1-stream rows kept; 4 streams measured one way only: both loads
        # the Gufo-missing 4-stream fill (Qwen4's next one): every engine's 4 streams re-run in the same job, nothing else of Loom's
        self.assertEqual(j["steps"], ["c4:staging"] * 2 + ["gufoc4", "gufoc4d"] + C4_LLAMA + ["longout:staging"])
        self.assertEqual([v["name"] for v in j["variants"]], ["staging"])
        self.assertIn("gufo", j)
        json.dump({QWEN4: {"strix-halo": {"have": loom + ["gufoperf:0.40.0 (37f2000)", "gufo_c4:0.40.0 (37f2000)"], "add": ["longout"]}}},
                  open(have, "w"))
        j = strix("--baselines", "--preset", "fill", "--have", have, QWEN4)   # Gufo rows of the pinned release: kept
        self.assertEqual(j["steps"], ["longout:staging"])
        self.assertNotIn("gufo", j)
        json.dump({QWEN4: {"strix-halo": {"have": loom + ["gufoperf:0.35.0 (0260e11)"], "add": []}}}, open(have, "w"))
        j = strix("--baselines", "--preset", "fill", "--have", have, QWEN4)   # an older release's rows: the column is re-measured
        self.assertEqual(j["steps"], ["gufoperf:1"] * 3 + ["gufoperf:1:long"] * 3 + ["c4:staging"] * 2 + ["gufoc4", "gufoc4d"] + C4_LLAMA)
        self.assertIn("gufo", j)


class LocalBench(unittest.TestCase):
    """A card whose Strix rows come from a local machine ("bench") gets no Gufo step on DevLab, even with a "gufo" block."""

    def test_full_ab_job_has_no_gufo(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        doc = json.load(open(ab_jobs.NIGHTLY))
        for m in doc["models"]:
            if m["repo"].endswith("/" + QWEN4):
                m["bench"] = {"strix-halo": {"where": "local", "machine": "GMKtec EVO-X2", "power_mode": "123w", "notes": "n"}}
        path = os.path.join(d, "nightly.json")
        json.dump(doc, open(path, "w"))
        old = ab_jobs.NIGHTLY
        ab_jobs.NIGHTLY = path
        try:
            j = strix("--baselines", QWEN4)
        finally:
            ab_jobs.NIGHTLY = old
        self.assertFalse([x for x in j["steps"] if x.split(":")[0] in job_presets.GUFO_STEPS])
        self.assertNotIn("gufo", j)
        self.assertIn("perf:staging:1", j["steps"])   # the A/B's Loom rows stay


class DeviceJobs(unittest.TestCase):
    """device_jobs.py: any entry with a "gufo" block for the device gets the steps (here a GGUF card on the R9700)."""
    SLUG = "ggml-org-Qwen3-4B-loom"

    def gen(self, *args):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        doc = json.load(open(device_jobs.NIGHTLY))
        for m in doc["models"]:
            if m["repo"].endswith("/" + self.SLUG):
                m["gufo"] = {"radeon-r9700": GUFO}
        path = os.path.join(d, "nightly.json")
        json.dump(doc, open(path, "w"))
        old = device_jobs.NIGHTLY, device_jobs.card_lib.published_decode
        device_jobs.NIGHTLY, device_jobs.card_lib.published_decode = path, lambda slug, org="loom-fun", gpu=None: 60.0
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                device_jobs.main(["--device", "radeon-r9700", *args, self.SLUG])
        finally:
            device_jobs.NIGHTLY, device_jobs.card_lib.published_decode = old
        return json.loads(buf.getvalue())["jobs"][0]

    def test_full(self):
        j = self.gen()
        self.assertEqual(j["gufo"], {k: GUFO[k] for k in job_presets.GUFO_KEYS})
        s = j["steps"]
        self.assertEqual(s[s.index("c4:nodraft") + 1], "gufoc4")
        self.assertEqual(s[2:4], ["perf:card:1", "gufoperf:1"])
        self.assertEqual(s.count("gufoperf:1:long"), s.count("perf:card:1:long"))

    def test_iterate_and_final(self):
        for p in ("iterate", "final"):
            j = self.gen("--preset", p)
            self.assertNotIn("gufo", j)
            self.assertFalse([x for x in j["steps"] if x.startswith("gufo")])


class EvidenceFill(unittest.TestCase):
    def test_card_gufo_rows_count_for_their_release(self):
        gufo = {"baseline": {"name": "Gufo", "version": "0.40.0 (37f2000)"}, "session": {"metrics": {"decode": {"baseline": 80.0}}}}
        info = {"devices": {"strix-halo": {"performance": {"sessions": [], "baselines": {"gufo": gufo}}}}}
        old = evidence_fill.card_lib.gpu_view
        evidence_fill.card_lib.gpu_view = lambda info, gpu: info["devices"][gpu]
        try:
            got = evidence_fill.from_info(info, "strix-halo", "p" * 64, 3)
        finally:
            evidence_fill.card_lib.gpu_view = old
        self.assertIn("gufoperf:0.40.0 (37f2000)", got)

    def report(self, slug):
        """evidence_fill.py's stderr report for a package of SLUG on Strix Halo with nothing stored."""
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        old = (evidence_fill.card_lib.programs_sha256, evidence_fill.served_execution)
        evidence_fill.card_lib.programs_sha256 = lambda pkg: "p" * 64
        evidence_fill.served_execution = lambda model, gpu: {}
        json.dump({"presets": {}}, open(os.path.join(d, "model.json"), "w"))
        err = io.StringIO()
        try:
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                evidence_fill.main(["--package", d, "--gpu", "strix-halo", "--slug", slug])
        finally:
            evidence_fill.card_lib.programs_sha256, evidence_fill.served_execution = old
        return err.getvalue()

    def test_gufo_line_only_for_cards_with_a_gufo_block(self):
        self.assertIn("gufoperf      MISSING for the pinned Gufo 0.40.0 (37f2000)", self.report(QWEN4))
        self.assertNotIn("gufoperf", self.report("ggml-org-Qwen3-4B-loom"))


if __name__ == "__main__":
    unittest.main()
