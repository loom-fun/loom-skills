#!/usr/bin/env python3
"""Unit tests of eta.py on synthetic data (no network): python3 skills/loom-fleet/scripts/campaign/test_eta.py"""
import os
import sys
import unittest
import unittest.mock
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eta  # noqa: E402

S, R = "strix-halo", "radeon-r9700"
NOW = datetime(2026, 12, 7, 15, 0, tzinfo=timezone.utc)  # 10:00 ET


def jobs(typ, dev, runs, queue=2.0):
    return [{"type": typ, "device": dev, "conclusion": "success", "run_min": r, "queue_min": queue} for r in runs]


class Classifier(unittest.TestCase):
    def test_real_names(self):
        cases = {
            "ud-q6xl-wmma68": "ab", "ud-q8xl-wmma8": "ab", "ud-q4xl-mv5": "ab", "ud-q8xl-dd": "ab", "std-strix-ab-base": "ab",
            "cp-r9700-ab-cp": "ab", "std-r9700-gates": "gates", "cp-strix-gates": "gates", "udkl-r9700": "kl",
            "tbg-c042-1": "tbg", "tbg-rebuild-1": "tbg", "ud-q6xl-final": "final", "ud-q4xl-full": "final",
            "q8-fullctx": "fullctx", "ktest-wmma": "ktest", "ud-q4xl-profile": "profile", "kl-r9700": "kl",
            "ev-c042-1": "ev", "hostcheck-strix": "hostcheck", "klsmoke": "kl", "ud-q4xl-gates6": "gates",
            "cdraft-r9700-qwen3": "other", "sab-ggml-org-flint-loom": "other", "ud-q4xl-r5": "ab",
        }
        for name, want in cases.items():
            self.assertEqual(eta.classify(name), want, name)

    def test_workflow_and_steps_fallback(self):
        self.assertEqual(eta.classify("x1", ".github/workflows/nightly-gates.yml"), "gates")
        self.assertEqual(eta.classify("x1", ".github/workflows/devlab-kbench.yml"), "ktest")
        self.assertEqual(eta.classify("x1", ".github/workflows/devlab-perf.yml"), "other")  # no A/B pollution
        self.assertEqual(eta.classify("x1", "", ["run terminal-bench"]), "tbg")
        self.assertEqual(eta.classify("x1"), "other")

    def test_device(self):
        self.assertEqual(eta.device_of(["self-hosted", "radeon-r9700"]), R)
        self.assertEqual(eta.device_of(["ubuntu-24.04"]), None)


class Stats(unittest.TestCase):
    def test_percentiles(self):
        self.assertEqual(eta.percentile([10], 80), 10)
        self.assertAlmostEqual(eta.percentile([10, 20, 30, 40, 50], 80), 42.0)
        self.assertEqual(eta.statistics.median([10, 20, 30, 40, 50]), 30)

    def test_build_and_lookup(self):
        js = jobs("ab", S, [20, 30, 40, 50, 60]) + jobs("ab", R, [10]) + [
            {"type": "ab", "device": S, "conclusion": "cancelled", "run_min": 999, "queue_min": 1}]
        stats, qmed = eta.build_stats(js)
        self.assertEqual(stats[("ab", S)]["n"], 5)  # the cancelled job is excluded
        self.assertEqual(stats[("ab", S)]["median"], 40)
        self.assertEqual(qmed[S], 2.0)
        self.assertEqual(eta.lookup(stats, "ab", S)[:2], (40, eta.percentile([20, 30, 40, 50, 60], 80)))
        med, _, note = eta.lookup(stats, "ab", R)  # 1 sample on R9700: pooled over both devices
        self.assertEqual(note, "both devices pooled")
        self.assertEqual(med, statistics_median([20, 30, 40, 50, 60, 10]))
        self.assertEqual(eta.lookup(stats, "tbg", S), (None, None, "no data"))
        thin, _ = eta.build_stats(jobs("final", S, [100, 120]))
        self.assertEqual(eta.lookup(thin, "final", R), (110, 116, "thin: 2 samples"))
        canc, _ = eta.build_stats([{"type": "tbg", "device": S, "conclusion": "cancelled", "run_min": 167, "queue_min": 0}])
        self.assertTrue(eta.is_unknown(eta.lookup(canc, "tbg", S)[2]))
        self.assertTrue(eta.is_unknown("no data"))
        self.assertFalse(eta.is_unknown("thin: 2 samples"))


def statistics_median(v):
    return eta.statistics.median(v)


def make_stats():
    js = jobs("ab", S, [40, 40, 40, 60, 60], queue=4.0) + jobs("final", S, [90, 90, 120], queue=4.0) + jobs("final", R, [60, 60, 60])
    return eta.build_stats(js)


def J(status, dev=S, typ="ab", el=0.0, wait=0.0):
    return {"status": status, "device": dev, "type": typ, "name": "j", "elapsed_min": el, "wait_min": wait}


class Estimate(unittest.TestCase):
    def setUp(self):
        self.stats, self.qmed = make_stats()
        self.idle = eta.Pool(NOW, online={S: 4, R: 2}, busy={S: 0, R: 0})

    def card(self, steps, pool=None, flight=None):
        return eta.estimate_card(steps, pool or self.idle, self.stats, self.qmed, flight or {})

    def test_sequence_and_fixed_steps(self):
        r = self.card([{"type": "agent", "minutes": 30}, {"type": "owner_review", "minutes": 30}])
        self.assertEqual((r["likely_min"], r["late_min"], r["bound"]), (60, 60, "exact"))

    def test_idle_pool_step_costs_median_plus_history_queue(self):
        r = self.card([{"type": "final", "device": "strix"}])
        self.assertEqual(r["likely_min"], 90 + 4)
        self.assertEqual(r["late_min"], eta.percentile([90, 90, 120], 80) + 4)

    def test_parallel_jobs_cost_one_step_when_runners_free(self):
        self.assertEqual(self.card([{"type": "final", "device": "strix", "count": 2}])["likely_min"], 94)

    def test_free_runners_are_online_minus_busy(self):
        pool = eta.Pool(NOW, online={S: 4}, busy={S: 3}, running={S: [{"name": "r", "type": "ab", "elapsed_min": 1}]})
        self.assertEqual(pool.free(S), 1)  # not derived from the running-job list
        self.assertEqual(pool.free(R), 0)

    def test_queue_depth_adds_device_runs(self):
        pool = eta.Pool(NOW, online={S: 2}, busy={S: 2}, queued={S: [{"name": "q", "type": "ab", "wait_min": 1}] * 4})
        dev_run = self.stats[(None, S)]["median"]
        # (4 queued + 1 own - 0 free) / 2 runners = 2.5 device runs
        self.assertAlmostEqual(eta.queue_wait(pool, self.qmed, self.stats, S, 1, 0), 4.0 + 2.5 * dev_run)
        self.assertEqual(eta.queue_wait(pool, self.qmed, self.stats, S, 1, 1e6), 4.0)  # queue drained by then

    def test_in_flight_before_median(self):
        r = self.card([{"type": "ab", "device": "strix", "in_flight": [1]}], flight={1: [J("in_progress", el=25)]})
        self.assertEqual(r["likely_min"], 40 - 25)
        self.assertEqual(r["late_min"], eta.percentile([40, 40, 40, 60, 60], 80) - 25)
        self.assertEqual(r["bound"], "exact")

    def test_floor_only_between_median_and_p80(self):
        r = self.card([{"type": "ab", "device": "strix", "in_flight": [1]}], flight={1: [J("in_progress", el=44)]})
        self.assertEqual(r["likely_min"], eta.FLOOR_MIN)
        self.assertEqual(r["late_min"], 60 - 44)  # p80 of the ab history is 60
        self.assertEqual(r["bound"], "exact")

    def test_overdue_past_p80_is_a_lower_bound(self):
        r = self.card([{"type": "ab", "device": "strix", "in_flight": [2]}], flight={2: [J("in_progress", el=120)]})
        self.assertEqual(r["bound"], "at_least")
        self.assertEqual(r["steps"][0]["flag"], "overdue")
        self.assertIn("overdue (2h00m elapsed, past p80", r["steps"][0]["note"])

    def test_in_flight_uses_each_jobs_own_type_and_device(self):
        # a mixed run: an ab job on strix (25 min in) and a final job on r9700 (10 min in); plan type says ab, device strix
        flight = {1: [J("in_progress", S, "ab", el=25), J("in_progress", R, "final", el=10)]}
        r = self.card([{"type": "ab", "device": "strix", "in_flight": [1]}], flight=flight)
        self.assertEqual(r["likely_min"], 60 - 10)  # the r9700 final (median 60) is the slowest, not strix stats for both

    def test_in_flight_step_is_its_slowest_job(self):
        flight = {1: [J("in_progress", el=35), J("in_progress", el=10), J("completed")]}
        self.assertEqual(self.card([{"type": "ab", "device": "strix", "in_flight": [1]}], flight=flight)["likely_min"], 30)

    def test_completed_in_flight_run_is_zero(self):
        r = self.card([{"type": "ab", "device": "strix", "in_flight": [1]}], flight={1: [J("completed")]})
        self.assertEqual(r["likely_min"], 0)

    def test_queued_in_flight_job_not_counted_twice_and_waited_time_subtracted(self):
        mine = {"name": "j", "type": "ab", "wait_min": 10.0}
        older = {"name": "o", "type": "ab", "wait_min": 30.0}
        pool = eta.Pool(NOW, online={S: 1}, busy={S: 1}, queued={S: [mine, older]})
        dev_run = self.stats[(None, S)]["median"]
        # only the older job is ahead: (1 ahead + itself - 0 free) / 1 runner = 2 device runs, minus the 10 min already waited
        want = 4.0 + 2 * dev_run - 10
        self.assertAlmostEqual(eta.queued_job_wait(pool, self.qmed, self.stats, S, 10.0), want)
        r = self.card([{"type": "ab", "device": "strix", "in_flight": [1]}], pool=pool, flight={1: [J("queued", wait=10.0)]})
        self.assertAlmostEqual(r["likely_min"], want + 40)

    def test_unknown_steps_never_print_a_number(self):
        r = self.card([{"type": "agent", "minutes": 45}, {"type": "tbg", "device": "strix"}])
        self.assertEqual(r["bound"], "unknown")
        self.assertEqual(r["steps"][1]["flag"], "unknown")
        self.assertEqual(r["likely_min"], 45)  # the rest, labelled "at least" by the printer
        self.assertEqual(r["unknown_steps"], ["tbg strix x1"])

    def test_in_flight_with_no_pool_is_unknown(self):
        r = eta.estimate_card([{"type": "ab", "device": "strix", "in_flight": [1]}], eta.Pool(NOW), self.stats, self.qmed, None)
        self.assertEqual(r["bound"], "unknown")

    def test_critical_path(self):
        r = self.card([{"type": "agent", "minutes": 45}, {"type": "final", "device": "r9700"}])
        self.assertEqual(r["critical"], r["steps"][1]["step"])

    def test_two_devices_in_parallel_take_the_slower(self):
        both = self.card([{"type": "final", "device": ["strix", "r9700"]}])
        self.assertEqual(both["likely_min"], self.card([{"type": "final", "device": "strix"}])["likely_min"])
        self.assertIn("strix+r9700", both["steps"][0]["step"])

    def test_clock_in_eastern(self):
        self.assertEqual(eta.clock(NOW, 90), "11:30 ET")
        self.assertEqual(eta.clock(NOW, 24 * 60), "10:00 ET +1d")


class PlanValidation(unittest.TestCase):
    def bad(self, step, msg):
        with self.assertRaises(ValueError) as cm:
            eta.validate_plan({"A": [step]})
        self.assertIn(msg, str(cm.exception))

    def test_rejects(self):
        self.bad({"type": "bogus", "device": "strix"}, "unknown type")
        self.bad({"type": "ab", "device": "strix", "in_flight": [1], "count": 2}, "exclusive")
        self.bad({"type": "ab"}, "device must be")
        self.bad({"type": "ab", "device": "h100"}, "device must be")
        self.bad({"type": "agent"}, "needs minutes")
        self.bad({"type": "agent", "minutes": -3}, "positive")
        self.bad({"type": "ab", "device": "strix", "colour": 1}, "unknown key")
        self.bad({"type": "ab", "device": "strix", "count": 0}, "count")
        self.bad({"type": "ab", "in_flight": ["x"]}, "integer run ids")
        self.bad({"type": "owner_review", "minutes": 5, "device": "strix"}, "fixed step")
        with self.assertRaises(ValueError):
            eta.validate_plan({"A": []})

    def test_accepts(self):
        eta.validate_plan({"A": [{"type": "ab", "device": "strix", "in_flight": [5]}, {"type": "final", "device": ["strix", "r9700"]},
                                 {"type": "agent", "minutes": 3, "note": "x"}, {"type": "tbg", "in_flight": [7]}]})

    def test_load_json_and_runs(self):
        import json
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            json.dump({"cards": {"A": [{"type": "ab", "device": "strix", "in_flight": [5]}, {"type": "agent", "minutes": 3}]}}, fh)
        cards = eta.load_plan(fh.name)
        os.unlink(fh.name)
        self.assertEqual(eta.plan_runs(cards), [5])
        with self.assertRaises(ValueError):
            eta.load_plan("/nonexistent/plan.yaml")


class GhFailures(unittest.TestCase):
    """gh is mocked (no network): subprocess.run and the cache path."""

    def setUp(self):
        import tempfile
        self.dir = tempfile.mkdtemp()
        self.old = eta.CACHE
        eta.CACHE = os.path.join(self.dir, "jobs.json")

    def tearDown(self):
        eta.CACHE = self.old

    def fake(self, returncode, stderr="", stdout=""):
        import types
        from unittest import mock
        return mock.patch.object(eta.subprocess, "run", return_value=types.SimpleNamespace(returncode=returncode, stderr=stderr, stdout=stdout))

    def test_auth_failure_is_one_line(self):
        with self.fake(1, "To get started with GitHub CLI, please run:  gh auth login"):
            with self.assertRaises(eta.GhError) as cm:
                eta.gh(["x"])
        self.assertEqual(str(cm.exception), "gh is not authenticated: run `gh auth login`")

    def test_missing_gh(self):
        from unittest import mock
        with mock.patch.object(eta.subprocess, "run", side_effect=FileNotFoundError):
            with self.assertRaises(eta.GhError):
                eta.gh(["x"])

    def test_server_error_retried_then_raised(self):
        from unittest import mock
        with self.fake(1, "gh: Server Error (HTTP 502)") as run, mock.patch.object(eta.time, "sleep"):
            with self.assertRaises(eta.GhError):
                eta.gh(["x"])
        self.assertEqual(run.call_count, 3)

    def write_cache(self, created="2099-01-01T00:00:00Z"):
        import json
        job = {"type": "ab", "device": S, "conclusion": "success", "run_min": 30.0, "queue_min": 1.0}
        with open(eta.CACHE, "w") as fh:
            json.dump({"runs": {"1": {"created": created, "jobs": [job]}}}, fh)

    def test_history_falls_back_to_cache_on_gh_failure(self):
        self.write_cache()
        with self.fake(1, "gh: Server Error (HTTP 500)"), unittest.mock.patch.object(eta.time, "sleep"):
            jobs = eta.load_history(7, False)
        self.assertEqual(len(jobs), 1)

    def test_history_without_cache_raises(self):
        with self.fake(1, "gh auth login"):
            with self.assertRaises(eta.GhError):
                eta.load_history(7, False)

    def test_offline_reads_cache_only(self):
        self.write_cache()
        with self.fake(1, "boom") as run:
            self.assertEqual(len(eta.load_history(7, False, offline=True)), 1)
        run.assert_not_called()

    def test_corrupt_cache_is_ignored(self):
        for bad in ("{not json", '{"runs": 3}', '{"runs": {"1": {"jobs": []}}}'):
            with open(eta.CACHE, "w") as fh:
                fh.write(bad)
            self.assertEqual(eta.read_cache(), {"runs": {}})

    def test_no_samples_message_and_history_survives_pool_failure(self):
        import io
        from contextlib import redirect_stderr, redirect_stdout
        self.write_cache()
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = eta.main(["history", "--offline"])
        self.assertEqual(rc, 0)
        self.assertIn("ab", out.getvalue())
        with open(eta.CACHE, "w") as fh:
            fh.write('{"runs": {}}')
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                eta.main(["history", "--offline"])
        self.assertIn("no samples", str(cm.exception))

    def test_plan_survives_live_pool_failure(self):
        import io
        import json
        from contextlib import redirect_stderr, redirect_stdout
        from unittest import mock
        self.write_cache()
        plan = os.path.join(self.dir, "p.json")
        with open(plan, "w") as fh:
            json.dump({"cards": {"A": [{"type": "ab", "device": "strix", "in_flight": [1]}]}}, fh)
        cached = eta.cached_jobs(eta.read_cache(), eta.datetime(2000, 1, 1, tzinfo=eta.timezone.utc))
        cached = cached * 3  # MIN_SAMPLES
        with mock.patch.object(eta, "live_pool", side_effect=eta.GhError("down")), mock.patch.object(eta, "load_history", return_value=cached):
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                eta.run(eta.argparse.Namespace(cmd=None, plan=plan, days=7, refresh=False, offline=False, json=False))
        self.assertIn("unknown", out.getvalue())
        self.assertIn("live pool unavailable", err.getvalue())


if __name__ == "__main__":
    unittest.main()
