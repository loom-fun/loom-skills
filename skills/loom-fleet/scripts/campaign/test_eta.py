#!/usr/bin/env python3
"""Unit tests of eta.py on synthetic data (no network): python3 skills/loom-fleet/scripts/campaign/test_eta.py"""
import os
import sys
import unittest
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
        }
        for name, want in cases.items():
            self.assertEqual(eta.classify(name), want, name)

    def test_workflow_and_steps_fallback(self):
        self.assertEqual(eta.classify("x1", ".github/workflows/nightly-gates.yml"), "gates")
        self.assertEqual(eta.classify("x1", ".github/workflows/devlab-kbench.yml"), "ktest")
        self.assertEqual(eta.classify("x1", ".github/workflows/devlab-perf.yml"), "ab")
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
        self.assertEqual(eta.lookup(stats, "tbg", S), (30.0, 30.0, "no data"))
        thin, _ = eta.build_stats(jobs("final", S, [100, 120]))
        self.assertEqual(eta.lookup(thin, "final", R), (110, 116, "thin: 2 samples"))
        canc, _ = eta.build_stats([{"type": "tbg", "device": S, "conclusion": "cancelled", "run_min": 167, "queue_min": 0}])
        self.assertEqual(eta.lookup(canc, "tbg", S)[2], "lower bound: only cancelled runs (1)")


def statistics_median(v):
    return eta.statistics.median(v)


def make_stats():
    js = jobs("ab", S, [40, 40, 40, 60, 60], queue=4.0) + jobs("final", S, [90, 90, 120], queue=4.0) + jobs("final", R, [60, 60, 60])
    return eta.build_stats(js)


class Estimate(unittest.TestCase):
    def setUp(self):
        self.stats, self.qmed = make_stats()
        self.idle = eta.Pool(NOW, online={S: 4, R: 2}, busy={S: 0, R: 0})

    def card(self, steps, pool=None, flight=None):
        return eta.estimate_card(steps, pool or self.idle, self.stats, self.qmed, flight or {})

    def test_sequence_and_fixed_steps(self):
        r = self.card([{"type": "agent", "minutes": 30}, {"type": "owner_review", "minutes": 30}])
        self.assertEqual((r["likely_min"], r["late_min"]), (60, 60))

    def test_idle_pool_step_costs_median_plus_history_queue(self):
        r = self.card([{"type": "final", "device": "strix"}])
        self.assertEqual(r["likely_min"], 90 + 4)
        self.assertEqual(r["late_min"], eta.percentile([90, 90, 120], 80) + 4)

    def test_parallel_jobs_cost_one_step_when_runners_free(self):
        r = self.card([{"type": "final", "device": "strix", "count": 2}])
        self.assertEqual(r["likely_min"], 94)

    def test_queue_depth_adds_waves(self):
        # 2 runners, both running, 4 queued ahead: a 1-job step waits (4+1)/2 = 2.5 device runs of the device median run
        pool = eta.Pool(NOW, online={S: 2}, busy={S: 2},
                        queued={S: [{"name": "q", "type": "ab", "wait_min": 1}] * 4},
                        running={S: [{"name": "r", "type": "ab", "elapsed_min": 5}] * 2})
        dev_run = self.stats[(None, S)]["median"]
        wait = eta.queue_wait(pool, self.qmed, self.stats, S, 1, 0)
        self.assertAlmostEqual(wait, 4.0 + 2.5 * dev_run)
        # a step that starts after the queue has drained pays the history queue only
        self.assertEqual(eta.queue_wait(pool, self.qmed, self.stats, S, 1, 1e6), 4.0)

    def test_in_flight_remaining_is_median_minus_elapsed_with_floor(self):
        flight = {1: [{"status": "in_progress", "elapsed_min": 25.0}], 2: [{"status": "in_progress", "elapsed_min": 55.0}]}
        r = self.card([{"type": "ab", "device": "strix", "in_flight": [1]}], flight=flight)
        self.assertEqual(r["likely_min"], 40 - 25)
        self.assertEqual(r["late_min"], eta.percentile([40, 40, 40, 60, 60], 80) - 25)
        r = self.card([{"type": "ab", "device": "strix", "in_flight": [2]}], flight=flight)
        self.assertEqual(r["likely_min"], eta.FLOOR_MIN)  # past the median: floor
        self.assertEqual(r["late_min"], eta.FLOOR_MIN)    # past the p80 too

    def test_in_flight_step_is_its_slowest_job(self):
        flight = {1: [{"status": "in_progress", "elapsed_min": 35.0}, {"status": "in_progress", "elapsed_min": 10.0},
                      {"status": "completed", "elapsed_min": 0.0}]}
        r = self.card([{"type": "ab", "device": "strix", "in_flight": [1]}], flight=flight)
        self.assertEqual(r["likely_min"], 30)

    def test_completed_in_flight_run_is_zero(self):
        r = self.card([{"type": "ab", "device": "strix", "in_flight": [1]}], flight={1: [{"status": "completed", "elapsed_min": 0}]})
        self.assertEqual(r["likely_min"], 0)

    def test_critical_path_and_no_data(self):
        r = self.card([{"type": "agent", "minutes": 45}, {"type": "final", "device": "r9700"}, {"type": "tbg", "device": "strix"}])
        self.assertEqual(r["critical"], r["steps"][1]["step"])  # final r9700: 60 + queue beats tbg (30, no data) and agent (45)
        self.assertEqual(len(r["no_data"]), 1)

    def test_two_devices_in_parallel_take_the_slower(self):
        both = self.card([{"type": "final", "device": ["strix", "r9700"]}])
        strix = self.card([{"type": "final", "device": "strix"}])
        self.assertEqual(both["likely_min"], strix["likely_min"])
        self.assertIn("strix+r9700", both["steps"][0]["step"])

    def test_missing_minutes_or_device_is_an_error(self):
        with self.assertRaises(ValueError):
            self.card([{"type": "agent"}])
        with self.assertRaises(ValueError):
            self.card([{"type": "final"}])

    def test_clock_in_eastern(self):
        self.assertEqual(eta.clock(NOW, 90), "11:30 ET")
        self.assertEqual(eta.clock(NOW, 24 * 60), "10:00 ET +1d")


class PlanParse(unittest.TestCase):
    def test_json_and_runs(self):
        import json
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            json.dump({"cards": {"A": [{"type": "ab", "device": "strix", "in_flight": [5]}, {"type": "agent", "minutes": 3}]}}, fh)
        cards = eta.load_plan(fh.name)
        os.unlink(fh.name)
        self.assertEqual(eta.plan_runs(cards), [5])


if __name__ == "__main__":
    unittest.main()
