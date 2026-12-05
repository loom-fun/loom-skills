"""The kernel debugging tools (skills/loom-optimize/kdebug): the host interpreter's execution, race / bounds / fact /
coverage findings and f64 promotion, the check.case driver and slicer, the record-view lint and the dump differ.
Kernels in tests/data/kdebug/kernels.loom compile with loom-compile for gfx1151; no GPU or SDK is needed here."""
import contextlib
import importlib.util
import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

try:
    import numpy as np
except ImportError:   # CI installs no numpy; the tools environment has it
    np = None

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KD = os.path.join(ROOT, "skills", "loom-optimize", "kdebug")
DATA = os.path.join(ROOT, "tests", "data", "kdebug")
sys.path.insert(0, KD)
import view_lint  # noqa: E402  (stdlib only)
if np is not None:
    import loom_interp as LI  # noqa: E402
    import npy_diff  # noqa: E402


def kernels(nwg_const=4, nowait=False):
    with open(os.path.join(DATA, "kernels.loom")) as f:
        t = f.read().replace("NWG", str(nwg_const))
    if nowait:
        t = t.replace("%wait = scalar.cmpi slt, %df, %zi : i32", "%wait = scalar.cmpi slt, %zi, %zi : i32")
    return t


def buf(a):
    a = np.ascontiguousarray(a)
    return LI.Buffer("b", a.view(np.uint8).reshape(-1).copy())


def as_(b, dt):
    return b.data.view(dt)


@unittest.skipIf(np is None, "numpy not installed (the kernel debug tools run in the tools environment)")
class InterpTest(unittest.TestCase):
    CASE = ("check.case public @c_scale {\n  %n = check.literal value(100) : index\n"
                    '  %x = check.file.read.npy path("x.npy") : tensor<100xf32>\n'
                    '  %e = check.file.read.npy path("e.npy") : tensor<100xf32>\n'
                    "  %y = check.generate.fill value(0.0) : tensor<100xf32>\n"
                    "  kernel.launch @k_scale[%n](%n, %x, %y) : [index](index, tensor<100xf32>, tensor<100xf32>)\n"
                    "  check.expect.approximate actual(%y) expected(%e) atol(0.0) rtol(0.0) nan(same) : tensor<100xf32>, tensor<100xf32>\n"
                    '  check.file.write.npy value(%y) path("y.npy") mode(always) : tensor<100xf32>\n'
                    "  check.return\n}\n")

    def run_k(self, text, name, dvals, lvals, **kw):
        rep = LI.Report()
        L, cov = LI.launch(LI.Module(text), name, dvals, lvals, rep, **kw)
        return rep, L, cov

    def test_elementwise_tail_and_coverage(self):
        x = np.arange(100, dtype=np.float32)
        y = buf(np.zeros(100, np.float32))
        rep, L, cov = self.run_k(kernels(), "k_scale", [100], [100, buf(x), y])
        np.testing.assert_array_equal(as_(y, np.float32), x * 2)
        self.assertEqual((L.nwg, L.wg_size), (2, 64))
        self.assertEqual(cov[y.name][:2], (400, 0))   # every byte once, no byte twice
        for k in ("race", "oob", "assume"):
            self.assertEqual(rep.count(k), 0, rep.items)

    def test_false_assume_is_reported(self):
        x = np.ones(5000, np.float32)
        rep, _, _ = self.run_k(kernels(), "k_scale", [5000], [5000, buf(x), buf(np.zeros(5000, np.float32))])
        self.assertGreater(rep.count("assume"), 0)
        self.assertIn("range(%n_arg, 1, 4096)", rep.items["assume"][0])

    def test_out_of_bounds_is_reported(self):
        text = kernels().replace("%in = index.cmp ult, %i, %n : index", "%in = index.cmp ult, %i, %n_arg : index") \
                        .replace("%ib = index.assume %i [lt(%i, %n)] : index", "%ib = index.add %i, %n : index")
        rep, _, _ = self.run_k(text, "k_scale", [64], [64, buf(np.ones(64, np.float32)), buf(np.zeros(64, np.float32))])
        self.assertGreater(rep.count("oob"), 0)

    def test_lds_barrier_orders_and_missing_barrier_races(self):
        x = np.arange(64, dtype=np.float32)
        y = buf(np.zeros(1, np.float32))
        rep, _, _ = self.run_k(kernels(), "k_sum_lds", [64], [64, buf(x), y])
        self.assertEqual(float(as_(y, np.float32)[0]), float(x.sum()))
        self.assertEqual(rep.count("race"), 0, rep.items)
        text = kernels().replace("  view.store %v, %lv[%l] : f32, view<64xf32>\n  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n",
                                 "  view.store %v, %lv[%l] : f32, view<64xf32>\n")
        rep, _, _ = self.run_k(text, "k_sum_lds", [64], [64, buf(x), buf(np.zeros(1, np.float32))])
        self.assertGreater(rep.count("race"), 0)
        self.assertIn("same workgroup", rep.items["race"][0])

    def grid(self, edit=(), **kw):
        x = np.random.default_rng(0).standard_normal(128).astype(np.float32)
        y = buf(np.zeros(1, np.float32))
        text = kernels(**kw)
        for old, new in edit:
            self.assertIn(old, text)
            text = text.replace(old, new, 1)
        rep, L, _ = self.run_k(text, "k_grid2", [0], [0, buf(x), buf(np.zeros(4, np.float32)), y, buf(np.zeros(1, np.int32))])
        return rep, x, y

    def test_grid_barrier_clean(self):
        rep, x, y = self.grid()
        self.assertEqual(rep.count("race"), 0, rep.items)
        self.assertAlmostEqual(float(as_(y, np.float32)[0]), float(x.astype(np.float64).sum()), places=4)

    def test_grid_barrier_without_wait_races(self):
        rep, _, _ = self.grid(nowait=True)
        self.assertGreater(rep.count("race"), 0)
        self.assertIn("no grid barrier", rep.items["race"][0])

    L1 = ("  %l0 = index.cmp eq, %l, %c0 : index\n",
          "  %l0 = index.cmp eq, %l, %c0 : index\n  %l1 = index.cmp eq, %l, %c1 : index\n")
    ST1 = ("  scf.if %l0 {\n    view.store %s", "  scf.if %l1 {\n    view.store %s")
    BAR1 = ("  buffer.fence scope(device) ordering(release)\n  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n",
            "  buffer.fence scope(device) ordering(release)\n")
    BAR2 = ("  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n  buffer.fence scope(device) ordering(acquire)\n",
            "  buffer.fence scope(device) ordering(acquire)\n")
    RD1 = ("%is0 = index.cmp eq, %i, %c0", "%is0 = index.cmp eq, %i, %c1")

    def test_grid_barrier_publishes_only_writes_before_a_workgroup_barrier(self):
        # lane 1 writes, lane 0 arrives: clean with the workgroup barrier between, a race without it
        rep, _, _ = self.grid(edit=[self.L1, self.ST1])
        self.assertEqual(rep.count("race"), 0, rep.items)
        rep, _, _ = self.grid(edit=[self.L1, self.ST1, self.BAR1])
        self.assertGreater(rep.count("race"), 0)

    def test_barrier_space(self):
        # lanes hand global data to other waves: kernel.barrier<workgroup> orders LDS only (a race), <global> or a release
        # fence before the workgroup barrier orders it; --barrier-orders-all restores "any barrier orders everything"
        REL, ACQ = "buffer.fence scope(workgroup) ordering(release)", "buffer.fence scope(workgroup) ordering(acquire)"

        def go(space="workgroup", pre="", post="", fence_first=False):
            text = BarrierLintTest.K.replace("SPACE", space).replace("READ", "%j").replace("PRE", pre).replace("POST", post)
            if fence_first:   # release fence -> global store -> barrier -> acquire: the store is not published
                text = text.replace("  view.store %v, %sv[%l]", "  " + REL + "\n  view.store %v, %sv[%l]")
            rep, _, _ = self.run_k(text, "k", [0], [0, buf(np.zeros(256, np.int32)), buf(np.zeros(256, np.int32))])
            return rep
        rep = go()
        self.assertGreater(rep.count("race"), 0)
        self.assertIn("no barrier ordering global memory", rep.items["race"][0])
        self.assertEqual(go("global").count("race"), 0)
        self.assertEqual(go(pre=REL, post=ACQ).count("race"), 0)
        self.assertGreater(go(pre=REL).count("race"), 0)              # no acquire after the barrier
        self.assertGreater(go(post=ACQ, fence_first=True).count("race"), 0)   # store after the release fence
        # epochs are per barrier, not per lane: a release fence by lane 0 alone must neither order lane 0's later
        # unbarriered store against lane 32's load (a race) nor break lane 0's fenced hand-off (clean)
        lane0 = """kernel.def export("k0") @k0(%n: index) {
  %c1 = index.constant 1 : index
  %c64 = index.constant 64 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c64, %c1, %c1) : index
} launch(%n_arg: index, %s: buffer, %o: buffer) {
  %origin = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c32 = index.constant 32 : index
  %l_id = kernel.workitem.id<x> : index
  %l = index.assume %l_id [range(%l_id, 0, 63)] : index
  %sv = buffer.view %s[%origin] : buffer -> view<4xi32>
  %ov = buffer.view %o[%origin] : buffer -> view<64xi32>
  %one = scalar.constant 1 : i32
  %is0 = index.cmp eq, %l, %c0 : index
  %reader = index.cmp uge, %l, %c32 : index
BODY
  kernel.return
}
"""
        st0 = "  scf.if %is0 {\n    view.store %one, %sv[0] : i32, view<4xi32>\n  }\n"
        rel0 = "  scf.if %is0 {\n    buffer.fence scope(workgroup) ordering(release)\n  }\n"
        bar = "  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"
        acq = "  buffer.fence scope(workgroup) ordering(acquire)\n"
        rd = ("  scf.if %reader {\n    %r = view.load %sv[0] : view<4xi32> -> i32\n"
              "    view.store %r, %ov[%l] : i32, view<64xi32>\n  }\n")

        def go0(body):
            rep, _, _ = self.run_k(lane0.replace("BODY", body), "k0", [0], [0, buf(np.zeros(4, np.int32)),
                                                                            buf(np.zeros(64, np.int32))])
            return rep.count("race")
        self.assertGreater(go0(rel0 + bar + st0 + rd), 0)          # lane 0 ran ahead on a fence: still a race
        self.assertGreater(go0(rel0 + bar + st0 + bar + rd), 0)    # a later unfenced barrier does not order it
        self.assertEqual(go0(st0 + rel0 + bar + acq + rd), 0)      # lane 0's fenced hand-off
        self.assertGreater(go0(st0 + rel0 + bar + rd), 0)          # ... without the readers' acquire
        w32 = BarrierLintTest.W32.replace("SPACE", "workgroup").replace("READ", "%j").replace("PRE", "").replace("POST", "")
        rep32, _, _ = self.run_k(w32, "k", [0], [0, buf(np.zeros(256, np.int32)), buf(np.zeros(256, np.int32))])
        self.assertEqual(rep32.count("race"), 0, rep32.items)   # one wave: no barrier needed for global data
        LI.BARRIER_ORDERS_ALL = True
        try:
            self.assertEqual(go().count("race"), 0)
        finally:
            LI.BARRIER_ORDERS_ALL = False

    def test_grid_acquire_reaches_other_lanes_only_after_a_workgroup_barrier(self):
        # lane 0 waits, lane 1 reads: clean with the workgroup barrier after the wait, a race without it
        rep, _, _ = self.grid(edit=[self.RD1])
        self.assertEqual(rep.count("race"), 0, rep.items)
        rep, _, _ = self.grid(edit=[self.RD1, self.BAR2])
        self.assertGreater(rep.count("race"), 0)

    def test_divergent_barrier_is_reported(self):
        text = kernels().replace("  scf.if %l0 {\n    view.store %s, %pv[%wg] : f32, view<4xf32>\n  }\n",
                                 "  scf.if %l0 {\n    view.store %s, %pv[%wg] : f32, view<4xf32>\n"
                                 "    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n  }\n", 1)
        rep, _, _ = self.run_k(text, "k_grid2", [0], [0, buf(np.zeros(128, np.float32)), buf(np.zeros(4, np.float32)),
                                                      buf(np.zeros(1, np.float32)), buf(np.zeros(1, np.int32))])
        self.assertGreater(rep.count("divergent_barrier"), 0)

    def test_shuffle_round_unsigned_compare_while(self):
        x = np.array([2.5, -2.5, 0.5, -0.5, 1.49, 3.5] + list(range(26)), np.float32)
        y = buf(np.zeros((4, 32), np.float32))
        rep, _, _ = self.run_k(kernels(), "k_misc", [0], [0, buf(x), y])
        out = as_(y, np.float32).reshape(4, 32)
        np.testing.assert_array_equal(out[0], x[np.arange(32) ^ 1])                     # shuffle<xor> 1
        np.testing.assert_array_equal(out[1, :6], [3, -3, 1, -1, 1, 4])                # round half away from zero
        np.testing.assert_array_equal(out[2], (np.arange(32) - 16 >= 0) & (np.arange(32) - 16 < 4))   # ult on i32
        np.testing.assert_array_equal(out[3], np.arange(32))                           # per-lane trip counts
        for k in ("race", "oob", "assume", "divergent_barrier"):
            self.assertEqual(rep.count(k), 0, rep.items)

    def test_grid_barrier_bad_target_is_a_deadlock(self):
        with self.assertRaises(LI.KernelFault):
            self.grid(nwg_const=3)

    def test_promote_f64_changes_only_rounding(self):
        x = np.tile(np.array([1e8, 1.0, -1e8, 0.5], np.float32), 16)   # f32 loses the 1.0 and 0.5 terms
        ys = []
        for p in (None, "f64"):
            y = buf(np.zeros(1, np.float32))
            self.run_k(kernels(), "k_sum_lds", [64], [64, buf(x), y], promote=p)
            ys.append(float(as_(y, np.float32)[0]))
        exact = float(np.float32(x.astype(np.float64).sum()))
        self.assertEqual(ys[1], exact)          # f64 arithmetic, f32 store
        self.assertEqual(exact, 24.0)
        self.assertNotEqual(ys[0], ys[1])       # the f32 sequential sum has cancellation error here

    def test_case_driver_dump_and_slice(self):
        with tempfile.TemporaryDirectory() as d:
            np.save(os.path.join(d, "x.npy"), np.arange(100, dtype=np.float32))
            np.save(os.path.join(d, "e.npy"), np.arange(100, dtype=np.float32) * 2)
            case = ("check.case public @c_scale {\n  %n = check.literal value(100) : index\n"
                    '  %x = check.file.read.npy path("x.npy") : tensor<100xf32>\n'
                    '  %e = check.file.read.npy path("e.npy") : tensor<100xf32>\n'
                    "  %y = check.generate.fill value(0.0) : tensor<100xf32>\n"
                    "  kernel.launch @k_scale[%n](%n, %x, %y) : [index](index, tensor<100xf32>, tensor<100xf32>)\n"
                    "  check.expect.approximate actual(%y) expected(%e) atol(0.0) rtol(0.0) nan(same) : tensor<100xf32>, tensor<100xf32>\n"
                    '  check.file.write.npy value(%y) path("y.npy") mode(always) : tensor<100xf32>\n'
                    "  check.return\n}\n")
            f = os.path.join(d, "t.loom")
            with open(f, "w") as fh:
                fh.write(kernels() + case)
            with redirect_stdout(io.StringIO()) as out:
                rc = LI.main(["test", f, "--dump-dir", os.path.join(d, "dump"), "--dump", "%r"])
            self.assertEqual(rc, 0, out.getvalue())
            self.assertIn("PASS %y vs %e", out.getvalue())
            np.testing.assert_array_equal(np.load(os.path.join(d, "dump", "y.npy")), np.arange(100) * 2)
            self.assertTrue(os.path.exists(os.path.join(d, "dump", "c_scale.k_scale.r.npy")))
            with open(f) as fh:
                text = fh.read()
            sl = LI.slice_module(LI.Module(text), text, ["c_scale"])
            self.assertIn("@k_scale(", sl)
            self.assertNotIn("@k_grid2(", sl)
            self.assertNotIn("@k_sum_lds(", sl)

    def test_memory_budget_refuses_before_and_during_a_launch(self):
        x = np.arange(100, dtype=np.float32)
        # per-lane state over the limit: refused before any lane runs, with a window that fits
        _, L, _ = self.run_k(kernels(), "k_scale", [100], [100, buf(x), buf(np.zeros(100, np.float32))])
        per_wg = 64 * L.lane_bytes()
        with self.assertRaises(LI.MemoryBudget) as cm:
            self.run_k(kernels(), "k_scale", [100], [100, buf(x), buf(np.zeros(100, np.float32))], mem_limit=per_wg + 1)
        self.assertIn("--workgroups k_scale=0:1;", str(cm.exception))
        # one workgroup over the limit: no window is suggested (it would be the one that failed)
        with self.assertRaises(LI.MemoryBudget) as cm:
            self.run_k(kernels(), "k_scale", [64], [64, buf(x[:64]), buf(np.zeros(64, np.float32))], mem_limit=per_wg - 1)
        self.assertNotIn("--workgroups", str(cm.exception))
        self.assertIn("one workgroup is already over the limit", str(cm.exception))
        self.assertIn("systemd-run", str(cm.exception))
        # the access log passes the limit part way: refused, pointing at a window and --no-access-log
        with self.assertRaises(LI.MemoryBudget) as cm:
            self.run_k(kernels(), "k_scale", [100], [100, buf(x), buf(np.zeros(100, np.float32))], mem_limit=60000)
        self.assertIn("--no-access-log", str(cm.exception))
        # without the log the same limit is enough, values are still right
        y = buf(np.zeros(100, np.float32))
        rep, L, cov = self.run_k(kernels(), "k_scale", [100], [100, buf(x), y], mem_limit=60000, track=False)
        np.testing.assert_array_equal(as_(y, np.float32), x * 2)
        self.assertEqual(L.log_bytes, 0)

    def test_workgroup_window_runs_part_of_the_grid(self):
        x = np.arange(100, dtype=np.float32)
        y = buf(np.full(100, -1.0, np.float32))
        rep, L, cov = self.run_k(kernels(), "k_scale", [100], [100, buf(x), y], wg_range=(1, 2))
        out = as_(y, np.float32)
        np.testing.assert_array_equal(out[64:], x[64:] * 2)   # workgroup 1 keeps its own ids
        self.assertTrue((out[:64] == -1).all())               # workgroup 0 did not run
        self.assertEqual(L.nwg, 1)
        self.assertEqual(rep.count("slice"), 1)
        self.assertEqual(rep.count("oob"), 0, rep.items)

    def test_window_over_a_grid_barrier_is_a_deadlock_and_case_expectations_are_not_judged(self):
        x = np.zeros(128, np.float32)
        with self.assertRaises(LI.KernelFault):
            self.run_k(kernels(), "k_grid2", [0], [0, buf(x), buf(np.zeros(4, np.float32)), buf(np.zeros(1, np.float32)),
                                                  buf(np.zeros(1, np.int32))], wg_range=(1, 3))
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "t.loom")
            with open(f, "w") as fh:
                fh.write(kernels() + self.CASE)
            np.save(os.path.join(d, "x.npy"), np.arange(100, dtype=np.float32))
            np.save(os.path.join(d, "e.npy"), np.arange(100, dtype=np.float32) * 2)
            with redirect_stdout(io.StringIO()) as out:
                rc = LI.main(["test", f, "--workgroups", "k_scale=1:2"])
            self.assertEqual(rc, 0, out.getvalue())
            self.assertIn("SKIP %y vs %e", out.getvalue())
            for bad in ("4", "k_scale=2:1", "nope=0:1"):
                with self.assertRaises(SystemExit), redirect_stdout(io.StringIO()), \
                        contextlib.redirect_stderr(io.StringIO()):
                    LI.main(["test", f, "--workgroups", bad])

    def test_wmma_tile_strided_store_and_per_lane_buffer(self):
        rng = np.random.default_rng(0)
        a = rng.standard_normal((16, 32)).astype(np.float16)
        wa = rng.standard_normal((16, 32)).astype(np.float16)   # rows 0..7 come from wa, rows 8..15 from wb
        wb = rng.standard_normal((16, 32)).astype(np.float16)
        y = buf(np.full((16, 32), -7.0, np.float32))
        rep, L, cov = self.run_k(kernels(), "k_mma", [1], [1, buf(a), buf(wa), buf(wb), y])
        w = np.concatenate([wa[:8], wb[8:]])
        exact = a.astype(np.float64) @ w.astype(np.float64).T
        out = as_(y, np.float32).reshape(16, 32)
        np.testing.assert_allclose(out[:, :16], exact, rtol=0, atol=1e-5)
        self.assertTrue((out[:, 16:] == -7).all())              # the strided view covers columns 0..15 only
        self.assertEqual(cov[y.name][:2], (16 * 16 * 4, 0))     # each output element written by exactly one lane
        for k in ("race", "oob", "assume", "divergent_barrier"):
            self.assertEqual(rep.count(k), 0, rep.items)
        # the same tile through a 3-d view: leading indices are kept
        k3 = kernels().replace("%av = buffer.view %a[%zero] : buffer -> view<16x32xf16>",
                               "%av = buffer.view %a[%zero] : buffer -> view<1x16x32xf16>").replace(
            "%av[%c0, %k] shape [%c16, %c16] : view<16x32xf16>", "%av[%c0, %c0, %k] shape [%c16, %c16] : view<1x16x32xf16>")
        y3 = buf(np.full((16, 32), -7.0, np.float32))
        self.run_k(k3, "k_mma", [1], [1, buf(a), buf(wa), buf(wb), y3])
        np.testing.assert_array_equal(as_(y3, np.float32), as_(y, np.float32))

    def test_bit_counts_and_result_less_atomic(self):
        pop, hist = buf(np.zeros(64, np.int32)), buf(np.zeros(8, np.int32))
        rep, L, cov = self.run_k(kernels(), "k_bits", [1], [1, pop, hist])
        lanes = np.arange(64)
        np.testing.assert_array_equal(as_(pop, np.int32), [bin(v).count("1") for v in lanes])
        tz = [(int(v) & -int(v)).bit_length() - 1 for v in lanes + 1]
        np.testing.assert_array_equal(as_(hist, np.int32), np.bincount(tz, minlength=8))
        for k in ("race", "oob", "assume"):
            self.assertEqual(rep.count(k), 0, rep.items)

    def test_per_lane_buffer_source_written_and_gfx12_fragment_lengths_refused(self):
        rng = np.random.default_rng(0)
        a = buf(rng.standard_normal((16, 32)).astype(np.float16))
        wa = buf(np.zeros((16, 32), np.float32))               # also the output: a store into a selected source
        wb = buf(rng.standard_normal((16, 32)).astype(np.float16))
        with self.assertRaisesRegex(LI.Unsupported, "buffer chosen per lane"):
            self.run_k(kernels(), "k_mma", [1], [1, a, wa, wb, wa])
        y = buf(np.zeros((16, 32), np.float32))
        lhs8 = kernels().replace("shape [%c16, %c16] : view<16x32xf16> -> vector<16xf16>",
                                 "shape [%c16, %c16] : view<16x32xf16> -> vector<8xf16>")
        with self.assertRaisesRegex(LI.Unsupported, "lhs fragment of 8 elements"):
            self.run_k(lhs8, "k_mma", [1], [1, a, buf(np.zeros((16, 32), np.float16)), wb, y])

    def test_bit_counts_at_64_and_1_bit_and_atomic_without_attributes(self):
        class Stub:
            val = staticmethod(lambda tok, env: env[tok])
            bind = staticmethod(lambda op, env, vals: env.__setitem__("out", vals[0]))
        x64 = np.array([-1, -(1 << 63), 0, 6], np.int64)
        for name, ty, x, want in (("scalar.ctpopi", "i64", x64, [64, 1, 0, 2]),
                                  ("scalar.cttzi", "i64", x64, [0, 63, 64, 1]),
                                  ("scalar.ctpopi", "i1", np.array([True, False]), [1, 0]),
                                  ("scalar.cttzi", "i1", np.array([True, False]), [0, 1])):
            env = {"%x": x}
            LI.Launch._bitcount(Stub, LI.Op(["%r"], name, None, f"%x : {ty}", 1), env, None)
            np.testing.assert_array_equal(env["out"].astype(np.int64), want, err_msg=f"{name} {ty}")
        noattr = kernels().replace(" {ordering = relaxed, scope = workgroup} : i32, view<8xi32>", " : i32, view<8xi32>")
        pop, hist = buf(np.zeros(64, np.int32)), buf(np.zeros(8, np.int32))
        self.run_k(noattr, "k_bits", [1], [1, pop, hist])
        self.assertEqual(int(as_(hist, np.int32).sum()), 64)

    def test_scf_for_header_regex_is_linear(self):
        import time
        ok = "%c = [%a to %b step %s](%x = %i : f32) -> (f32) unroll {"
        self.assertTrue(LI.SCF_FOR.match(ok))
        self.assertTrue(LI.SCF_FOR.match("%c = [%a to %b step %s] unroll(4) nounroll {"))
        bad = "%c = [%a to %b step %s] " + "a" * 5000 + " ("
        t0 = time.perf_counter()
        self.assertIsNone(LI.SCF_FOR.match(bad))
        self.assertLess(time.perf_counter() - t0, 0.5)

    def test_unsupported_ops_listed(self):
        mod = LI.Module("kernel.def export(\"k\") @k(%n: index) {\n} launch(%a: buffer) {\n"
                        "  %f = vector.fragment.repack %a : vector<16xf16>\n  kernel.return\n}\n")
        self.assertEqual(LI.unsupported_ops(mod), ["vector.fragment.repack"])


@unittest.skipIf(np is None, "numpy not installed")
class ViewLintTest(unittest.TestCase):
    PROG = """kernel.def export("k_info") @k_info(%t: index) {
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c1, %c1, %c1) : index
} launch(%tokens_arg: index, %info: buffer) {
  %zero = index.constant 0 : offset
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8)] : index
  %iv = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %z = scalar.constant 0 : i32
  view.store %z, %iv[0, 0] : i32, view<[%tokens]x4xi32>
  kernel.return
}
kernel.def export("k_read") @k_read(%t: index) {
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c1, %c1, %c1) : index
} launch(%tokens_arg: index, %info: buffer, %flat: buffer) {
  %zero = index.constant 0 : offset
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8)] : index
  %iv = buffer.view %info[%zero] : buffer -> view<[%tokens]xRECxi32>
  %fv = buffer.view %info[%zero] : buffer -> view<[%tokens]xi32>
  %tag = view.load %iv[0, 0] : view<[%tokens]xRECxi32> -> i32
  kernel.return
}
command.def public @prog() launch(%x: buffer) {
  %t = index.constant 2 : index
  %info = buffer.alloca<global> align(256) %t : buffer
  kernel.launch @k_info[%t](%t, %info) : [index](index, buffer)
  scf.if %c {
    kernel.launch @k_read[%t](%t, %info, %x) : [index](index, buffer, buffer)
  }
  command.return
}
"""

    def test_record_mismatch_found_and_fixed(self):
        bad = view_lint.findings(view_lint.lint(self.PROG.replace("REC", "2")))
        self.assertEqual(len(bad), 1)
        self.assertIn("read as [8] B records, written as [16] B records", bad[0][2][0])
        self.assertIn("@k_read", "\n".join(bad[0][2]))
        self.assertEqual(view_lint.findings(view_lint.lint(self.PROG.replace("REC", "4"))), [])


@unittest.skipIf(np is None, "numpy not installed")
class NpyDiffTest(unittest.TestCase):
    def test_stats(self):
        a = np.array([1.0, 2.0, 3.0], np.float32)
        b = a.copy()
        b[1] = np.nextafter(b[1], np.float32(10))
        s = npy_diff.compare(b, a)
        self.assertEqual((s["not_bitwise_equal"], s["first"], s["max_ulps"]), (1, 1, 1))
        self.assertFalse(s["within_tol"])
        self.assertTrue(npy_diff.compare(b, a, rtol=1e-6)["within_tol"])
        c = npy_diff.compare(np.array([1, 5, -3], np.int8), np.array([1, 4, -3], np.int8))
        self.assertEqual((c["codes_moved"], c["max_code_step"]), (1, 1))
        self.assertEqual(npy_diff.compare(np.array([np.nan], np.float32), np.array([np.nan], np.float32))["max_abs"], 0.0)
        inf = npy_diff.compare(np.array([np.inf, 1], np.float32), np.array([np.inf, 1], np.float32))
        self.assertEqual((inf["max_abs"], inf["within_tol"]), (0.0, True))
        fin = npy_diff.compare(np.array([1.0, -np.inf], np.float32), np.array([np.inf, np.inf], np.float32), rtol=1e-3)
        self.assertFalse(fin["within_tol"])

    def test_ulps_across_zero(self):
        f = np.float32
        tiny = np.array([np.nextafter(f(0), f(1))], f)
        self.assertEqual(int(npy_diff.ulps(-tiny, tiny)[0]), 2)
        self.assertEqual(int(npy_diff.ulps(np.array([-0.0], f), np.array([0.0], f))[0]), 0)
        self.assertEqual(int(npy_diff.ulps(np.array([-1.0], np.float64), np.array([-1.0], np.float64))[0]), 0)
        self.assertEqual(int(npy_diff.ulps(np.array([-1.0], f), np.array([np.nextafter(f(-1), f(0))], f))[0]), 1)

    def test_dirs(self):
        with tempfile.TemporaryDirectory() as d:
            for side, v in (("a", 1.0), ("b", 1.0)):
                os.makedirs(os.path.join(d, side))
                np.save(os.path.join(d, side, "01_x.npy"), np.full(4, v, np.float32))
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(npy_diff.main([os.path.join(d, "a"), os.path.join(d, "b")]), 0)
            self.assertIn("01_x.npy: equal", out.getvalue())
            np.save(os.path.join(d, "a", "02_y.npy"), np.zeros(1, np.float32))
            with redirect_stdout(io.StringIO()) as out:
                npy_diff.main([os.path.join(d, "a"), os.path.join(d, "b")])
            self.assertIn("02_y.npy: only in", out.getvalue())


class BarrierLintTest(unittest.TestCase):
    """view_lint's BARRIER rule (stdlib only: runs in CI): global data handed between lanes across kernel.barrier<workgroup>."""
    K = """kernel.def export("k") @k(%n: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%n_arg: index, %s: buffer, %o: buffer) {
  %origin = index.constant 0 : offset
  %c128 = index.constant 128 : index
  %c255 = index.constant 255 : index
  %l_id = kernel.workitem.id<x> : index
  %l = index.assume %l_id [range(%l_id, 0, 255)] : index
  %sv = buffer.view %s[%origin] : buffer -> view<256xi32>
  %ov = buffer.view %o[%origin] : buffer -> view<256xi32>
  %v = index.cast %l : index to i32
  view.store %v, %sv[%l] : i32, view<256xi32>
  PRE
  kernel.barrier<SPACE> scope(workgroup) ordering(acq_rel)
  POST
  %j0 = index.sub %c255, %l : index
  %j = index.assume %j0 [range(%j0, 0, 255)] : index
  %r = view.load %sv[READ] : view<256xi32> -> i32
  view.store %r, %ov[%l] : i32, view<256xi32>
  kernel.return
}
"""

    def run_k(self, space="workgroup", read="%j", pre="", post="", k=None):
        text = (k or self.K).replace("SPACE", space).replace("READ", read).replace("PRE", pre).replace("POST", post)
        return view_lint.barrier_lint(text)

    def test_cross_wave_read_after_workgroup_barrier(self):
        f = self.run_k()
        self.assertEqual(len(f), 1)
        self.assertIn("BARRIER @k: %s stored", f[0][2][0])

    def test_global_barrier_or_fence_pair_orders(self):
        self.assertEqual(self.run_k("global"), [])
        self.assertEqual(self.run_k(pre="buffer.fence scope(workgroup) ordering(release)",
                                    post="buffer.fence scope(workgroup) ordering(acquire)"), [])
        self.assertEqual(len(self.run_k(pre="buffer.fence scope(workgroup) ordering(release)")), 1)   # release alone

    def test_own_lane_reread_is_not_reported(self):
        self.assertEqual(self.run_k(read="%l"), [])
        self.assertEqual(self.run_k(read="%l_id"), [])   # through index.assume

    W32 = (K.replace("%c256 = index.constant 256 : index\n  kernel.launch.config workgroups(%c1, %c1, %c1) "
                     "workgroup_size(%c256", "%c32 = index.constant 32 : index\n  kernel.launch.config workgroups(%c1, %c1, %c1) "
                     "workgroup_size(%c32").replace("%c255 = index.constant 255", "%c255 = index.constant 31")
           .replace("range(%l_id, 0, 255)", "range(%l_id, 0, 31)").replace("range(%j0, 0, 255)", "range(%j0, 0, 31)"))

    def test_single_subgroup_workgroup_is_not_reported(self):
        # one 32-lane workgroup is one wave: its lanes' global accesses are coherent without a global barrier (topic sdk)
        self.assertIn("workgroup_size(%c32", self.W32)
        self.assertEqual(self.run_k(k=self.W32), [])
        self.assertEqual(self.run_k(k=self.W32, read="0"), [])

    def test_fenced_grid_barrier_two_phases(self):
        # lane 0 arrives (atomic add) and spins (atomic load) on %sync in two phases, fenced release / acquire around the
        # workgroup barriers: atomics on both sides and the fence pair are ordered, so no finding
        phase = """  buffer.fence scope(device) ordering(release)
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  scf.if %first {
    %old_P = view.atomic.rmw<addi> %one, %yv[0] {ordering = acq_rel, scope = device} : i32, view<4xi32> -> i32
    %seen_P = view.atomic.load %yv[0] {ordering = acquire, scope = device} : view<4xi32> -> i32
  }
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  buffer.fence scope(device) ordering(acquire)
"""
        k = self.K.replace("  PRE\n  kernel.barrier<SPACE> scope(workgroup) ordering(acq_rel)\n  POST\n",
                           "  %c0 = index.constant 0 : index\n  %first = index.cmp eq, %l, %c0 : index\n"
                           "  %one = scalar.constant 1 : i32\n  %yv = buffer.view %o[%origin] : buffer -> view<4xi32>\n"
                           + phase.replace("_P", "_1") + phase.replace("_P", "_2"))
        self.assertEqual(self.run_k(k=k), [])
        self.assertEqual(len(self.run_k(k=k.replace("  buffer.fence scope(device) ordering(release)\n", ""))), 1)

    def test_unfenced_first_barrier_then_fenced_pair(self):
        k = self.K.replace("  PRE\n", "  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"
                           "  buffer.fence scope(workgroup) ordering(release)\n")
        self.assertEqual(self.run_k(k=k, post="buffer.fence scope(workgroup) ordering(acquire)"), [])
        self.assertEqual(len(self.run_k(k=k)), 1)

    def test_only_affine_workitem_indices_are_own(self):
        own = self.K.replace("  %v = index.cast %l", "  %q0 = index.mul %l, %c128 : index\n  %q1 = index.add %q0, %c255 : index\n"
                             "  %v = index.cast %l").replace("view<256xi32>", "view<65536xi32>")
        self.assertEqual(self.run_k(k=own.replace("%sv[%l]", "%sv[%q1]", 1), read="%q1"), [])   # 255 + 128 id
        for expr in ("%q0 = index.rem %l, %c128 : index", "%q0 = kernel.subgroup.lane_id : index",
                     "%q0 = index.div %l, %c128 : index"):
            k = self.K.replace("  %v = index.cast %l", "  " + expr + "\n  %v = index.cast %l").replace(
                "%sv[%l]", "%sv[%q0]", 1)
            self.assertEqual(len(self.run_k(k=k, read="%q0")), 1, expr)

    def test_barrier_in_a_helper_without_buffer_arguments(self):
        helper = ('func.def inline @sync() -> () {\n  kernel.barrier<SP> scope(workgroup) ordering(acq_rel)\n'
                  '  func.return\n}\n')
        k = self.K.replace("  kernel.barrier<SPACE> scope(workgroup) ordering(acq_rel)\n", "  func.call @sync() : () -> ()\n")
        self.assertEqual(len(self.run_k(k=helper.replace("SP", "workgroup") + k)), 1)
        self.assertEqual(self.run_k(k=helper.replace("SP", "global") + k), [])

    def test_uniform_address_and_atomics_are_reported(self):
        self.assertEqual(len(self.run_k(read="0")), 1)   # lane 0's word read by every lane
        k = self.K.replace("%r = view.load %sv[READ] : view<256xi32> -> i32",
                           "%one = scalar.constant 1 : i32\n  %r = view.atomic.rmw<ori> %one, %sv[%j] "
                           "{ordering = relaxed, scope = device} : i32, view<256xi32> -> i32")
        self.assertEqual(len(self.run_k(k=k)), 1)

    def test_loop_carried(self):
        k = self.K.replace("  view.store %v, %sv[%l] : i32, view<256xi32>\n", "").replace(
            "  %r = view.load %sv[READ] : view<256xi32> -> i32\n  view.store %r, %ov[%l] : i32, view<256xi32>\n",
            "  %c0 = index.constant 0 : index\n  %c2 = index.constant 2 : index\n"
            "  scf.for %it = [%c0 to %c2 step %c1] {\n    %r = view.load %sv[%j] : view<256xi32> -> i32\n"
            "    view.store %r, %ov[%l] : i32, view<256xi32>\n    view.store %v, %sv[%l] : i32, view<256xi32>\n  }\n")
        k = k.replace("kernel.barrier<SPACE> scope(workgroup) ordering(acq_rel)\n  POST\n", "").replace(
            "    %r = view.load", "    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n    %r = view.load")
        self.assertEqual(len(self.run_k(k=k)), 1)

    def test_lds_and_subgroup_barriers_ignored(self):
        lds = self.K.replace("%sv = buffer.view %s[%origin]", "%sl = buffer.alloca<workgroup> align(16) %b : buffer\n"
                             "  %sv = buffer.view %sl[%origin]").replace("%origin = index.constant 0 : offset",
                                                                         "%origin = index.constant 0 : offset\n"
                                                                         "  %b = index.constant 1024 : offset")
        self.assertEqual(self.run_k(k=lds), [])
        self.assertEqual(self.run_k(k=self.K.replace("scope(workgroup) ordering", "scope(subgroup) ordering")), [])

    def test_closing_braces_on_one_line_parse(self):
        k = self.K.replace("  %j0 = index.sub", "  scf.if %w {\n  scf.if %w {\n  }  }\n  %j0 = index.sub").replace(
            "%c128 = index.constant 128 : index", "%c128 = index.constant 128 : index\n  %w = index.cmp ult, %l, %c128 : index")
        self.assertEqual(len(self.run_k(k=k)), 1)


class ViewLintNoNumpyTest(unittest.TestCase):
    def test_imports_without_numpy(self):
        import subprocess
        code = ("import sys; sys.modules['numpy'] = None; sys.path.insert(0, %r); import view_lint; "
                "print(len(view_lint.findings(view_lint.lint(''))))" % KD)
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "0"), r.stderr)


if __name__ == "__main__":
    unittest.main()
