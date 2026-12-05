"""gen_qsa Geo.inv_freq: the RoPE frequencies are host-independent. Each power is taken in f64 and rounded once to f32
(llama.cpp / glibc powf), equal to a reference computed independently with 60-digit decimal arithmetic, and no float32
np.power is on the path (numpy's f32 power differs by 1 ulp between hosts)."""
import ast
import sys
import unittest
from decimal import Decimal, getcontext
from fractions import Fraction
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STARTER = ROOT / "skills/loom-port-llm/starter"
sys.path.insert(0, str(STARTER))

import formats  # noqa: E402
import gen_qsa  # noqa: E402


def round_f32(x):
    """x (a Fraction) rounded once to the nearest f32 (ties to even), exactly."""
    c = np.float32(float(x))
    cands = [c, np.nextafter(c, np.float32(-np.inf)), np.nextafter(c, np.float32(np.inf))]
    return min(cands, key=lambda v: (abs(Fraction(float(v)) - x), int(v.view(np.uint32)) & 1))


def reference(theta, rd):
    """powf(powf(base, -2/n_dims), i) with exact-enough decimal powers, f32 inputs, each result rounded once to f32."""
    getcontext().prec = 60
    d = lambda v: Decimal(Fraction(float(v)).numerator) / Decimal(Fraction(float(v)).denominator)
    ts = round_f32(Fraction(d(np.float32(theta)) ** d(np.float32(-2.0 / rd))))
    return [round_f32(Fraction(d(ts) ** i)) for i in range(rd // 2)]


CASES = [(1e7, 64), (1e6, 128), (10000.0, 128), (1e7, 32), (5e5, 64), (1e4, 64), (1e6, 64), (1e7, 128), (160000.0, 96)]


def geo(theta, rd):
    g = gen_qsa.Geo.__new__(gen_qsa.Geo)
    g.THETA, g.RD = float(theta), rd
    return g


class QsaRopeHostIndependent(unittest.TestCase):
    def test_equals_independent_reference(self):
        for theta, rd in CASES:
            got = geo(theta, rd).inv_freq()
            ref = reference(theta, rd)
            self.assertEqual(len(got), rd // 2)
            for i, (a, b) in enumerate(zip(got, ref)):
                self.assertIsInstance(a, np.float32)
                self.assertEqual(a.view(np.uint32), b.view(np.uint32), f"theta {theta} rd {rd} pair {i}")

    def test_pinned_golden_values(self):
        """Fixed values (checked against 60-digit decimal pow in test_lift_context_cap), so a host that disagrees fails here."""
        sys.path.insert(0, str(ROOT / "tests"))
        from test_lift_context_cap import PINNED_1E7_64
        self.assertEqual([float(v) for v in geo(1e7, 64).inv_freq()], PINNED_1E7_64)

    def test_same_as_the_shared_helper(self):
        for theta, rd in CASES:
            self.assertEqual([float(v) for v in geo(theta, rd).inv_freq()], formats.rope_inv_freq_f32(theta, rd))

    def test_no_float32_power(self):
        """numpy's power is never called: it would be the f32 loop whose last bit depends on the host."""
        with mock.patch.object(np, "power", side_effect=AssertionError("np.power on the RoPE path")), \
                mock.patch.object(np, "float_power", side_effect=AssertionError("np.float_power")):
            for theta, rd in CASES:
                geo(theta, rd).inv_freq()
                formats.rope_inv_freq_f32(theta, rd)

    def test_no_numpy_power_in_the_sources(self):
        """No np.power / np.float32 ** on the RoPE constants of the kernel generators."""
        for name in ("gen_qsa.py", "formats.py", "gen_llm.py"):
            tree = ast.parse((STARTER / name).read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr in ("power", "float_power") and getattr(node.value, "id", "") in ("np", "numpy"):
                    self.fail(f"{name}:{node.lineno}: np.{node.attr}")
                if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow) and isinstance(node.left, ast.Call) \
                        and ast.unparse(node.left.func) in ("np.float32", "numpy.float32"):
                    self.fail(f"{name}:{node.lineno}: float32 ** (a numpy f32 power)")


if __name__ == "__main__":
    unittest.main()
