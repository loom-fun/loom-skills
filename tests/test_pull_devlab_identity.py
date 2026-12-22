"""pull_devlab.py --identity: the device of a devlab-perf job is the one its runner had, not a default."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/loom-benchmark/scripts/card"))
import pull_devlab  # noqa: E402

R9, STRIX = "ephemeral-devlab-sm-01-01-r9700s-2-157150476467", "X2-LA03-S03-D01"


class Identity(unittest.TestCase):
    def job(self, runner, device=None):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        Path(d.name, "runner.txt").write_text(runner + "\n")
        if device:
            Path(d.name, "device.txt").write_text(device + "\n")
        return d.name

    def test_the_job_names_its_device(self):
        for runner, device, gpu, want in ((STRIX, None, None, "strix-halo"), (STRIX, "strix-halo", None, "strix-halo"),
                                          (R9, None, None, "radeon-r9700"), (R9, "radeon-r9700", "radeon-r9700", "radeon-r9700"),
                                          ("X9", "radeon-r9700", None, "radeon-r9700"), ("X9", None, "radeon-r9700", "radeon-r9700")):
            with self.subTest(runner=runner, device=device, gpu=gpu):
                self.assertEqual(pull_devlab.job_gpu(self.job(runner, device), gpu), want)
        device, _ = pull_devlab.perf_identity(self.job(R9))
        self.assertIn("R9700S", device["gpu"])
        self.assertNotIn("Strix Halo", str(device))
        self.assertIn("Strix Halo", str(pull_devlab.perf_identity(self.job(STRIX))[0]))

    def test_a_contradicting_gpu_is_refused(self):
        with self.assertRaises(SystemExit):
            pull_devlab.job_gpu(self.job(R9), "strix-halo")


if __name__ == "__main__":
    unittest.main()
