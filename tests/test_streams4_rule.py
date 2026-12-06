"""Methodology rule 4 in the fleet tools: llama.cpp's drafted 4-slot load is "not supported" only on llama.cpp's own refusal (a fixed reason
on the card), a diagnostic step never holds a card, the preset's drafting gate picking the slower load is a reported finding, and the
4-stream depth is the one of the program set each GPU's preset serves."""
import json
import os
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "fleet"))
sys.path.insert(0, os.path.join(ROOT, "skills", "loom-benchmark", "scripts", "card"))
import make_info  # noqa: E402
import regen  # noqa: E402


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text if isinstance(text, str) else json.dumps(text))


class Streams4(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d, True)

    def test_drafted_c4_unsupported_only_on_a_refusal(self):
        self.assertIsNone(regen.drafted_c4(self.d, "rocm"))   # not run
        write(os.path.join(self.d, "llamacpp_args-rocm.txt"), "-np 4 --spec-type draft-mtp")
        write(os.path.join(self.d, "llamacpp_start-rocm.log"), "ggml_cuda: out of memory allocating 4096 MiB\n")
        self.assertIsNone(regen.drafted_c4(self.d, "rocm"))   # an OOM is an error: not measured, never "not supported"
        write(os.path.join(self.d, "llamacpp_start-rocm.log"), "main: speculative decoding is not supported with n_parallel > 1\n")
        self.assertEqual(regen.drafted_c4(self.d, "rocm"), "unsupported:" + regen.MULTISLOT_DRAFT_REASON)   # a fixed text, no log line
        write(os.path.join(self.d, "c4_llamacpp-rocm_n0.txt"), '{"agg_tps": 85.0}\n')
        self.assertEqual(regen.drafted_c4(self.d, "rocm"), os.path.join(self.d, "c4_llamacpp-rocm_n0.txt"))

    def test_diagnostic_steps_never_hold(self):
        write(os.path.join(self.d, "summary.json"), {"results": {"perf:card:1": "ok", "func:card": "pass", "ktest:card": "PASS",
                                                                 "c4:card": "card c4 median 190", "c4:nodraft": "ERROR: oom",
                                                                 "llamac4@rocm": "ERROR: server exited", "llamac4@rocm.nodraft": "x c4 median 116"}})
        decision, notes = regen.card_mode_verdict(self.d, {})
        self.assertEqual(decision, "promote")
        self.assertEqual(len(notes), 2)
        self.assertTrue(regen.diagnostic_step("llamac4@vulkan") and not regen.diagnostic_step("llamac4@vulkan.perslot.nodraft"))

    def test_gate_finding(self):
        p, n = os.path.join(self.d, "p.txt"), os.path.join(self.d, "n.txt")
        write(p, '{"agg_tps": 150.0}\n')
        write(n, '{"agg_tps": 160.0}\n')
        self.assertIn("slower 4-stream load", make_info.gate_finding(p, n, 0.04))
        self.assertIsNone(make_info.gate_finding(n, p, 0.04))
        self.assertIsNone(make_info.gate_finding(p, os.path.join(self.d, "absent.txt"), 0.04))

    def test_streams4_depth_per_gpu(self):
        write(os.path.join(self.d, "model.json"), {"presets": {"chat": {"programs": "source", "execution": {"draft_depth": 3}},
                                                              "chat-r9700": {"programs": "r9700", "execution": {"draft_depth": 2}}}})
        write(os.path.join(self.d, "llm_config_r9700.json"), {})
        strix = {"resolved": {"choices": {"draft.gate.occ_depth": {"value": 1}}}}
        self.assertEqual(make_info.streams4_depth(strix, ("mtp", 3), self.d, "strix-halo"), 1)
        self.assertEqual(make_info.streams4_depth(strix, ("mtp", 3), self.d, "radeon-r9700"), 2)   # its own set has no occupancy depth


if __name__ == "__main__":
    unittest.main()
