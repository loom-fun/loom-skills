"""conc_lint.py (static race check of command.concurrent regions): synthetic IR, no GPU, no Loom install."""
import io
import contextlib
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "skills", "loom-optimize"))
import conc_lint  # noqa: E402

KERNELS = """
kernel.def export("k_state_read") @k_state_read(%n: index) {
  kernel.launch.config workgroups(%n, %n, %n) workgroup_size(%n, %n, %n) : index
} launch(%n_arg: index, %state: buffer, %out: buffer) {
  %z = index.constant 0 : offset
  %sv = buffer.view %state[%z] : buffer -> view<[%n_arg]xf32>
  %ov = buffer.view %out[%z] : buffer -> view<[%n_arg]xf32>
  %x = view.load %sv[%n_arg] : view<[%n_arg]xf32>
  view.store %x, %ov[%n_arg] : f32, view<[%n_arg]xf32>
  kernel.return
}
kernel.def export("k_state_commit") @k_state_commit(%n: index) {
  kernel.launch.config workgroups(%n, %n, %n) workgroup_size(%n, %n, %n) : index
} launch(%n_arg: index, %state: buffer, %src: buffer) {
  %z = index.constant 0 : offset
  %sv = buffer.view %state[%z] : buffer -> view<[%n_arg]xf32>
  %iv = buffer.view %src[%z] : buffer -> view<[%n_arg]xf32>
  %old = view.load %sv[%n_arg] : view<[%n_arg]xf32>
  %x = view.load %iv[%n_arg] : view<[%n_arg]xf32>
  view.store %x, %sv[%n_arg] : f32, view<[%n_arg]xf32>
  kernel.return
}
kernel.def export("k_copy") @k_copy(%n: index) {
  kernel.launch.config workgroups(%n, %n, %n) workgroup_size(%n, %n, %n) : index
} launch(%n_arg: index, %a: buffer, %b: buffer) {
  %z = index.constant 0 : offset
  %av = buffer.view %a[%z] : buffer -> view<[%n_arg]xf32>
  %bv = buffer.view %b[%z] : buffer -> view<[%n_arg]xf32>
  %x = view.load %av[%n_arg] : view<[%n_arg]xf32>
  view.store %x, %bv[%n_arg] : f32, view<[%n_arg]xf32>
  kernel.return
}
func.def inline @f_store(%dst: buffer, %i: index, %x: f32) {
  %z = index.constant 0 : offset
  %dv = buffer.view %dst[%z] : buffer -> view<[%i]xf32>
  view.store %x, %dv[%i] : f32, view<[%i]xf32>
}
kernel.def export("k_via_func") @k_via_func(%n: index) {
  kernel.launch.config workgroups(%n, %n, %n) workgroup_size(%n, %n, %n) : index
} launch(%n_arg: index, %state: buffer) {
  %c = arith.constant 1.0 : f32
  func.call @f_store(%state, %n_arg, %c) : (buffer, index, f32) -> ()
  kernel.return
}
template.def<@sel_commit> target(@gfx) @sel_commit_t(%n: index, %state: buffer, %src: buffer) {
  kernel.launch @k_state_commit[%n](%n, %state, %src) : [index](index, buffer, buffer)
}
"""


def command(body):
    return KERNELS + "command.def public @advance() launch(%n: index, %state: buffer, %a: buffer, %b: buffer, %c: buffer, %d: buffer) {\n" \
        + body + "  command.return\n}\n"


READ = "kernel.launch @k_state_read[%n](%n, %state, %a) : [index](index, buffer, buffer)\n"
COMMIT = "kernel.launch @k_state_commit[%n](%n, %state, %b) : [index](index, buffer, buffer)\n"
COPY = "kernel.launch @k_copy[%n](%n, %c, %d) : [index](index, buffer, buffer)\n"


def lint(text, **kw):
    return conc_lint.lint_text(text, **kw)


class ConcLintTest(unittest.TestCase):
    def test_reader_and_writer_in_one_if_arm_of_a_concurrent_region_is_an_error(self):
        # The escaped bug's shape: the ordered pair sits in one scf.if arm; command.concurrent still orders nothing.
        rep, code = lint(command("  command.concurrent {\n    " + COPY + "    scf.if %g {\n      " + READ + "      " + COMMIT
                                 + "    } else {\n    }\n  }\n"))
        self.assertEqual(code, 1)
        self.assertEqual([(e["a"], e["b"], e["buffer"]) for e in rep["errors"]], [("k_state_read", "k_state_commit", "%state")])

    def test_command_serial_orders_the_pair(self):
        rep, code = lint(command("  command.concurrent {\n    " + COPY + "    scf.if %g {\n      command.serial {\n        " + READ
                                 + "        " + COMMIT + "      }\n    } else {\n    }\n  }\n"))
        self.assertEqual(code, 0)
        self.assertEqual(rep["errors"], [])

    def test_direct_children_race(self):
        rep, code = lint(command("  command.concurrent {\n    " + READ + "    " + COMMIT + "  }\n"))
        self.assertEqual(code, 1)

    def test_alternative_branches_never_race(self):
        rep, code = lint(command("  command.concurrent {\n    scf.if %g {\n      " + READ + "    } else {\n      " + COMMIT + "    }\n  }\n"))
        self.assertEqual((code, rep["errors"]), (0, []))

    def test_outside_any_concurrent_region_is_ordered(self):
        rep, code = lint(command("  " + READ + "  " + COMMIT))
        self.assertEqual((code, rep["errors"]), (0, []))

    def test_disjoint_buffers_are_fine(self):
        rep, code = lint(command("  command.concurrent {\n    " + READ + "    " + COPY + "  }\n"))
        self.assertEqual((code, rep["errors"], rep["warnings"]), (0, [], []))

    def test_two_writers_of_one_buffer_warn_but_pass(self):
        # Partitioned writes (different offsets of one arena) are a common idiom the lint cannot prove disjoint.
        c2 = COMMIT.replace("%b)", "%c)")
        rep, code = lint(command("  command.concurrent {\n    " + COMMIT + "    " + c2 + "  }\n"))
        self.assertEqual((code, rep["errors"]), (0, []))
        self.assertEqual([w["kind"] for w in rep["warnings"]], ["RMW"])

    def test_writes_are_followed_through_func_calls(self):
        via = "kernel.launch @k_via_func[%n](%n, %state) : [index](index, buffer)\n"
        rep, code = lint(command("  command.concurrent {\n    " + READ + "    " + via + "  }\n"))
        self.assertEqual(code, 1)
        self.assertEqual(rep["errors"][0]["b"], "k_via_func")

    def test_templates_resolve_to_their_kernel(self):
        tapply = "template.apply<@sel_commit>(%n, %state, %b) : (index, buffer, buffer)\n"
        rep, code = lint(command("  command.concurrent {\n    " + READ + "    " + tapply + "  }\n"))
        self.assertEqual(code, 1)

    def test_select_alias_is_followed(self):
        body = "  %s = scf.select %g, %state, %c : buffer\n  command.concurrent {\n    " + READ + "    " \
            + COMMIT.replace("%state, %b", "%s, %b") + "  }\n"
        rep, code = lint(command(body))
        self.assertEqual(code, 1)

    def test_subview_overlap_is_a_warning(self):
        body = "  %z = index.constant 0 : offset\n  %sub = buffer.view %state[%z] : buffer -> buffer\n  command.concurrent {\n    " \
            + READ + "    " + COMMIT.replace("%state, %b", "%sub, %b") + "  }\n"
        rep, code = lint(command(body))
        self.assertEqual((code, rep["errors"]), (0, []))
        self.assertTrue(rep["warnings"] and rep["warnings"][0]["may_alias"])

    def test_unknown_kernel_cannot_be_proven(self):
        unk = "kernel.launch @k_missing[%n](%n, %state) : [index](index, buffer)\n"
        rep, code = lint(command("  command.concurrent {\n    " + READ + "    " + unk + "  }\n"))
        self.assertEqual(code, 2)
        rep, code = lint(command("  command.concurrent {\n    " + READ + "    " + unk + "  }\n"), allow_unknown=True)
        self.assertEqual(code, 0)

    def test_nested_concurrent_inside_serial_is_unordered(self):
        body = "  command.serial {\n    command.concurrent {\n      " + READ + "      " + COMMIT + "    }\n  }\n"
        self.assertEqual(lint(command(body))[1], 1)

    def test_structure_note(self):
        rep, _ = lint(command("  command.concurrent {\n    scf.if %g {\n      " + COPY + "      " + READ + "    } else {\n    }\n  }\n"),
                      structure=True)
        self.assertEqual([s["launches"] for s in rep["structure"]], [["k_copy", "k_state_read"]])

    def test_cli_reads_a_package_dir_and_writes_json(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "program"))
            with open(os.path.join(d, "program", "llm.loom"), "w") as f:
                f.write(command("  command.concurrent {\n    " + READ + "    " + COMMIT + "  }\n"))
            out = os.path.join(d, "r.json")
            with contextlib.redirect_stdout(io.StringIO()) as s:
                code = conc_lint.main([d, "--json", out])
            self.assertEqual(code, 1)
            self.assertIn("FAIL", s.getvalue())
            with open(out) as f:
                rep = json.load(f)
            self.assertEqual(len(rep["errors"]), 1)
            self.assertEqual(rep["errors"][0]["a_line"].split(":")[0], "llm.loom")


if __name__ == "__main__":
    unittest.main()
