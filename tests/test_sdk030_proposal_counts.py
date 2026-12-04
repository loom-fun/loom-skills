"""SDK 0.3.0 proposal-count migration of a generated speculative package (skills/loom-migrate/scripts/sdk030_proposal_counts.py)."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skills/loom-migrate/scripts"))
import sdk030_proposal_counts as migration  # noqa: E402

ARGS = "%control_state: buffer, %progress: buffer"
CALL = "  func.call @publish_epoch(%control_state, %progress) : (buffer, buffer)"
SERVICE = f"""func.decl @publish_epoch({ARGS})

func.def public @text_publish_epoch_v1({ARGS}) {{
{CALL}
  func.return
}}

func.def public @sequence_publish_epoch_v1({ARGS}) {{
{CALL}
  func.return
}}
"""
VERIFIER = f"func.def @g_spec_accept() {{\n{migration.EMITTED}\n}}\n"


def package(folder, verifier):
    pkg = Path(folder)
    (pkg / "program").mkdir()
    (pkg / "llm_config.json").write_text(json.dumps({"draft": {"kind": "dflash"}}))
    (pkg / "program/llm.loom").write_text(verifier)
    (pkg / "program/control.loom").write_text("func.def @plain_publish_epoch() {\n}\n")
    (pkg / "program/service.loom").write_text(SERVICE)
    return pkg


class ProposalCountTests(unittest.TestCase):
    def test_generated_package_gets_the_verifier_count_and_the_counted_publisher(self):
        with tempfile.TemporaryDirectory() as folder:
            pkg = package(folder, VERIFIER)
            migration.migrate(pkg)
            verifier, service = ((pkg / "program" / name).read_text() for name in ("llm.loom", "service.loom"))
        self.assertEqual(verifier.count(migration.COUNT), 1)
        self.assertEqual(service.count("%proposal_counts: buffer) {"), 2)

    def test_verifier_that_already_counts_migrates_only_the_publisher(self):
        counted = VERIFIER.replace(migration.EMITTED, migration.EMITTED + migration.COUNT)
        with tempfile.TemporaryDirectory() as folder:
            pkg = package(folder, counted)
            migration.migrate(pkg)
            verifier, service, control = ((pkg / "program" / name).read_text()
                                          for name in ("llm.loom", "service.loom", "control.loom"))
            migration.migrate(pkg)   # a migrated package is left as it is
            self.assertEqual((pkg / "program/service.loom").read_text(), service)
        self.assertEqual(verifier, counted)
        self.assertEqual(service.count("func.call @publish_epoch_pc("), 2)
        self.assertIn("@publish_epoch_pc(", control)


if __name__ == "__main__":
    unittest.main()


class KitGateTests(unittest.TestCase):
    def test_build_applies_it_to_drafted_packages_on_a_03_pin(self):
        sys.path[:0] = [str(ROOT / "skills/loom-port-llm/starter"), str(ROOT / "skills/loom-port-llm/starter/draft")]
        import kit_source
        import proposal_counts
        at_least = kit_source.sdk_tools().sdk_at_least
        for draft, sdk, want in [({"kind": "dflash"}, kit_source.sdk_pin(), True), ({"kind": "mtp"}, {"hrx_loom": "0.3.1"}, True),
                                 ({"kind": "assist"}, {"hrx_loom": "0.4.0rc1"}, True), (None, {"hrx_loom": "0.3.1"}, False),
                                 ({"kind": "ngram"}, {"hrx_loom": "0.3.1"}, False), ({"kind": "dflash"}, {"hrx_loom": "0.2.0"}, False)]:
            self.assertEqual(proposal_counts.wanted(draft, sdk, at_least), want, (draft, sdk))
        self.assertIn("proposal_counts.wanted(DRAFT, sdk_pin(), sdk_tools().sdk_at_least)",
                      (ROOT / "skills/loom-port-llm/starter/build.py").read_text())
