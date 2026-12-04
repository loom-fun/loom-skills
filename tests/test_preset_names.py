"""Device preset names: `<base>-<gfx>[-<N>gb]` for a preset created now, and the names published cards carry (`<base>-r9700`, `<base>-16gb`) still read."""
import copy
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "skills/loom-kb", ROOT / "skills/loom-benchmark/scripts/card"):
    sys.path.insert(0, str(p))
import card_lib  # noqa: E402
import registry  # noqa: E402

R9, G16, STRIX, G1150, G1152, RX = "radeon-r9700", "gfx1201-16gb", "strix-halo", "gfx1150", "gfx1152", "radeon-rx7900xtx"
NEW = {STRIX: "-gfx1151", R9: "-gfx1201-32gb", G16: "-gfx1201-16gb", G1150: "-gfx1150", G1152: "-gfx1152", RX: "-gfx1100-24gb"}
OLD = {R9: "-r9700", G16: "-16gb", RX: "-rx7900xtx"}


def model(*names):
    ex = {"rows": 2, "context_capacity": 40960, "prefill_capacity": 1024}
    return {"presets": {n: {"service": "chat", "variant": "gguf", "programs": "source", "execution": dict(ex)} for n in names}}


class Derivation(unittest.TestCase):
    def test_every_device_has_gfx_and_memory_class_in_its_suffix(self):
        for key, dev in registry.devices().items():
            mem = f"-{dev['memory'].split()[0]}gb" if dev.get("memory") else ""
            self.assertEqual(dev["preset_suffix"], f"-{dev['gfx']}{mem}", key)

    def test_the_names(self):
        self.assertEqual({k: d["preset_suffix"] for k, d in registry.devices().items()}, NEW)

    def test_device_json_does_not_spell_the_suffix_out(self):
        for key, dev in registry.devices().items():
            self.assertNotIn("preset_suffix", registry._load(*dev["path"].split(os.sep), "device.json"), key)

    def test_strix_halo_is_unified_memory_so_has_no_memory_part(self):
        self.assertEqual(registry.device(STRIX)["preset_suffix"], "-gfx1151")
        self.assertEqual(registry.preset_suffixes(STRIX), ["-gfx1151"])

    def test_the_two_gfx1201_memory_classes_differ_by_memory_only(self):
        self.assertEqual((NEW[R9], NEW[G16]), ("-gfx1201-32gb", "-gfx1201-16gb"))
        self.assertEqual(registry.device(R9)["gfx"], registry.device(G16)["gfx"])

    def test_the_rule(self):
        self.assertEqual(registry.preset_suffix({"gfx": "gfx1201", "memory": "32 GB"}), "-gfx1201-32gb")
        self.assertEqual(registry.preset_suffix({"gfx": "gfx1201", "memory": "16 GB"}), "-gfx1201-16gb")
        self.assertEqual(registry.preset_suffix({"gfx": "gfx1150", "memory": None}), "-gfx1150")

    def test_no_suffix_ends_with_another(self):
        suffixes = [d["preset_suffix"] for d in registry.devices().values()]   # base_preset strips the current ones only
        for a in suffixes:
            for b in suffixes:
                self.assertTrue(a == b or not a.endswith(b), (a, b))

    def test_no_name_belongs_to_two_devices(self):
        seen = {}
        for key in registry.devices():
            for s in registry.preset_suffixes(key):
                self.assertNotIn(s, seen, f"{s} of {key} and {seen.get(s)}")
                seen[s] = key

    def test_legacy_suffixes_are_the_names_published_before_the_rule(self):
        got = {k: d["legacy_preset_suffixes"] for k, d in registry.devices().items() if d["legacy_preset_suffixes"]}
        self.assertEqual(got, {k: [v] for k, v in OLD.items()})
        for key, old in OLD.items():
            self.assertEqual(registry.preset_suffixes(key), [NEW[key], old])

    def test_card_lib_rows_carry_the_current_suffix(self):
        for key, suffix in NEW.items():
            self.assertEqual(card_lib.GPUS[key]["preset_suffix"], suffix)


class Lookup(unittest.TestCase):
    def test_current_name(self):
        self.assertEqual(registry.device_preset(["chat", "chat-gfx1201-32gb"], R9), "chat-gfx1201-32gb")
        self.assertEqual(registry.device_preset(["chat", "chat-gfx1201-32gb", "chat-gfx1201-16gb"], G16), "chat-gfx1201-16gb")

    def test_published_names(self):
        self.assertEqual(registry.device_preset(["chat", "chat-r9700"], R9), "chat-r9700")
        self.assertEqual(registry.device_preset(["chat", "chat-r9700", "chat-16gb"], G16), "chat-16gb")
        self.assertIsNone(registry.device_preset(["chat", "chat-r9700"], G16))   # the R9700's preset is not the 16 GB class's

    def test_the_current_name_wins_over_a_published_one(self):
        self.assertEqual(registry.device_preset(["chat", "chat-r9700", "chat-gfx1201-32gb"], R9), "chat-gfx1201-32gb")

    def test_none_without_a_preset_of_its_own(self):
        self.assertIsNone(registry.device_preset(["chat"], R9))
        self.assertIsNone(registry.device_preset(["chat", "chat-gfx1201-32gb"], STRIX))
        self.assertIsNone(registry.device_preset([], R9))

    def test_strix_halo_preset_when_the_package_names_it(self):
        self.assertEqual(registry.device_preset(["chat", "chat-gfx1151"], STRIX), "chat-gfx1151")

    def test_a_package_whose_default_preset_is_named_after_a_device(self):
        names = ["chat-gfx1151", "chat-gfx1201-32gb", "chat-gfx1201-16gb"]
        self.assertEqual(registry.base_preset(names), "chat")
        self.assertEqual([registry.device_preset(names, d) for d in (STRIX, R9, G16, G1150)],
                         ["chat-gfx1151", "chat-gfx1201-32gb", "chat-gfx1201-16gb", None])

    def test_a_package_for_one_device_with_every_preset_named_after_it(self):   # loom-fun/SenseNova-U1.6-MoT-loom
        names = ["image-1mp-gfx1201-32gb", "edit-1mp-gfx1201-32gb", "chat-gfx1201-32gb"]
        self.assertEqual(registry.base_preset(names), "image-1mp")
        self.assertEqual(registry.device_preset(names, R9), "image-1mp-gfx1201-32gb")

    def test_base_preset(self):
        self.assertEqual(registry.base_preset(["chat"]), "chat")
        self.assertEqual(registry.base_preset(["chat-q8", "chat-q8-gfx1150"]), "chat-q8")
        self.assertEqual(registry.base_preset(["chat-q8-gfx1150"]), "chat-q8")
        self.assertEqual(registry.base_preset(["chat", "chat-r9700"]), "chat")
        self.assertIsNone(registry.base_preset([]))

    def test_the_base_is_the_first_preset_whatever_its_name(self):
        self.assertEqual(registry.device_preset(["chat-q8", "chat-q8-gfx1201-32gb"], R9), "chat-q8-gfx1201-32gb")
        self.assertEqual(registry.device_preset(["chat-q8", "chat-q8-r9700"], R9), "chat-q8-r9700")
        self.assertIsNone(registry.device_preset(["chat-q8", "chat-gfx1201-32gb"], R9))

    def test_a_presets_dict_works_like_a_list(self):
        self.assertEqual(registry.device_preset(model("chat", "chat-gfx1150")["presets"], G1150), "chat-gfx1150")


class CardLib(unittest.TestCase):
    def test_a_new_preset_gets_the_current_name(self):
        self.assertEqual(card_lib.gpu_preset_name(["chat"], R9), "chat-gfx1201-32gb")
        self.assertEqual(card_lib.gpu_preset_name(model("chat"), G16), "chat-gfx1201-16gb")
        self.assertEqual(card_lib.gpu_preset_name(["chat-q8"], G1150), "chat-q8-gfx1150")

    def test_an_existing_preset_keeps_its_name(self):
        self.assertEqual(card_lib.gpu_preset_name(model("chat", "chat-r9700"), R9), "chat-r9700")
        self.assertEqual(card_lib.gpu_preset_name(model("chat", "chat-r9700", "chat-16gb"), G16), "chat-16gb")

    def test_with_gpu_preset_updates_a_published_preset_in_place(self):
        m = model("chat", "chat-r9700")
        got = card_lib.with_gpu_preset(m, {"prefill_capacity": 2048}, R9)
        self.assertEqual(list(got["presets"]), ["chat", "chat-r9700"])
        self.assertEqual(got["presets"]["chat-r9700"]["execution"]["prefill_capacity"], 2048)
        self.assertEqual(got["presets"]["chat"], m["presets"]["chat"])
        self.assertEqual(card_lib.with_gpu_preset(got, {"prefill_capacity": 2048}, R9), got)

    def test_with_gpu_preset_adds_the_current_name_when_there_is_none(self):
        got = card_lib.with_gpu_preset(model("chat"), {"prefill_capacity": 2048}, R9)
        self.assertEqual(list(got["presets"]), ["chat", "chat-gfx1201-32gb"])

    def test_with_device_preset_builds_on_the_published_preset_of_another_device(self):
        m = model("chat", "chat-r9700")
        m["presets"]["chat-r9700"]["execution"]["prefill_capacity"] = 4096
        base = registry.device_preset(m["presets"], R9)
        got = card_lib.with_device_preset(m, G16, {"context_capacity": 18432}, base)
        self.assertEqual(list(got["presets"]), ["chat", "chat-r9700", "chat-gfx1201-16gb"])
        self.assertEqual(got["presets"]["chat-gfx1201-16gb"]["execution"]["prefill_capacity"], 4096)

    def test_quick_start_preset(self):
        def facts(*names):
            return {"presets": list(names), "preset": names[0] if len(names) > 1 else None}
        self.assertEqual(card_lib.gpu_preset(facts("chat", "chat-gfx1201-32gb"), R9), "chat-gfx1201-32gb")
        self.assertEqual(card_lib.gpu_preset(facts("chat", "chat-r9700"), R9), "chat-r9700")
        self.assertEqual(card_lib.gpu_preset(facts("chat", "chat-16gb"), G16), "chat-16gb")
        self.assertEqual(card_lib.gpu_preset(facts("chat", "chat-r9700"), G16), "chat")   # no preset of its own: the default
        self.assertEqual(card_lib.gpu_preset(facts("chat", "chat-gfx1201-32gb"), STRIX), "chat")
        self.assertEqual(card_lib.gpu_preset(facts("chat", "chat-gfx1151"), STRIX), "chat-gfx1151")
        self.assertIsNone(card_lib.gpu_preset(facts("chat"), R9))                         # a single-preset card

    def test_a_card_named_after_every_device_is_read_for_every_device(self):
        f = {"presets": ["chat-gfx1151", "chat-gfx1201-32gb", "chat-gfx1201-16gb", "chat-gfx1150"], "preset": "chat-gfx1151"}
        self.assertEqual([card_lib.gpu_preset(f, g) for g in (STRIX, R9, G16, G1150, G1152)],
                         ["chat-gfx1151", "chat-gfx1201-32gb", "chat-gfx1201-16gb", "chat-gfx1150", "chat-gfx1151"])

    def test_a_new_preset_of_such_a_card_is_named_from_its_base(self):
        m = model("chat-gfx1151", "chat-gfx1201-32gb")
        self.assertEqual(card_lib.gpu_preset_name(m, G16), "chat-gfx1201-16gb")
        self.assertEqual(card_lib.gpu_preset_name(m, R9), "chat-gfx1201-32gb")
        got = card_lib.with_device_preset(m, G16, {"context_capacity": 18432}, "chat-gfx1201-32gb")
        self.assertEqual(list(got["presets"]), ["chat-gfx1151", "chat-gfx1201-32gb", "chat-gfx1201-16gb"])

    def test_the_input_is_not_changed(self):
        m = model("chat", "chat-r9700")
        before = copy.deepcopy(m)
        card_lib.with_gpu_preset(m, {"prefill_capacity": 2048}, R9)
        card_lib.with_device_preset(m, G16, {"context_capacity": 1}, "chat-r9700")
        self.assertEqual(m, before)


if __name__ == "__main__":
    unittest.main()
