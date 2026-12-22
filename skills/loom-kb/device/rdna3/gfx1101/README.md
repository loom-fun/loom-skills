# gfx1101 (Navi 32, Radeon RX 7800 XT)

Navi 32, RDNA3 (`gfx11-generic`): 60 CUs, 16 GB GDDR6 on a 256-bit bus (spec 624 GB/s peak).
The programs are the base family's; this row adds no kernels.

- No DevLab runner: `runner.labels` is empty. Results come from a named machine and live in
  `fleet/devices/gfx1101.json` (schema `fleet/devices/device_results.schema.json`, README there).
- Serve flags (`device.json` card): `--memory_bytes=15000000000` (16 GB board minus desktop/driver headroom),
  `--state_slab_bytes=4mib`, `--weight_slab_bytes=64mib`; elastic backing.
- Preset: `<first>-gfx1101` (`preset_suffix`), written by `make_info.py build` from the measured context and execution.
- Roofline: `roofline.py --device gfx1101` (spec preset, not measured).

Data: `device.json`.
