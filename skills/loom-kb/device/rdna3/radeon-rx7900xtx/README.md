# Radeon RX 7900 XTX (gfx1100, 24 GB)

Navi 31, 96 CUs, GDDR6 on a 384-bit bus: 960 GB/s peak, 123 TFLOP/s dense f16 WMMA (AMD spec; the roofline preset is the spec one).

- Family: `rdna3` (gfx11-generic): the programs are the base target's, byte-identical to the Strix Halo ones. This row adds no kernels.
- Data: `fleet/devices/radeon-rx7900xtx.json` (schema `loom-device-results/1`), from a named machine (no DevLab runner: `runner.labels` is empty).
  On a stock Arch Linux host with hrx-loom 0.3.0, Muse-Glimmer-1.5-30B UD-Q4_K_XL serves with rows 4, elastic backing and
  `--memory_bytes=24696061952` (23 GiB): one 77,617-token request completes at the 77,824-token preset in 63 s, while a
  98,304-token prompt is refused at the native 163,840-token preset (the 4 rows share a 334,960-token pool).
  `--pool_backing=fixed` fails to load on the board's 25,753,026,560 bytes (`RESOURCE_EXHAUSTED` on an 8,961,000,000-byte allocation).
- Pool: the board reports 25,753,026,560 bytes; `device.json` keeps the conservative 24 GB `memory_bytes`.
- Preset: `<first>-rx7900xtx` (`preset_suffix`) carries the package's data serving settings.
- Roofline: `roofline.py --device radeon-rx7900xtx` (spec preset; bandwidth not measured).

Data: `device.json`.
