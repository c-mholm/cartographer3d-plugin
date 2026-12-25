# Cartographer3D plugin, `trident-touch` branch

> [!WARNING]
> **Experimental, unofficial fork. Not supported by Cartographer3D.**
> Tested on one printer only: a Voron Trident with a **Cartographer V4 on CAN (1 Mbit)**.
> So far: about 400 touches, one bed calibration and two single-layer test prints. No long prints yet.
> The V3 and USB builds have not been tested. A probe firmware fault can drive the nozzle into the bed.
> Use it at your own risk, and keep a hand on the power switch for the first touches.

**Use it only together with the matching firmware: [MCU-Firmware---Based-on-Klipper, `trident-touch`](https://github.com/c-mholm/MCU-Firmware---Based-on-Klipper/tree/trident-touch).**

Based on [Cartographer3D/cartographer3d-plugin](https://github.com/Cartographer3D/cartographer3d-plugin) (after 1.12.0b2)
and [Jacob10383's](https://github.com/Jacob10383) plugin work for the adaptive touch detector.

Added here:

- Touch may travel at most 0.5 mm below the bed position measured by Scan.
- The approach uses the measured scan distance, never the Z coordinate alone. Touch must therefore start within scan range, about 3 mm above the bed.
- With touch v2 firmware, Touch is refused if the firmware lacks the matching guard. Older official firmware runs without these limits.
- `CARTOGRAPHER_TOUCH_PROBE SINGLE=1 THRESHOLD=500` makes exactly one touch, also before the first touch calibration.
- `Z_OFFSET_APPLY_PROBE` can save a Touch `z_offset` up to +0.1 mm (upstream stops at 0), for textured plates that need the nozzle slightly below the contact point. Going back to the official plugin requires a value of 0 or below.

Works with [klipper-mesh-correction](https://github.com/c-mholm/klipper-mesh-correction), which uses Touch to correct the scan mesh. It is optional and also works with the official firmware.

The changes in this fork were written with Claude (Anthropic) and safety-reviewed by OpenAI Codex (gpt-6.3-astra).

License: GPL-3.0, see [LICENSE](LICENSE). The original README follows.

---

# Cartographer3D Plugin

![PyPI - License](https://img.shields.io/pypi/l/cartographer3d-plugin)
![PyPI - Version](https://img.shields.io/pypi/v/cartographer3d-plugin)
![PyPI - Downloads](https://img.shields.io/pypi/dm/cartographer3d-plugin)
![GitHub known bugs](https://img.shields.io/github/issues-search/Cartographer3D/cartographer3d-plugin?query=is%3Aissue%20is%3Aopen%20type%3ABug&label=known%20bugs)

The official Cartographer3D plugin.

Documentation can be found at [https://docs.cartographer3d.com/](https://docs.cartographer3d.com/)

## Bed mesh profile saving

Use `BED_MESH_CALIBRATE METHOD=scan SAVE=0` to apply a mesh without saving its profile or adding a pending
`SAVE_CONFIG` change. `SAVE` accepts `0` or `1` and defaults to `1`, preserving automatic profile saving.
`PROFILE` still names the active mesh with `SAVE=0`. Adaptive scan meshes continue to skip profile saving.

## Kalico multiple probes

Support is capability-based: Kalico with the central probe registry from
[Kalico PR #972](https://github.com/KalicoCrew/kalico/pull/972) always registers Cartographer as `cartographer`.
`register_as_probe: true` (default) makes it the default probe; `false` registers it as named-only.
Older Kalico and other firmware retain their existing behavior.

The supported standard mux commands are `PROBE`, `PROBE_ACCURACY`, `QUERY_PROBE`, and `Z_OFFSET_APPLY_PROBE`;
Cartographer extends rather than overrides other probes' handlers. Probe selectors are case-sensitive.

```gcode
PROBE PROBE=cartographer
BED_MESH_CALIBRATE PROBE=cartographer METHOD=scan
```

For bed mesh, omitting `PROBE` follows the default probe. Selected Cartographer uses optimized scanning by default;
other selected or default probes use native automatic meshing. `METHOD=scan` requires Cartographer;
`METHOD=manual` remains native.
Unknown `PROBE` selectors are rejected before movement even with `METHOD=manual`; without a default probe,
nonmanual meshing requires an explicit `PROBE`, while manual meshing remains available.

Endstop chip names are unchanged: `probe:z_virtual_endstop` with `register_as_probe: true`,
`cartographer_probe:z_virtual_endstop` with `false`. There is no `cartographer:` pin-chip alias.

Native `CALIBRATE_Z` and `PROBE_Z_ACCURACY` cannot use Cartographer; use the existing
`CARTOGRAPHER_SCAN_CALIBRATE` / `CARTOGRAPHER_TOUCH_CALIBRATE` commands instead.
`[nozzle_cleanup]` selecting Cartographer is rejected at configuration time; if Cartographer is the default,
explicitly select another available probe. Cartographer does not provide nozzle-cleaning support.

### Kalico per-probe mesh compensation

When Kalico's per-probe mesh compensation is configured, Cartographer also registers `cartographer_touch` as a
named-only touch reference for `cartographer`. It never becomes the default and adds no homing pin or mux `PROBE`
shortcuts. The native Z-calibration and nozzle-cleanup restrictions above apply to both Cartographer probes.

On mesh-capable Kalico, use native `AXIS_TWIST_COMPENSATION_CALIBRATE` instead of
`CARTOGRAPHER_AXIS_TWIST_COMPENSATION`. Older firmware retains the existing Cartographer command.
