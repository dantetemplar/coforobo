# Offline MuJoCo Warp RGB-D benchmark

Use the selected Modal workspace. No training volumes are needed. Both commands
are paid L4 jobs. Run from the repository root with the local HF snapshots,
Dense08 checkpoint and ep0000 episode metadata available.

```sh
PYTHONPATH=. modal run --detach experiments/student/warp_bench.py --action record
PYTHONPATH=. modal run --detach experiments/student/warp_bench.py --action bench
```

The first command records 64 camera exposure poses (not delivery poses), delayed
sensors and online LAS2 tokens in out/student03/warp/trace.npz. The plant is
native MuJoCo, driven by Dense08 with the regular stereo path. The 6.4 s prefix
is deliberately incomplete. This is not a full-cycle acceptance test.

The second command writes out/student03/warp/bench.json. It replays the same
poses through EGL and MuJoCo Warp 4.1.0 / warp-lang 1.20.1. Warp only runs
kinematics, camera/light updates, BVH refitting and rendering, not the physics
solver. The WBC environment is not involved. A single world model is shared
across poses. Only empty-basket prefixes are supported; extra geometry injected
by SurfaceView into mjvScene is not mirrored into Warp.

## Reading the report

- **egl1720**: reference SyntheticCamera, two passes at 1720×1362, including
  lens remap and conversion to 608×448 RGB and metric depth in mm.
- **egl512/egl256/egl608**: directly rectified EGL frustum. Horizontal principal
  point is offset, and the 4:3 viewport needs a small vertical crop. Reads back
  RGB and floating-point depth. **warp** uses signed principal offsets and
  built-in tiled rays, not a row-major ray array. Depth is optical Z, not range.
- **host_ms**: warm ms per pair including host readback. **device_ms**: median
  of three synchronized runs without reading images back, with poses resident
  on device. **setup_first_s** includes the first frame/batch and any JIT work;
  the first Warp variant pays most compilation costs. **vram_mib** is a whole
  device usage snapshot, not an isolated allocation or peak.
- **resize_ms** and **encode_ms**: extra CPU conversion and batched feature
  extraction costs. Do not compare raw device time with complete cache time.
- **direct**: batch 32, GPU RGB unpacking, resampling, mm conversion, geometric
  visibility mask, DINOv3/DeFM (batch 16) and final CPU features. Times exclude
  startup, simulation, policy evaluation, disk and network. No intermediate
  image copies through NumPy. Compare **cache_ms** with the sum of host_ms,
  resize_ms and encode_ms for other variants.
- **quality**: spatially aligned token cosine and command MAE against egl1720.
  Commands are Dense08 100 ms position increments (knot 4, JOINTS) in mrad,
  holding the eight-frame sensor history fixed. **vs_live_mrad** compares to
  commands recomputed from the original stereo observations. These are
  differences, not task errors. All synthetic variants use radius-1 geometry
  masking; the online policy never sees simulator depth.
