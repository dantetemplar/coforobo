# Stereo profiling — NVIDIA L4, 4 CPU, 12 GiB

Run from the repo root in the selected Modal workspace:


```sh
PYTHONPATH=. modal run experiments/student/profile_cloud.py --frames 32 --output out/student03/profile32.json
PYTHONPATH=. modal run experiments/probes/modal_apps/bare_student.py --action pipeline-bench
```

The profiler uses the local HF snapshots, the episode domain from the local metadata and the drive03 checkpoint. It does not need a dataset volume. The online trace is the start of ep0000_s17950000_l0_f0 with out/student03/learn/dagger.pt, not a complete task evaluation. A short rollout reports Incomplete by design. A longer run stopped on torso/left_hand_mount contact at tick 4525. Do not extrapolate these timings to later contact or pouring phases without another trace.

## Online latency

32 stereo pairs, 3200 physics ticks and 32 decisions. Synchronized wall time, first call excluded per stage. Nested rows are **not additive** to their parents. One camera interval = 100 physics steps = 100 ms simulated.

| Stage | ms/interval |
|---|---:|
| Camera pair | 270.79 |
| ↳ MuJoCo raw stereo rendering including scene setup and readback | 11.40 |
| ↳ Sensor development, two eyes | 186.88 |
| ↳ ↳ Poisson shot noise | 122.98 |
| ↳ ↳ Gaussian read noise | 23.19 |
| ↳ Rectification, resize, sRGB | 51.57 |
| LAS2-H both directions and consistency | 104.25 |
| ↳ One direction | 46.67 |
| JPEG encode + decode | 5.58 |
| Visual feature encoding | 40.70 |
| ↳ DINOv3 | 17.72 |
| ↳ DeFM | 11.68 |
| Capture total including depth conversion | 423.30 |
| Simulation including control, sensors, checks | 87.1 |
| ↳ mj_step1 + mj_step2 | 22.9 |
| Policy forward | 6.07 |

Startup (not included above): CUDA 0.083 s, LAS2 3.277 s, vision models together 3.610 s, policy 0.049 s, camera 0.958 s. The first LAS2 direction took 1.222 s. Forward timings include GPU synchronization, not network or container startup.

## Offline replay, same 32 recorded pairs

After one warm replay, measured 3.845 s without rendering or simulation. At batch 4 LAS2-H took 99.35 ms/pair with consistency; at batch 16 DINOv3 took 1.12 ms/pair and DeFM 0.77 ms/pair. Total visual encoding including preparation took 12.76 ms/pair. Only two encoder batches were measured.

## Rendering overlap and shared LAS2

On 64 synthetic stereo pairs, four render threads and L4: serial stages 14.916 and 14.864 s, overlapping stages 10.350 s. This excludes archive I/O, simulation, and vision encoders. Replaying LAS2 on the exact same inputs was bit-identical. Separate seeded renders were not bit-identical even between serial runs: mask disagreement 1.19% serial/serial, 0.53% serial/stream. Do not assume independently rendered files have matching hashes.

The shared service is opt-in. Deploy once in the **same workspace** as the clients:

```sh
PYTHONPATH=. modal deploy experiments/probes/modal_apps/las2.py
PYTHONPATH=. modal run experiments/probes/modal_apps/bare_student.py --action shared-bench
```

Use --shared on bare export (CPU OSMesa instead of EGL) or aligned cache (still needs GPU for encoders). Use a separate output root for OSMesa comparisons. The deployed coforobo-las2-h-v1.disparity accepts one pair of uint8 RGB 448×736 images per input, batches up to four pairs with a 15 ms wait and scales to zero. For independent pipelines use experiments.probes.stereo_inference.shared_las2() and depth_batches(batches, fn, shared=True). Inputs are ordered (left, right) batches; outputs are (left, disparity, valid). No JPEG loss on the wire. With two simultaneous producers, first RPC 15.55 s and 32 warm pairs in 13.19 s aggregate. At ~3.3 MB round-trip per pair this path is not a speedup over local inference in this test. No production dataset was regenerated.
