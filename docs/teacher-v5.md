# Teacher v5 — free-base cycle and isolated reach pilot

## Full cycle (experimental training, not certification)

The Modal action **cycle** launches an independent 317-input MLP (272 physical inputs, 13 base coordinates/velocities, 12 tool velocities and 20 contact loads). No phase, time, seed, future action or visual pretrained weights are actor inputs. One AMO-36 node per decision at 30 Hz; original mesh colliders, packed Warp, 2048 lanes on L4. The eight base channels drive a local standing regulator, not a walking controller. Only the 28 recorded joint channels have BC targets.

1. Prepare reset banks locally under the packed environment below. Use only train seeds. This re-integrates the scripted generator to recover the actual dynamic state. Only accepted trajectories yield banks. It does not publish LeRobot episodes. Keep the banks for reproducible resume.
2. Each bank includes qpos, qvel, solver warm starts, previous applied controls, tactile/contact latches, switch counters, 812 loose columns, 7 compression depths, airborne packets and basket motion. Use the first scene for on-policy starts; additional banks supply BC examples only. Restore at 100 ms boundaries, never inject a later pose during a trial. Switch from nominal wrist commands to a bounded motor target using last applied control, bias and measured velocity.
3. Three updates in four sample all 14 reset strata (approach through parking). Every fourth starts from empty hands and allows up to 60 s without a stage reset. Mask transitions after physical failures and bootstrap only timeouts. Randomize friction, command delay, hand disturbances, and on parking resets tool XY, tamper inertia/mass and arm posture. Counts of events observed in reset windows are **not** task completions.
4. Dynamic payload, incoming packet flight, bed flux at 100 Hz and compression at 1 kHz are device-resident. Training approximation: count escaped mass immediately instead of simulating secondary deposition on the counter; invalid loaded tilts terminate rather than continuing avalanches. The final independent audit from parking uses the actual BareCell model, original hybrid-2 physics, 1 kHz checks and bare_score. A missing, failed or truncated audit is never a success.

```sh
COFOROBO_ROBOT=h2 COFOROBO_SIM=mjlab COFOROBO_DEVICE=cuda:0 COFOROBO_CCD_PACKED=1 MUJOCO_GL=egl PYTHONPATH=out/mjlab/epa/epa_guarded_flat_packed:. .venv/bin/python -m experiments.probes.v5_starts out/v5-starts 19 20 23
PYTHONPATH=. modal run --detach experiments/probes/modal_apps/teacher_v5.py --action cycle --samples out/v5-starts/17980019.npz,out/v5-starts/17980020.npz,out/v5-starts/17980023.npz --budget-s 2400
```

The soft budget includes startup, BC and a reserve for the final judge. Volume coforobo-teacher-v5, directory cycle/<run-id>: metrics.jsonl, result.json, and update-NNNNN.pt at BC, every five PPO updates and final exit. To resume, pass the identical ordered banks and --checkpoint <run-id>/update-NNNNN.pt. Optimizer, model, input normalization, training step, bank digest and kernel identities are saved. The separate reach weights are incompatible.

## Earlier fixed-base reach pilot

`coforobo-teacher-v5` is an independent MLP with a 36-channel AMO interface, not Ψ₀. For the separate pilot, bc, ppo, benchmark, profile and evaluate actions the skill is **approach only**, with a fixed pelvis, 28 active hand/arm channels, held head/legs and no moving material. The last eight channels are masked, not used as joint angles. Reward is progress of the left hand mount toward the handle minus tool motion and action penalties. `evaluate` measures that proxy, **not grasp success or full-cycle physical success**. Free-base WBC, evolving coffee, full audit and the later curriculum in [the plan](../journal/2026-12-17-teacher-v5.md) are not implemented by this pilot.

## Teacher-only inputs (h2-fixed-reach-v2)

272 channels: 215 original + 32 station geometry + 25 material. The two fork rails, chute target, button travel, mat, grinder orientation and tool offsets use scene transforms, not a phase label. The reach pilot caches the empty bed; dynamic coffee requires per-world refresh in later skills. Rebuild BC samples and weights for v2; v1 checkpoints are not interchangeable. The measurements below were taken with v1.

## Run

**Modal PPO and evaluation are fixed at 2048 worlds per L4.** Only diagnostic jobs accept other sizes. The default Teacher v5 image uses packed CCD; other apps retain their own defaults. Build each missing overlay once from the repository root:

```sh
BASE=out/mjlab/epa/epa_guarded_flat
OPT=out/mjlab/epa/epa_guarded_flat_packed
test -d "$BASE" || .venv/bin/python -m experiments.probes.warp_epa "$BASE" --normals --stop guarded --flat
test -d "$OPT" || .venv/bin/python -m experiments.probes.warp_packed "$BASE" "$OPT"
export COFOROBO_EPA_OVERLAY="$OPT"
export PYTHONPATH=.
APP=experiments/probes/modal_apps/teacher_v5.py
modal deploy "$APP"
# Paid, bounded L4 jobs. No schedule. --worlds 0 only for the profile sweep.
modal run "$APP" --action profile --worlds 0 --steps 30 --trace
modal run "$APP" --action benchmark --worlds 2048 --steps 30
```

The image and runtime reject stock or mismatched GJK, convex and flex kernels. The shared `coforobo-mjwarp41-kernels` volume persists JIT artifacts; the separate `coforobo-teacher-v5` volume stores BC/PPO checkpoints. CUDA graph capture combines step1, bias/velocity compensation, bounded servo targets, step2 and overflow checks. All worlds use the same scene model with independent initial tool positions, joint noise and policy samples. One CUDA stream, no GPU → CPU transfers inside the 1 kHz loop. Tick counts repeat 33/34/33. PPO uses synchronous fixed-duration windows starting from park with timeout bootstrapping. The sweep measures three updates per size after warmup and does not save weights. `--trace` samples one separate decision with CUPTI, not part of throughput timing.

## Teacher v5 packed CCD (stock and guarded baselines remain unchanged)

[PR #2057](https://github.com/google-deepmind/mujoco_warp/pull/2057) merge tree includes [#2076](https://github.com/google-deepmind/mujoco_warp/pull/2076). The builder checks source and result hashes. It keeps the original 4.1 mesh/material ABI, guarded GJK, the analytic flat-face branch in both dispatch paths, and passes the #1846 contact normal through the split queue. The original signed distance is needed to reconstruct the simplex before EPA. No mesh changes or reduced collision buffers.

```sh
BASE=out/mjlab/epa/epa_guarded_flat
OPT=out/mjlab/epa/epa_guarded_flat_packed
# One bounded L4 sweep; does not replace the deployment or publish weights.
COFOROBO_EPA_OVERLAY="$OPT" PYTHONPATH=. modal run experiments/probes/modal_apps/teacher_v5.py --action profile --worlds 0 --steps 30
# Local, separate processes. Fresh filenames only.
export COFOROBO_ROBOT=h2 COFOROBO_SIM=mjlab COFOROBO_DEVICE=cuda:0 MUJOCO_GL=egl
PYTHONPATH="$BASE:." .venv/bin/python -m experiments.probes.packed_parity out/lerobot/coffee300-v1/episodes/ep00{19,43,86}_* --output base.json
COFOROBO_CCD_PACKED=1 PYTHONPATH="$OPT:." .venv/bin/python -m experiments.probes.packed_parity out/lerobot/coffee300-v1/episodes/ep00{19,43,86}_* --reference base.json --output packed.json
```

The packed profile uses 512/1024/2048/4096 worlds; the baseline sweep remains 64/128/256/512. The 1200 s profile timeout includes cold JIT. Warm timings exclude JIT. The parity probe compares all sorted contact points (IDs, depths, positions and normals including multiplicity) on recorded H2 poses with an empty static bed. It is not a dynamic audit.

### 2026-12-17 L4 comparison (original mesh colliders)

[Guarded flat](https://modal.com/apps/bulgakov-29-2004/main/ap-TjNAvEgg0eOgiywWIQTISh) with `--large` vs [packed](https://modal.com/apps/bulgakov-29-2004/main/ap-u1I40qY5SIgP8P7XS53bBz). Same 30-decision reach profile and seed, medians of three timed PPO updates per size on separate L4 runs. Free device GiB are snapshots, not peak memory. Startup excluded: 768.6 s for uncached packed (137.7 s GJK, 594.2 s EPA), 84.8 s for cached baseline. Do not compare these as equal cache conditions.

| Worlds | Guarded steps/s | Packed steps/s | Packed PPO decisions/s | Free GiB guarded / packed |
|---:|---:|---:|---:|---:|
| 512 | 178,094 | 178,741 | 5,253 | 17.85 / 19.68 |
| 1024 | 261,377 | 248,220 | 7,256 | 14.02 / 19.38 |
| 2048 | 303,598 | 317,601 | 9,240 | 6.47 / 18.86 |
| 4096 | OOM | 333,115 | 9,672 | — / 17.91 |

Baseline 4096 failed allocating 5,813,305,344 bytes for multiccd_clipped. The clear gain is capacity; matched-size throughput changes are small and mixed. PPO and evaluation use 2048 worlds; 4096 improves PPO decisions/s by only 4.7% and doubles samples per update. Packed is the Teacher v5 default only. BC/PPO checkpoints are bound to their actual kernel hashes.

Local GTX 1650: 43,500 sorted points on 1,794 poses matched bit-for-bit. Turn2/3 tests against native: 4,891 grip, 1,074 fork and 200 button pair-frames without missed, extra or opposed contacts. Both direct flat-face and inverted rail regression tests passed, as did 18/18 short dynamic windows. Not full cycles. Raw reports: `out/mjlab/teacher-v5/packed/`.

## BC and PPO

Use **only explicitly assigned training episodes**. Do not mix held-out seeds. The optional Coffee300 adapter uses the first 3 seconds of each audited episode. This is a cross-domain warm start, not exact fixed-base supervision: recorded sensors are delayed, object poses are at exposure, command targets are interpolated to the first node from the 100 Hz grid. The simulator instead exposes current joint state and tactile readings. Check the transfer separately.

```sh
.venv/bin/python -m experiments.probes.teacher_v5_data /tmp/train.npz "$TRAIN_EPISODE_1" "$TRAIN_EPISODE_2"
# Single bounded smoke test: BC → paired before/after reach evaluation with PPO.
modal run "$APP" --action pilot --samples /tmp/train.npz --budget-s 300
# Or run the phases separately:
modal run "$APP" --action bc --updates 200 --samples /tmp/train.npz
modal run "$APP" --action ppo --checkpoint "$BC_ID" --worlds 2048 --steps 90 --updates 10
modal run "$APP" --action evaluate --checkpoint "$PPO_ID" --worlds 2048 --steps 90
```

For pilot and PPO, 300 s is a soft target, not a kill timer. Do not interrupt a rollout, optimizer step or volume commit. After each PPO update reserve time for the next update using the slowest observed iteration plus a safety margin. On early exit save model and optimizer even off the periodic checkpoint boundary. Pilot may return the BC checkpoint alone if setup consumed the budget. The separate one-hour Modal timeout is a runaway guard. Each save returns a fresh ID. Passing a PPO ID to `ppo` restores weights, optimizer and update count at a reset boundary. Keep seed and batch settings unchanged for continuation. Local GPU checks use `PYTHONPATH=out/mjlab/epa/epa_guarded_flat:. COFOROBO_ROBOT=h2 COFOROBO_SIM=mjlab COFOROBO_DEVICE=cuda:0 MUJOCO_GL=egl`.

## Measurements (2026-12-17)

[One Modal L4 run](https://modal.com/apps/bulgakov-29-2004/main/ap-BhvkL51efbREVBO7jGoady), 30 decisions per world per rollout, three timed updates. The first setup including kernel compilation took 353 s. Subsequent setups in this container took 1.7–2.5 s. These are reach-only numbers; the profiler uses ephemeral weights, not a trained policy.

| Worlds | Physics world-steps/s in rollout | Decisions/s incl. PPO |
|---:|---:|---:|
| 64 | 37,408 | 1,091 |
| 128 | 67,170 | 1,993 |
| 256 | 118,271 | 3,496 |
| 512 | 177,451 | 5,198 |

At 512 worlds median rollout was 2.885 s vs 0.073 s for optimization. At 256 worlds convex CCD kernels consumed 40.5% and broadphase 9.2% of summed CUDA kernel time on a separate decision. Local reach A/B (GTX 1650, 128 worlds, 64/256 contact/constraint capacity) gave 41.7k world-steps/s for NXN, 38.9k for SAP tile and 35.1k for segmented SAP. Stock 256/1024 capacity with NXN gave 41.1k; kept stock capacity and all physical checks.

For the archive command below, GTX 1650, 128 copies of each frozen pose, median narrowphase time per batch: at 7.5 s, 1.81 ms → 0.46 ms without finger/handle candidates; at 23 s, 1.68 → 0.41 ms. At 48 s, 6.61 ms → 4.37 ms without palm/wood, 5.13 ms without finger/tamper, 5.08 ms without finger/handle (independent removals). Main contact patches: left index and thumb against `sleeve_11`, middle against `sleeve_4`; `palm_band_5/6` and right thumb against `wood_7`. No production geometry changed. Warp 4.1 routes capsule/mesh through convex CCD; only pairs such as capsule/capsule, sphere/capsule and capsule/box use primitive kernels. Before considering replacements, compare contact locations, normals, force traces, grip gaps and full-cycle audit on matched seeds.

## Capsule A/B — rejected for hand/tool training

Run `python -m experiments.probes.v5_capsules <episode-directory>` with the same local CUDA environment as below. The proxy variants are isolated experiment-only subclasses. `body` fits inscribed primitives on seven self-collision links. `tools` replaces 65 finger, palm, handle and knob collision hulls with capsules/spheres. `both` combines them. The probe checks identical masses, inertias, inertial frames, initial poses, friction, contact parameters and masks; it does not change the production model.

GTX 1650, seeds 17980019/43/86, 1,794 recorded poses, 128 worlds. Mean of batch medians in ms; final partial batch padded by repeating its own poses for timing only. Each `forward` recomputes dynamics at a frozen pose with zero velocities and empty bed. Not a policy rollout, speedup for an integrated trajectory or physical success estimate.

| Variant | Forward ms | Narrowphase ms | Missing / extra pair-frames |
|---|---:|---:|---:|
| Original | 10.185 | 3.455 | reference |
| Body | 9.893 | 3.117 | 0 / 0 |
| Tools | 6.070 | 0.887 | 2,173 / 289 |
| Both | 5.639 | 0.461 | 2,173 / 289 |

Grouped by anatomical digit and tool part, not individual manifold points. Compared with 12,654 penetrating mesh pair-frames, the tools variant missed all 1,673 left thumb/handle, 324 right thumb/knob and 27 index/button events. Added 276 palm/knob events. Do not use for training. Body-only agreement on these nominal poses cannot rule out missed self-collisions under perturbation. Raw local report: `out/mjlab/teacher-v5/capsules.json`.

## Collision profiling

```sh
PYTHONPATH=out/mjlab/epa/epa_guarded_flat:. COFOROBO_ROBOT=h2 COFOROBO_SIM=mjlab COFOROBO_DEVICE=cuda:0 MUJOCO_GL=egl \
.venv/bin/python -m experiments.probes.v5_contacts --episode out/lerobot/coffee300-v1/episodes/ep0019_s17980019_l0_f0 --frames 1 75 230 480 --groups-only
```

Without `--episode`, inspect the fixed-base reach scene. Without `--groups-only`, also time individual pair removals. Each archive snapshot is replicated across the requested worlds. The probe filters the broadphase buffer only during isolated narrowphase replays; never advances physics with contacts removed. Marginal costs are noisy, overlap across GPU warps and **must not be summed**. `without_us` is not a capsule benchmark. Collision detection includes candidates with no actual contact.
