# Coforobo — Unitree H2 barista

Goal: a fully autonomous cycle from empty hands through grinding, return, mat placement, tamping, vertical retraction and parking the tamper.

## Robot: Unitree H2 with Dex3-1 hands

The [MuJoCo model](h2/README.md) replaces the stock H2’s rigid hands with two articulated
Unitree Dex3-1 hands. The assembled model weighs **71.48 kg** including both hands and
stands **1.83 m** tall from sole to head with all joint angles at zero.

### Joint layout

The robot has **45 actuated degrees of freedom (DOF)**: 31 in the H2 body and 14 in the
hands. The floating base adds six unactuated DOF, for 51 in total.

| Assembly | Actuated DOF | Joint layout |
| --- | ---: | --- |
| Legs | 2 × 6 | Hip pitch, roll and yaw; knee; ankle roll and pitch |
| Waist | 3 | Yaw, roll and pitch |
| Arms, including wrists | 2 × 7 | Shoulder pitch, roll and yaw; elbow; wrist roll, pitch and yaw |
| Head | 2 | Pitch and yaw |
| Dex3-1 hands | 2 × 7 | Thumb (3), index finger (2), middle finger (2) |

### Dex3-1 hands and touch

Each three-finger hand mounts to the H2 wrist flange and weighs **514 g** in the model,
including an estimated 190 g for the palm. The simulated actuator torque limits are
±2.45 N·m at the base of the thumb and ±1.40 N·m at each of the other six finger joints.

Each hand has **33 tactile sensing elements (taxels)** across nine arrays: four on each
finger pad, three on each fingertip and twelve on the palm. The [tactile model](coforobo/control/dex3.py)
distributes normal contact force across nearby taxels and reports each reading in newtons.

### Stereo camera

The head-mounted H2 `h2-fisheye-1` captures 12-bit RAW images at 2064 × 1552 pixels per eye
and 30 fps. Each lens has a 1.53 mm focal length and a 156° × 116° field of view
(horizontal × vertical). The simulated stereo pair has a 60 mm baseline.

## Target architecture (v3)

A single policy plans motions for both arms and the torso. A faster reflex loop adjusts
the grip between planning steps. For example, if the portafilter starts to slip, the reflex
can tighten the grip without waiting for another camera frame.

### Sensors and policy inputs

- **RGB-D:** Frozen Lite Any Stereo V2 H (LAS2-H) estimates depth from the rectified stereo
  pair. The visual encoder fuses the left RGB image with the aligned depth map. The policy
  uses simulator depth as an observation in the AV1 training dataset; live stereo still uses estimated depth.
- **Proprioception and touch:** Joint positions, velocities and estimated torques (`q`, `dq`, `tau`)
  for all 45 actuated joints, two IMUs (pelvis and torso) and 33 taxels per hand. Each IMU
  reports orientation, angular velocity and specific force. The policy also receives its own
  previous commands.

The policy infers task progress from sensor history. It receives no task phases, timers,
inverse kinematics (IK) solutions or object coordinates.

### Control loops

| Control loop | Rate | Role |
| --- | ---: | --- |
| Motion planning | 10 Hz | A multimodal transformer with memory predicts a 0.3–1 s chunk of joint targets. It also sends per-finger force targets, stiffness and a latent intent vector to the reflex. |
| Contact reflex | 60 Hz | A learned, camera-free controller combines the current plan with the last 20–50 ms of joint, IMU and tactile readings to make bounded corrections to arm and finger targets. |
| Servo control | 500 Hz | A deterministic controller limits joint positions and speeds and regulates stiffness during contact. |

The first training runs use a fixed torso. In the full system, **WBC-Mjlab** controls the legs
to maintain balance while tracking torso and arm targets.

See the [v3 design notes](journal/2026-12-14-architecture-v2.md) for the model and training plan.

## Constraints and acceptance

Acceptance: at least
18/20 in each of two pre-declared series of new scenes with frozen weights,
no privileged inputs, and independent audits.

- The robot works **without a dedicated object detector** at runtime. A teacher and privileged state are allowed only for training,
  offline labelling and independent audits, never at execution.
- Forbidden: hidden attachments, teleportation, state substitution, scripted skills, and any
  IK / pre-baked trajectories / timers / phases / object coordinates at the policy input.
- Portafilter: bottomless 58 mm, 380 g, **no heel** since 14.12 (the rubber heel was removed); tamper 58 mm, 294 g, walnut handle.
- Regular demos: random portafilter pose before the first frame, no pushes, ×1 speed. Pushes
  and delays are separate stress tests only; push visualisation is solid 3D arrows in the
  MuJoCo scene, never labels over stereo frames.
- Acceptance: two independent pre-declared series of 20 new scenes (`seed ≥ 1.3e9`), at least
  18/20 in each, frozen weights, no repeats, no fine-tuning on the test set, independent replay
  and geometry checks. Acceptance has not been run yet.
- Long-form record of the restrictions and the earlier history:
  [`journal/2026-12-14-status-restored.md`](journal/2026-12-14-status-restored.md).


## Structure

- `h2/` — `coforobo-h2` package: H2 model, drives, stereo geometry, proprioception, assembly. Drives and pinned asset sources: [`h2/README.md`](h2/README.md).
- `wbc/` — WBC-Mjlab task (`Wbc-H2-Coffee`).
- `coforobo/env/` — physical cell/scenes: station, press, tamp, bare cell, [hybrid coffee transport](journal/2026-12-16-hybrid-coffee.md).
- `coforobo/control/` — low-level servo, proprioception, estimators, fusion, tactile/wrist policies.
- `coforobo/perception/` — H2 fisheye/stereo models, RGB-D encoder, visual tracking.
- `coforobo/rendering.py` — visible surface/eyes rendering shared by cameras and probes.
- `coforobo/scene/` — robot/station assembly, tools, contact geometry and replays.
- `coforobo/policy/` — the target policy is the [multimodal Transformer with separate patch and robot tokens](journal/2026-12-16-dense-transformer.md) (`dense_student`); [earlier versions](journal/2026-12-16-scene-transformer.md). MotorField is for training and expert experiments only, not a deployment policy or fallback.
- `experiments/student/` — [RGB-D BC and DAgger training](experiments/student/README.md), [servo-aligned student results](journal/2026-12-16-drive-student.md) , [stereo motor-field pickup and dosing](journal/2026-12-16-motor-field.md) and [full-cycle attempts](journal/2026-12-16-motor-field-cycle.md).
- `coforobo/teacher/` — privileged teachers, IK references and label generation.
- `coforobo/expert/` — [Stage 1b hybrid PPO teacher](journal/2026-12-15-hybrid-expert.md), fixed pelvis, training and DAgger labels only. [PPO 02 comparison](journal/2026-12-16-ppo02.md) and [contact residuals, recovery and aligned labels](journal/2026-12-16-contact-ppo03.md).
- `coforobo/audit/` — protocols, replay, clearance/support/report checks, video.
- `coforobo/{paths,util,config,dataset,lerobot21}.py` — paths, hashing/json helpers, task constants, [LeRobot v2.1 training datasets](docs/lerobot-v21.md).
- `coforobo/tests/` — core tests, including architecture guards.
- `experiments/probes/` — probes, benchmarks, Modal matcher.
- `mcp_flow/` — restored MCP teacher for the paused MuJoCo H2: live external views, stereo depth maps, actions/replay.
- `experiments/eval/` — video/gallery wrappers for the series.
- `journal/` — short dev log (`devlog.md`), detailed experiment reports `2026-12-*.md`, and the
  archived restored chronology [`2026-12-14-status-restored.md`](journal/2026-12-14-status-restored.md).
- `docs/` — source materials, presentation, sources, images.
- `out/` — artifacts and evidence (not committed); `media/` — showcase materials.


## Quick commands

```bash
make check               # lockfiles + h2 + wbc + v3 tests + ruff
make fisheye-preview     # H2 sensor image
make stereo-bench        # stage 0: SGBM over frames
make stereo-nets         # LAS2-H on Modal (L4)
make probe-data          # stage 1 probe frames
make probe-train         # RGB-D probe training
make mcp-test  # deterministic mjlab teacher, undo, depth and independent replay
```

Station physics defaults to **mjlab + MuJoCo Warp 4.1 on CUDA**. Run `make mjlab-install` and `make mjlab-check`, then use `.venv/bin/python` from the repository root. For historical replay use `COFOROBO_SIM=native .venv/bin/python`. See [runtime setup, validation and known contact differences](docs/mjlab-warp.md).
