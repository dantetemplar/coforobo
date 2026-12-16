# Station physics: mjlab + MuJoCo Warp

The station, teacher and expert default to **mjlab on cuda:0**. There is no
implicit CPU or native fallback. The root .venv includes the same CUDA stack
as the WBC runtime. Use COFOROBO_SIM=native for exact historical audits only.
New trajectories and camera caches must not overwrite archived training data.

## Reproduction

Run from the repository root with H2 assets and prepared pickup models:

```sh
make mjlab-install       # .venv and wbc/.venv, locked CUDA stack, MCP teacher
make check               # primary CUDA checks, including material and stereo
make reference-test      # explicit native comparisons
make mcp-test            # deterministic branch and telemetry replay
make mjlab-check         # native vs Warp, including floating balance
make mjlab41-test        # split steps, resets, forces, bed changes, camera calibration
make mjlab-parity        # mechanical tests including the hand tool rig
make mjlab-continuous CASE=2  # full feedback replay, nonzero exit on failure
# Repeat with CASE=3. Add OPTIONS="--pad-radius 2 --capsules" for the experimental pads.
COFOROBO_ROBOT=h2 MUJOCO_GL=egl wbc/.venv/bin/python -m coforobo.scripts.mjlab_check --worlds 2 --ticks 100 --balance
# One paid L4 job with two archived command sequences (run locally from repo root):
PYTHONPATH=. modal run --detach experiments/probes/modal_apps/mjlab_check.py --action continuous --case 0
```

For CPU debugging use MJLAB_DEVICE=cpu for both make mjlab-install and the
chosen target, or COFOROBO_DEVICE=cpu for a direct Python invocation. CPU
physics is still mjlab. Both lockfiles target Linux x86-64, Python 3.12.
The root environment always installs CUDA-capable PyTorch, even for CPU debugging.

Both locks override mjlab 1.6.1's declared MuJoCo/MJWarp 3.11 pins with 4.1.0
and pins warp-lang 1.20.1. This combination is **not supported upstream**.
The comparison below is historical; the current lock no longer installs 3.11.

## Observed CPU results

Each comparison uses native MuJoCo of the same version as its reference. The
floating test uses seed 17823006, 250 stationary 1 ms controls, last 50 samples.
The fixed-base comparison uses seed 17950000, 2 worlds and 100 identical 1 ms
commands. The sensor maximum is across heterogeneous raw channels.

| Metric | mjlab + MJWarp 3.11.0 / Warp 1.14.0 | mjlab + MJWarp 4.1.0 / Warp 1.20.1 |
|---|---:|---:|
| Missing handle support samples | 6 / 50 | 0 / 50 |
| Minimum handle normal force (N) | 0 | 0.36055 |
| Mean mat load (N), expected 3.7278 | 3.73147 | 3.72712 |
| Maximum basket position component difference (mm) | 0.11083 | 0.000437 |
| Maximum raw sensor difference | 9.81 (fixed pelvis IMU) | 0.0000738 |
| Maximum difference between identical worlds | 0 | 0 |

The historical tests used identical contact assertions on 3.11; `test_free_balance` detects its intermittent loss of support. No averaging of
contact forces or changes to geometry or tolerances were used to pass on 4.1.

## Integration boundary

- `coforobo.physics.Worlds` runs independent worlds under `mjlab.sim.Simulation`
  with device-resident state and actuator controls, optionally external wrenches.
  For a sensor-only feedback loop use `states, packets = worlds.rollout_policy(initial, actor, ticks)`.
  Initial state is float32 [world, 1+nq+nv] on the simulation device. The actor
  receives SDK-ordered q, dq, previously latched torque, IMUs [world,2,10] and
  touch [world,2,33], and returns float32 targets [world,nu] in actuator order.
  It is called every millisecond. Clone observations if retaining them. This is
  a low-level controller interface, not a trained coffee policy or a task judge.
  On a GTX 1650 with 16 fixed-pelvis worlds, median of three warm 100-tick
  runs: 10,519 world-steps/s for replay vs 10,187 with a constant-target callback
  and the full sensor latch. No neural network, coffee transfer or image synthesis
  was timed here; maximum absolute qpos difference was 1.95e-5.
  Its `rollout_tensors` accepts and returns device tensors. The grasp rig uses the NumPy adapter. It assumes fixed material properties during replay.
- PPO trains the network on the selected device. CUDA environments share one
  process but still step separately: this is not vectorized hybrid coffee physics.
- `SplitStep` captures separate CUDA graphs around the 1 kHz controller. It mirrors
  observations, forces and contacts to MjData, updates payload and geometry, and
  rebuilds the collision pairs on changes to pressure node activation. This is a
  compatibility path, not fully device-resident control or batched coffee transport.
- Dex3 pressure projection uses Warp kernels on the solver's contact buffer,
  including contact world IDs, normal orientation, patch coverage, normalization,
  sensor thresholds and saturation. Native audit continues using NumPy.
- CUDA uses a pinned host mirror for MJWarp export. Set COFOROBO_PINNED_EXPORT=0
  to benchmark the upstream exporter. GTX 1650, fixed pelvis, 50 warm samples:
  median export 5.96 → 1.41 ms, full split tick 12.34 → 7.45 ms. This includes
  the CPU controller, is slower than real time and is not batched throughput.
- Warp 4.1 stores rotations as quaternions. The bridge reconstructs host matrices
  before control. Its host export omits the solver's internal island index tables:
  the 4.1 exporter can address stale rows after contact counts change. The solver's
  own data and collision/force buffers are not modified. Host consumers requiring
  island diagnostics must not use this mirror.
- `coforobo/env/warp_material.py` runs float64 column flux, swept free flight,
  rim deflection and the Grounds compression law on Warp. A gather pass avoids
  atomic mass updates. Emission RNG, serial terrain/pile settlement and the
  mass ledger stay on the host. A thread-local workspace never owns reset state.
- `coforobo/perception/warp_stereo.py` uses mjlab kinematics and a private
  render-only Warp BVH for the two real head views, loose columns and moving
  packets. Reference camera geometry comes from the same CoffeeSurface batches.
  COFOROBO_RENDER=egl selects the explicit OpenGL comparison path. Synthetic
  rectified depth in experiments/student/warp_camera.py remains an offline probe.
  On a fixed H2 pose, 99.62% of rectified pixels were within 1 cm of EGL and
  segmentation matched at 99.95%. Shading differs (mean RGB absolute error
  about 26/255), so archived checkpoints still require visual revalidation.
- MCP actions and undo use deterministic step graphs. Local dataset workers
  serialize CUDA simulations instead of forking GPU contexts. Offline inspection
  and movie cameras still use OpenGL. See [LeRobot v2.1](lerobot-v21.md) for
  the data format; raw physical audit records remain separate.

## Bare teacher: Warp CPU vs CUDA and lockstep generation

The Modal app remains `coforobo-bare`. All the following modes use mjlab and
MuJoCo Warp 4.1. Device selection is explicit. No failure retries on another
backend, automatic native fallback, or change in contact thresholds.

```sh
# Paid: CPU x1, L4 x1 and L4 x2. Use --worlds 1 for just the first two.
PYTHONPATH=. modal run experiments/probes/modal_apps/bare_mcp.py::compare --worlds 2
# Paid: two independent seeds, one GPU process. Cap the number of clusters.
make modal-dataset MODAL_TARGET=2 MODAL_CLUSTERS=2 MODAL_WORLDS=2
# To request CPU Warp explicitly, use a separate archive for this device.
COFOROBO_BATCH_DEVICE=cpu PYTHONPATH=. modal run experiments/probes/modal_apps/bare_mcp.py::batch --worlds 1 --target 1 --max-clusters 1 --dataset-dir /data/bare_cpu_warp41
# Optional CPU deployment for the interactive service (not generation).
COFOROBO_MCP_DEVICE=cpu PYTHONPATH=. modal deploy experiments/probes/modal_apps/bare_mcp.py
```

The comparison profiles a single landing/finish for each seed until the real
physical stop or the end of the task. Its temporary output cannot enter the
training volume. Reports include initialization/JIT inside the function, not
container scheduling or image build time. An early stop is **not** a completed
episode. Compare cost per accepted episode only when acceptance is nonzero.

Production runs the full teacher branches. The number of worlds is capped by
remaining target and budget. Each controller yields at the two solver boundaries
on a single host thread. Compatible scenes share one mjlab simulation, expanded
per-world model parameters, one pair of step launches and one tactile projection.
Static poses must be initialized per scene: MJWarp does not recompute the world
transforms of welded geoms. The scheduler regroups on changes in collision masks,
and drops terminated lanes. Each branch retains its original controller, trace,
coffee state and physical judge. The host still processes each controller and
contact list; this is not device-only policy throughput. `worlds_by_tick` records
actual execution widths, not the configured maximum. Solver ordering and
floating-point contact forces may differ across devices and batch sizes.

### Modal closed-loop measurement (seed 17950000)

Two requested CPU cores and 8 GiB per function; the paired wave also used
17950001. The report is `out/mjlab/bare_modal_ab.json`. These are **attempts**,
not demonstrations. Each stopped on loss of grasp before the first landing.
CPU compiled kernels, L4 reused cached kernels. No warm steady-state claim.

| Warp device | World ticks | Seconds | Aggregate ticks/s | Estimated USD / 1000 ticks |
|---|---:|---:|---:|---:|
| CPU, 1 scene | 7,944 | 283.33 | 28.0 | 0.00157 |
| L4, 1 scene | 8,046 | 146.14 | 55.1 | 0.00454 |
| L4, 2 scenes | 9,134 + 10,367 | 207.79 | 93.9 | 0.00266 |

Estimates use [list rates](https://modal.com/pricing) of $0.0000131/core/s,
$0.00000222/GiB/s and $0.000206/L4/s times measured function time. This is
not a billing statement, a measurement of the deterministic MCP service, or
a price per successful episode. The final 1,233 ticks of the pair ran alone.

For stock 4.1 vs 4.2 and the isolated #1982 collision experiment, see the
[fixed-pose and dynamic EPA checks](warp-epa.md).

## GPU replay and phase checks

```sh
make mjlab41-record      # replay turn2_official + finish2y65 with native MuJoCo
make mjlab41-windows     # same nine snapshots on local mjlab/Warp
# Paid calls in the selected workspace (one L4, persistent compiled kernel cache):
PYTHONPATH=. modal run --detach experiments/probes/modal_apps/mjlab_check.py
PYTHONPATH=. modal run --detach experiments/probes/modal_apps/mjlab_check.py --action windows
PYTHONPATH=. modal run --detach experiments/probes/modal_apps/mjlab_check.py --action suite --deterministic
```

The batch probe holds a **fixed pelvis** for 100 ticks, with identical commands
across worlds. Rates include the rollout's reset, control transfer and host state
and sensor export, not camera capture or policy inference. At 16 worlds the
renderer reads the same Warp arrays, checks camera isolation by changing just
one head joint by 0.1 rad, then restores it. This is a separate measurement.

The window probe uses the **floating** archived teacher, not a closed-loop
student. Native playback checks the original applied controls and positions.
Each 100 ms window independently restores pose, velocity, solver warm start,
material and dose state. It then verifies the native reconstruction, dispatches
identical controls and feed-forward torque at device precision, checks the
actual uploaded basket mass each tick and stops at the original physical guard.
For early stops compare both trajectories only over their common prefix.
The archive uses the column model, not the later airborne-granule model.

A successful Modal call only means that a report was produced. Inspect each
window's `passed`, `steps` and `failure` fields. A zero-load finger with no Warp
contacts and a negative `native_distance_um` indicates native narrowphase sees
penetration on the same reported transforms. Do not mask this discrepancy by
changing the force threshold. Results live in `out/mjlab/`, including
`physics41_gpu.json`, `windows41_gpu.json` and `suite41_gpu_det.json`.

### Measured on NVIDIA L4, CUDA graphs, 4.1.0

| Worlds | Aggregate world-steps/s | Simulated seconds per wall second per world |
|---:|---:|---:|
| 16 | 14,797 | 0.925 |
| 32 | 29,228 | 0.913 |
| 64 | 55,043 | 0.860 |
| 128 | 105,758 | 0.826 |
| 256 | 178,725 | 0.698 |

These rates are for 100-step fixed-base replays, not the host-controlled
split-step path. Cold compilation and initialization took 368 s. At batch 16
rendering alone took 0.208 ms per world for 256×192. Changing only world 0's
head pitch altered 56.2% of its depth pixels by more than 1 mm, left the other
15 worlds unchanged, and restoring the joint restored the depth buffer exactly.

The nine 100-tick control windows are **not** a continuous rollout. Eight reached
the end on the L4. At press onset, tick 30 of the window, the thumb load fell
from the reference 12.31 N to 0 and the unmodified grasp guard stopped playback.
The independently restored peak-pressure window still reached 50.857 N vs
50.855 N native. This is not a successful full press. Three windows stopped on
the CPU version of Warp (fill, tamper carry and press onset). On those CPU stops,
MuJoCo reported 6–12 micrometres of penetration for a finger–handle pair absent
from the Warp contact list. Raising CCD iterations from 35 to 80 did not resolve it.

Full determinism (contacts, constraint ordering, atomics) needs much larger solver
scratch space. At 256 worlds the Warp 4.1 sparse solver requested a 3,063,710,975
element dimension, beyond its signed int32 bound. The deterministic probe therefore
uses 16 worlds. It gave 626 world-steps/s and identical replicas but still lost
the left thumb at the same tick in the press-onset window. Native narrowphase
on the Warp transforms measured −11.38 µm between the left thumb and sleeve_11;
Warp reported zero contacts for that pair. No tolerance or force threshold is relaxed.

## Continuous feedback on L4 (archived columns, not hybrid-2)

The original meshes lost grip at ticks 7,255 / 59,545 (turn2) and 5,766 / 59,552
(turn3). With the opt-in capsule profile, turn2 advanced to tick 17,381, then
failed the seated-basket requirement at 50.77% dose. These jobs preceded the
pinned export optimization; the capsule job used device tactile projection.
See out/mjlab/continuous_mjlab_gpu{_both,_cap2_capsules}.json. No full cycle
has been validated on Warp. Do not mix these samples with accepted native runs.

## Tactile seating probe (development trajectories only)

The archived feedforward controller remains in the loop. Optional SeatSupport
reads only latched pressure, right index joint position and the nominal left arm
goal. A sustained isolated right index press with a loaded left grasp arms it.
When the left middle-minus-index pressure balance falls, the existing IK servo
lowers its wrist target at up to 4 µm/tick. The correction decays when the goal
moves or the grasp/pointing condition clears. This does not set a body pose,
add an external wrench, change the target force threshold or use the judge.


From the repository root:

```sh
# Continuous from reset; stop at full dose. NOT a complete physical cycle.
make mjlab-continuous CASE=2 OPTIONS="--pad-radius 2 --capsules --preload-mm 0.4 --balance-n 4 --fast-release --dose-only"
# Third pad and earlier intervention. Omit --dose-only to run to the end or first failure.
make mjlab-continuous CASE=3 OPTIONS="--pad-radius 2 --capsules --middle --preload-mm 0.6 --balance-n 6 --dose-only"
```

During a hold the default uses a slower release (~500 ms), while --fast-release
restores the original symmetric ~83 ms filter. Both disengage normally on
withdrawal. The JSON under out/mjlab/ separates prefix and cycle results. A successful dose
probe does not override the full referee's incomplete/physical=false result.
All tests here use the historical columns material, not hybrid-2. On GTX 1650:

- Turn2, two patched fingers, no preload: lost fork support at tick 17,378
  (0 N; grip 13.81 / 7.65 / 6.65 N; tilt 0.23°). With 0.4 mm limit and 4 N
  balance setpoint: peak correction 0.244 mm, full 3,500-tick dose, minimum fork
  load 0.776 N, maximum tilt 0.291°, loaded return. Grasp then failed on the mat
  at tick 35,769; all three fingers had positive clearance (~104–132 µm).
- Turn3 with two patches lost middle contact at tick 8,166 (native distance
  −14.45 µm on the same transforms). --middle adds inscribed spheres to the
  remaining distal hull. With all three patches and 0.4 mm / 4 N, the interrupt
  shifted to tick 15,962: fork 0.215 N while the button was still pressed.
- Both trajectories, three pads, 0.55 mm / 6 N with --fast-release: turn2
  interrupted at 87.37% dose (fork 0.079 N), while turn3 completed dosing
  (minimum fork 2.083 N) and loaded return but the tamper hit rim_9 on step
  46,736. Always compare step counts, not rounded floating-point simulator time.
- Same profile for both cases: --pad-radius 2 --capsules --middle --preload-mm 0.6
  --balance-n 6 with slow release. One continuous reset-to-dose run per case
  completed 3,500 dose ticks, stopping at 19,104 and 19,112. Minimum fork load
  1.768 / 2.147 N; minimum finger load 3.425 / 3.494 N; peak correction 0.461 /
  0.456 mm. These were dose-only runs; neither is evidence of full-cycle success.
  The final sample loaded only the first rail in each run, so stability under
  disturbances remains unverified.

## Experimental finger contact patches

By default the pad experiment modifies only the left thumb and index distal
contact hulls; --middle adds the middle finger. It does not change the visible
mesh, body mass, inertia, fingertip friction, contact dimensionality, handle or
controller. `coforobo/scene/finger_caps.py` clips a 60 µm cap from each affected
convex segment and adds inscribed balls. The second variant connects neighboring
thumb sites along the pad with capsules of the smaller end radius. The endpoint
balls fit inside the original hull, so by convexity the entire capsule fits too.
Tests check containment and the maximum recession against the original convex
colliders, not against the nonconvex visual triangles.

The local cap normals were chosen from turn2 contact positions. Turn3 is a second
development trajectory, not a held-out task acceptance set. The capsule variant
was motivated by a gap between adjacent spheres on turn3. Original models and
archive replay remain unchanged. The experimental class is `CapStation`, not
`BareStation`.

```sh
# Generate snapshots using the original geometry. Repeat with --case 3.
COFOROBO_ROBOT=h2 MUJOCO_GL=egl .venv/bin/python -m coforobo.scripts.mjlab_windows --record --case 2
# Compare the two simulation engines with matching candidate geometry.
COFOROBO_SIM=mjlab COFOROBO_DEVICE=cpu COFOROBO_ROBOT=h2 MUJOCO_GL=egl \
  wbc/.venv/bin/python \
  -m coforobo.scripts.mjlab_windows --case 2 --pad-radius 2 --capsules
# Paid GPU probe, both development trajectories in one container.
PYTHONPATH=. modal run --detach experiments/probes/modal_apps/mjlab_check.py \
  --action windows --case 0 --pad-radius 2 --capsules
# Native continuous feedback replay, not a Warp rollout. Repeat with --case 3.
COFOROBO_SIM=native COFOROBO_ROBOT=h2 MUJOCO_GL=egl .venv/bin/python -m coforobo.scripts.mjlab_windows \
  --continuous --case 2 --pad-radius 2 --capsules
```

Omit `--capsules` for spheres, or omit both pad options for the original hulls.
Window reports compare candidate Warp to candidate native, with the separate
`candidate` block measuring native changes relative to the archived geometry.
If the candidate fails native playback, no Warp result is claimed for that window.
Independent 100 ms restores can pass even if the continuous trajectory fails.

With the 2 mm nominal radius, thumb capsules and index spheres passed all 18
windows on both Warp CPU and L4. The largest short-window basket deviation
between candidate Warp GPU and candidate native was 0.038 mm. The reference
native geometry passed both continuous nominal replays. With spheres alone
neither completed; with the capsule variant turn3 completed (59,552 ticks) but
turn2 hit the rim (tamper_base / rim_22) at 48.959 s. This is a regression,
so the experimental profile is not enabled by default. These continuous tests
use native feedback replay, not an end-to-end Warp run or autonomous policy.
