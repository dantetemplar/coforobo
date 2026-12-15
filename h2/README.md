# Coforobo H2 robot layer

Robot-only part of the H2 extension, usable from plain MuJoCo and from the
`wbc/` mjlab extension without importing mjlab, warp or torch.

Sources: H2 body from [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco)
and [unitree_ros](https://github.com/unitreerobotics/unitree_ros); Dex3-1 hands from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (`unitree_g1`);
drives match the official `UNITREE_H2_CFG` from
[unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) and
[unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab)
(`src/assets/robots/unitree_h2/h2_constants.py`). Dex3 hands are outside the body table. No separate
qfrc compensator is used: `drives.sync_servo` synchronizes the control-layer servo kp/kv.

Drives: `drives.py` — the official `UNITREE_H2_CFG` from `unitree_rl_lab` (isaaclab3.0),
single mode: legs 200/4, waist 150/3, arms 40/2, wrists 20/1, `armature=0.01`,
Unitree torque/velocity limits; the same values are in `unitree_rl_mjlab`.

Assets live in `src/coforobo_h2/assets/`; `data/h2` and the hand STLs in `data/g1` are
symlinks to them. Sources at pinned commits:

- **H2 body** — [h2_mujoco.xml](https://github.com/unitreerobotics/unitree_mujoco/blob/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/unitree_robots/h2/h2_mujoco.xml)
  and [STL meshes](https://github.com/unitreerobotics/unitree_mujoco/tree/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/unitree_robots/h2/meshes)
  from [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco) (`1eb6642e`).
- **Bare wrists and URDF** — [H2.urdf](https://github.com/unitreerobotics/unitree_ros/blob/42af0795621533717003885bdcbe1c88266a1ce4/robots/h2_description/H2.urdf)
  and [meshes](https://github.com/unitreerobotics/unitree_ros/tree/42af0795621533717003885bdcbe1c88266a1ce4/robots/h2_description/meshes)
  (`left/right_wrist_yaw_link.stl` without static hands) from
  [unitree_ros](https://github.com/unitreerobotics/unitree_ros) (`42af0795`).
- **Dex3-1 hands** — [g1_with_hands.xml](https://github.com/google-deepmind/mujoco_menagerie/blob/526cc497b73413ecd990200b926be9357c6e6b26/unitree_g1/g1_with_hands.xml)
  and [16 STLs](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26/unitree_g1/assets)
  (G1 with hands donor, 7 DOF per hand) from
  [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (`526cc497`).
- **Drives** — [unitree.py](https://github.com/unitreerobotics/unitree_rl_lab/blob/isaaclab3.0/source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree.py)
  from [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) (branch `isaaclab3.0`) and
  [h2_constants.py](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/9a8e1313c762e7f21ca9543950c8323a7d24e230/src/assets/robots/unitree_h2/h2_constants.py)
  from [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab).

`unitree_rl_mjlab` is not a drop-in asset replacement: its H2 has no head joints and no
articulated hands (only rigid `*_hand_link`s), different wrist offsets, and no actuators
or URDF. Replacing the body would break the 31+14 SDK2 joint order and the `h2/` tests.

- `coforobo_h2.drives` — official Unitree H2 drive table. Single source of truth for body-joint Kp/Kd,
  effort limits, velocity limits and armature. Dex3 hand joints are untouched.
- `coforobo_h2.assembly` — bundles the floating-base H2 MJCF: bare H2 from
  `assets/h2`, articulated Dex3-1 hands bolted to the wrists from
  `assets/g1` (MuJoCo Menagerie donor), two fixed stereo head cameras
  (`head_left`, `head_right`), and position servos wrapping the torque motors.
- `coforobo_h2.stereo` — numpy-only head stereo: `StereoPair`, `capture`,
  `project`, `on_plane` and virtual pinhole constants. Coffee-specific
  perception (rim/handle detection, preview) lives in
  `coforobo/perception/head_camera.py`.
- `coforobo_h2.proprio` — H2 sensor boundary: SDK2 PR joint order (31 body +
  14 Dex3-1), IMU offsets from the URDF, `instrument(spec)` telemetry hookup,
  `actuator_map` and `SensorBus` (`Packet` keeps q/dq/tau, IMU and touch).
- `coforobo_h2.model` — `spec(path)` / `load(path)` build an MJCF with the drive
  table applied; with no path they assemble the bundled robot; `pd_gains(path)`
  returns per-joint gains (drives for body joints, XML values for hands).
- `coforobo_h2.params` — shared robot metadata (anchor body, feet, sole offset,
  pelvis height, stereo camera geometry, hand sides). Task/mjlab names such as
  IMU sensor path and action scale live with the WBC task, not in this package.
- Task-specific whole-body stabilisation (`Servo`) lives in `coforobo/control/servo.py`.
- `coforobo_h2.resources` — paths to the bundled assets; `data/h2` and the G1
  hand meshes in `data/g1` are symlinks to them for older scripts.

Plain MuJoCo:

```python
from coforobo_h2 import assembly, model

tree = assembly.h2_model()   # standalone H2 + Dex3-1 hands + stereo cameras
m = model.load()             # same, compiled with the official drive table
m2 = model.load("out/wbc_pickup_h2.xml")  # generated MJCF, same drive table
```

wbc-mjlab (`wbc/src/coforobo_wbc/register.py`):

```python
from coforobo_h2 import model as h2_model
from coforobo_h2 import params as h2
from mjlab.actuator.xml_actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg


class H2Servos(XmlActuatorCfg):
    xml = ROBOT_XML  # generated MJCF, e.g. out/wbc_pickup_h2.xml

    @property
    def stiffness(self):
        return h2_model.pd_gains(self.xml)[0]

    @property
    def damping(self):
        return h2_model.pd_gains(self.xml)[1]


robot = EntityCfg(
    spec_fn=lambda: h2_model.spec(ROBOT_XML),  # drives applied to the MjSpec
    init_state=EntityCfg.InitialStateCfg(pos=(0., 0., h2.PELVIS_Z)),
    articulation=EntityArticulationInfoCfg(
        actuators=(H2Servos(target_names_expr=(".*_joint",)),)
    ),
)
```

`spec_fn` compiles the MJCF with the official drive table applied, while
`H2Servos.stiffness` / `H2Servos.damping` expose the same gains to the
tracking-params exporter (body joints from `drives`, Dex3 hands from the XML).
Both runtimes therefore see the same actuators.
