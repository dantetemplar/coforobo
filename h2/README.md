# Coforobo H2 robot layer

Robot-only part of the H2 extension, usable from plain MuJoCo and from the
`wbc/` mjlab extension without importing mjlab, warp or torch.

- `coforobo_h2.drives` — official Unitree H2 drive table (`experiments/drives.py`
  is a compatibility re-export). Single source of truth for body-joint Kp/Kd,
  effort limits, velocity limits and armature. Dex3 hand joints are untouched.
- `coforobo_h2.assembly` — bundles the floating-base H2 MJCF: bare H2 from
  `assets/h2`, articulated Dex3-1 hands bolted to the wrists from
  `assets/g1` (MuJoCo Menagerie donor), two fixed stereo head cameras
  (`head_left`, `head_right`), and position servos wrapping the torque motors.
- `coforobo_h2.stereo` — numpy-only head stereo: `StereoPair`, `capture`,
  `project`, `on_plane` and virtual pinhole constants. Coffee-specific
  perception (rim/handle detection, preview) stays in root `head_camera.py`,
  which re-exports these names.
- `coforobo_h2.proprio` — H2 sensor boundary: SDK2 PR joint order (31 body +
  14 Dex3-1), IMU offsets from the URDF, `instrument(spec)` telemetry hookup,
  `actuator_map` and `SensorBus` (`Packet` keeps q/dq/tau, IMU and touch).
  `experiments/proprio.py` is a compatibility re-export.
- `coforobo_h2.model` — `spec(path)` / `load(path)` build an MJCF with the drive
  table applied; with no path they assemble the bundled robot; `pd_gains(path)`
  returns per-joint gains (drives for body joints, XML values for hands).
- `coforobo_h2.params` — shared robot metadata (anchor body, feet, sole offset,
  action scale, IMU name, pelvis height, stereo camera geometry, hand sides).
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
