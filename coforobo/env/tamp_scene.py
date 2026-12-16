"""Bottomless H2 station. The puck is a yielding layer, not a particle simulation."""


from __future__ import annotations

from collections.abc import Callable

import mujoco as mj
import numpy as np

from coforobo.control.controller import Controller
from coforobo.control.fusion import Fusion
from coforobo.control.proprio import JOINTS
from coforobo.env.powder import Powder
from coforobo.env.station import StationCycle
from coforobo.policy.pickup_bc import place
from coforobo.scene.grind import CycleError
from coforobo.scene.tools import portafilter, tamper
from coforobo.types import ContactPair

VERSION = 'mat-tamp-v2'
PATCHES = 7
PARK = np.array([.425, -.075])  # reachable part of the same rubber mat
TOP, STROKE = .017, .0035


def scene(pose: np.ndarray, *, powder: Powder | None = None, refined: bool = False,
          configure: Callable[[mj.MjSpec], None] | None = None, fixed: bool = False) -> mj.MjModel:
    spec = portafilter.build_spec()
    spec.body('tamper').pos[:2] = PARK
    # Rubber fingertips against wood. These approximate contact parameters are not hardware data.
    knob = spec.geom('tamper_knob')
    knob.condim, knob.priority = 6, 2
    knob.friction[:] = [1.2, .006, .001]
    knob.solref[:] = [.004, 1]
    knob.solimp[:] = [.95, .99, .0002, .5, 2]
    # Compile at the largest extent so compaction never exceeds the static BVH.
    bed = spec.geom('grounds')
    bed.density = 0.
    bed.size[:2] = [.0285, .020]
    bed.pos[2] = TOP-.020
    # One central and six peripheral surface samples. Sphere/flat contacts avoid
    # the unstable side normals seen with two nearly coaxial cylinders at release.
    spec.geom('tamper_base').conaffinity |= 4
    for i in range(PATCHES):
        angle = (i-1)*np.pi/3
        radius = .019 if i else 0.
        spec.body('basket').add_geom(name=f'bed_{i}', type=mj.mjtGeom.mjGEOM_SPHERE,
            pos=[radius*np.cos(angle), radius*np.sin(angle), TOP-.006], size=[.006, 0., 0.],
            density=0., rgba=[0., 0., 0., 0.], priority=2, contype=4, conaffinity=0,
            friction=[.25, .001, .0001], solref=[.009, 1.], solimp=[.75, .96, .001, .5, 2])
    if powder is not None:
        powder.install(spec)
    if refined:
        from coforobo.scene.tool_geometry import install
        install(spec)
    if configure is not None:
        configure(spec)
    if fixed:
        # Fixed torso for state-space expert training: remove the floating base
        # completely, so inverse dynamics and position servos see a grounded robot.
        spec.delete(spec.joint('floating_base_joint'))
    model = spec.compile()
    place(model, pose[:3])
    model.body('grinder').pos[:2] += pose[3:]
    expected_nq = 60 if fixed else 67
    if (model.nq != expected_nq or model.neq or model.opt.timestep != .001 or
            not np.allclose([model.body(b).mass.item() for b in ('basket', 'tamper')], [.380, .294])):
        raise ValueError('Unexpected tamping scene')
    if powder is None:
        surface(model, 0., 0.)
    else:
        powder.apply(model, 0.)
    return model


def surface(model: mj.MjModel, fill: float, compression: float | np.ndarray) -> None:
    """Material state only. No robot, portafilter or tamper pose is prescribed."""
    bed = model.geom('grounds')
    if not (0 <= fill <= 1 and bool(np.all(np.asarray(compression) >= 0)) and bool(np.all(np.asarray(compression) <= STROKE))):
        raise ValueError('Invalid coffee material state')
    start = model.geom('bed_0').id
    model.geom_contype[start:start+PATCHES] = 4 if fill == 1. else 0
    model.geom_size[start:start+PATCHES, 0] = .006-compression
    bed.rgba[3] = min(1., fill*8)
    thickness = max(.0001, .040*fill-compression)
    bed.size[1] = thickness/2
    bed.pos[2] = TOP-.040+thickness/2


def compact(depth: float, normal_n: float, dt: float = .001) -> float:
    # Rate-dependent plastic settlement with hardening. Illustrative, not calibrated for a roast.
    resistance = 3. + 12.*(depth/STROKE)**2
    return min(STROKE, depth + dt*.0018*max(0., normal_n-resistance))


class TampFusion(Fusion):
    """Differentiate a curled gripping finger from the extended button finger."""
    index_joint = JOINTS.index('right_hand_index_0_joint')

    def index_limit(self) -> float:
        # Experimental grip diagnostic, not a hardware limit. The physical button
        # is still checked separately against 6 N by StationCycle at every step.
        if self.packet is None:
            return super().index_limit()
        return 35. if self.packet.q[self.index_joint] > 1.3 else super().index_limit()


class TampCycle(StationCycle):
    """Unchanged pickup and dose checks, then a supported descent with continuous left grasp."""
    returned = False
    stable = 0
    compression: float | np.ndarray = 0.
    palm_n = 0.

    def lost_grasp(self, grip: bool | np.ndarray, on_mat: bool, height: float) -> bool:
        if self.returned:
            return not grip or height < -.003
        return super().lost_grasp(grip, on_mat, height)

    def contacts(self, phase: str) -> ContactPair:
        m, d = self.model, self.data
        grip, right, patches = np.zeros(3), np.zeros(3), np.zeros(PATCHES)
        base = heel = park = press = fork = tamp = shear = 0.
        wrench = np.empty(6)
        for i in range(d.ncon):
            c = d.contact[i]
            a, b = c.geom
            bodies = set(m.geom_bodyid[c.geom])
            if (a in self.ground or b in self.ground) and self.feet & bodies:
                continue
            names = {self.names[a], self.names[b]}
            mj.mj_contactForce(m, d, i, wrench)
            n = wrench[0]
            if names == {'basket_base', 'fork'}:
                fork += n
            elif names == {'cap', 'finger_pad'}:
                press += n
            elif names == {'mat', 'basket_base'}:
                base += n
            elif names == {'mat', 'heel'}:
                heel += n
            elif names == {'mat', 'tamper_base'}:
                park += n
            elif 'handle' in names and self.digits.keys() & bodies:
                digit, = self.digits.keys() & bodies
                grip[self.digits[digit]] += n
            elif 'tamper_knob' in names and getattr(self, 'palm_id', None) in bodies:
                self.palm_n += n
            elif 'tamper_knob' in names and self.right.keys() & bodies:
                digit, = self.right.keys() & bodies
                right[self.right[digit]] += n
            elif 'tamper_base' in names and self.patches.keys() & names:
                key, = self.patches.keys() & names
                patches[self.patches[key]] += n
                tamp += n
                shear += np.linalg.norm(wrench[1:3])
            else:
                parts = [m.geom(g).name or m.body(m.geom_bodyid[g]).name for g in c.geom]
                raise CycleError(f'Unexpected contact at {d.time:.3f}: {parts}')
        for k, v in dict(grip_n=grip, mat_n=base+heel, base_n=base, heel_n=heel, park_n=park,
                         right_n=right, tamp_n=tamp, patch_n=patches, shear_n=shear, depth=self.compression).items():
            self.trace[k].append(v)
        return fork, press

    def __init__(self, model: mj.MjModel, initial: np.ndarray, controller: Controller,
                 *, powder: Powder | None = None) -> None:
        super().__init__(model, {'init': lambda _: initial}, initial_path='init')
        from coforobo.scene.tool_geometry import group
        self.names = [group(model.geom(i).name) for i in range(model.ngeom)]
        self.powder = powder
        if powder is not None:
            self.compression = powder.depth
        self.controller = controller
        controller.servo.observer = controller.fusion = TampFusion()
        self.patches = {f'bed_{i}': i for i in range(PATCHES)}
        self.right = {model.body(f'right_hand_{name}_{j}_link').id: k
                      for k, name in enumerate(('thumb', 'middle', 'index')) for j in (1, 2) if name == 'thumb' or j == 1}
        from coforobo.control.dex3 import Dex3Skin
        from coforobo.control.proprio import SensorBus
        self.bus, self.skin = SensorBus(model), Dex3Skin(model)

    def command(self, desired: np.ndarray, speed: np.ndarray) -> np.ndarray:
        return self.controller.command(self.bus.read(self.data.sensordata), desired, speed)

    def _latch_feedback(self) -> None:
        self.bus.latch(self.data.sensordata, self.physics.tactile(self.skin,self.data))

    def step(self, phase: str | np.ndarray, target: np.ndarray | None = None) -> str | bool | None:
        goal_target = phase if target is None else target
        if not isinstance(goal_target, np.ndarray):
            raise TypeError('Missing target')
        if self.powder is None:
            surface(self.model, self.dose, self.compression)
        else:
            self.powder.apply(self.model, self.dose)
        problem = super().step(goal_target)
        self._latch_feedback()
        if self.powder is None:
            if isinstance(self.compression, np.ndarray):
                raise TypeError('Scalar compression required without powder')
            self.compression = compact(self.compression, self.trace['tamp_n'][-1])
        else:
            self.compression = self.powder.advance(self.trace['patch_n'][-1])
        settled = self.dose == 1 and self.trace['steady'][-1] and self.trace['fork_n'][-1] < .25
        self.stable = self.stable+1 if settled else 0
        self.returned |= self.stable >= 1500
        self.trace['force_vectors'].append(np.stack([self.data.sensor('judge_'+s).data for s in ('fork', 'pad')]))
        if self.trace['right_n'][-1].sum() > .5 and not self.returned:
            return 'Tamper touched before loaded return'
        return problem


def assets() -> dict[str, str]:
    return dict(environment=VERSION, portafilter=portafilter.VERSION, tamper=tamper.VERSION)
