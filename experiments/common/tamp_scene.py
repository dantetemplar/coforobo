"""Bottomless H2 station. The puck is a yielding layer, not a particle simulation."""
import mujoco as mj
import numpy as np

from coforobo.world.grind import CycleError
from coforobo.world.pickup_bc import place
from mcp_flow import portafilter, tamper
from experiments.common.station import StationCycle
from experiments.common.fusion import Fusion
from experiments.common.proprio import JOINTS

VERSION = 'mat-tamp-v2'
PATCHES = 7
PARK = np.array([.425, -.075])  # reachable part of the same rubber mat
TOP, STROKE = .017, .0035


def scene(pose, *, powder=None, refined=False, configure=None):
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
        from experiments.common.tool_geometry import install
        install(spec)
    if configure is not None:
        configure(spec)
    model = spec.compile()
    place(model, pose[:3])
    model.body('grinder').pos[:2] += pose[3:]
    if (model.nq != 67 or model.neq or model.opt.timestep != .001 or
            not np.allclose([model.body(b).mass.item() for b in ('basket', 'tamper')], [.380, .294])):
        raise ValueError('Unexpected tamping scene')
    if powder is None:
        surface(model, 0., 0.)
    else:
        powder.apply(model, 0.)
    return model


def surface(model, fill, compression):
    """Material state only. No robot, portafilter or tamper pose is prescribed."""
    bed = model.geom('grounds')
    if not (0 <= fill <= 1 and 0 <= compression <= STROKE):
        raise ValueError('Invalid coffee material state')
    start = model.geom('bed_0').id
    model.geom_contype[start:start+PATCHES] = 4 if fill == 1. else 0
    model.geom_size[start:start+PATCHES, 0] = .006-compression
    bed.rgba[3] = min(1., fill*8)
    thickness = max(.0001, .040*fill-compression)
    bed.size[1] = thickness/2
    bed.pos[2] = TOP-.040+thickness/2


def compact(depth, normal_n, dt=.001):
    # Rate-dependent plastic settlement with hardening. Illustrative, not calibrated for a roast.
    resistance = 3. + 12.*(depth/STROKE)**2
    return min(STROKE, depth + dt*.0018*max(0., normal_n-resistance))


class TampFusion(Fusion):
    """Differentiate a curled gripping finger from the extended button finger."""
    index_joint = JOINTS.index('right_hand_index_0_joint')

    def index_limit(self):
        # Experimental grip diagnostic, not a hardware limit. The physical button
        # is still checked separately against 6 N by StationCycle at every step.
        return 35. if self.packet.q[self.index_joint] > 1.3 else super().index_limit()


class TampCycle(StationCycle):
    """Unchanged pickup and dose checks, then a supported descent with continuous left grasp."""
    returned = False
    stable = 0
    compression = 0.

    def lost_grasp(self, grip, on_mat, height):
        if self.returned:
            return not grip or height < -.003
        return super().lost_grasp(grip, on_mat, height)

    def contacts(self, phase):
        m, d = self.model, self.data
        grip, right, patches = np.zeros(3), np.zeros(3), np.zeros(PATCHES)
        base = heel = park = press = fork = tamp = shear = 0.
        wrench = np.empty(6)
        for i, c in enumerate(d.contact):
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

    def __init__(self, model, initial, controller, *, powder=None):
        super().__init__(model, {'init': lambda _: initial}, initial_path='init')
        from experiments.common.tool_geometry import group
        self.names = [group(model.geom(i).name) for i in range(model.ngeom)]
        self.powder = powder
        if powder is not None:
            self.compression = powder.depth
        self.controller = controller
        controller.servo.observer = controller.fusion = TampFusion()
        self.patches = {f'bed_{i}': i for i in range(PATCHES)}
        self.right = {model.body(f'right_hand_{name}_{j}_link').id: k
                      for k, name in enumerate(('thumb', 'middle', 'index')) for j in (1, 2) if name == 'thumb' or j == 1}
        from experiments.common.dex3 import Dex3Skin
        from experiments.common.proprio import SensorBus
        self.bus, self.skin = SensorBus(model), Dex3Skin(model)

    def command(self, desired, speed):
        return self.controller.command(self.bus.read(self.data.sensordata), desired, speed)

    def step(self, target):
        if self.powder is None:
            surface(self.model, self.dose, self.compression)
        else:
            self.powder.apply(self.model, self.dose)
        problem = super().step(target)
        self.bus.latch(self.data.sensordata, self.skin.sample(self.data))
        if self.powder is None:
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


def assets():
    return dict(environment=VERSION, portafilter=portafilter.VERSION, tamper=tamper.VERSION)
