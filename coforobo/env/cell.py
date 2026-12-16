"""Barista cell v3. Plant and referee only; resets have no access to action generation."""


from __future__ import annotations

from dataclasses import dataclass
from typing import Self

import mujoco as mj
import numpy as np

from coforobo.control.controller import Controller
from coforobo.env.bed import Bed
from coforobo.env.demo import reset_scene
from coforobo.env.disturb import LINKS
from coforobo.env.powder import Batch
from coforobo.env.tamp_scene import PARK, TampCycle, scene
from coforobo.scene import grinder_fork
from coforobo.types import ContactPair, JsonObject

VERSION = 'barista-cell-3.2'
PREVIOUS = 'barista-cell-3.1'


def restore_domain(info):
    import mujoco as mj

    if info['environment'] not in (PREVIOUS, VERSION) or info['mujoco'] != mj.__version__:
        raise ValueError('Cell or solver changed')
    args = dict(info['domain'])
    args['peaks'] = info['environment'] == VERSION
    return Domain.from_record(args)


@dataclass(frozen=True)
class Domain:
    seed: int
    pose: tuple
    park: tuple
    batch: Batch
    friction: tuple
    pad_time: float
    gain: float
    com: tuple
    light: float
    tint: tuple
    lag_ms: int
    rgb_lag_ms: int
    noise: float
    pulse: tuple
    peaks: bool = True
    fork: str = grinder_fork.LEGACY  # absent in archived domain dictionaries

    @classmethod
    def from_record(cls, domain: JsonObject) -> Self:
        batch = domain['batch']
        if not isinstance(batch, dict):
            raise TypeError('Domain batch must be an object')
        return cls(
            seed=int(domain['seed']),
            pose=tuple(domain['pose']),
            park=tuple(domain['park']),
            batch=Batch(loose=float(batch['loose']), slope=float(batch['slope']),
                        azimuth=float(batch['azimuth']), hardness=float(batch['hardness'])),
            friction=tuple(domain['friction']),
            pad_time=float(domain['pad_time']),
            gain=float(domain['gain']),
            com=tuple(domain['com']),
            light=float(domain['light']),
            tint=tuple(domain['tint']),
            lag_ms=int(domain['lag_ms']),
            rgb_lag_ms=int(domain['rgb_lag_ms']),
            noise=float(domain['noise']),
            pulse=tuple(domain['pulse']),
            peaks=bool(domain.get('peaks', True)),
            fork=str(domain.get('fork', grinder_fork.LEGACY)),
        )

    @classmethod
    def draw(cls, seed: int, *, stress: str | None = None,
         fork: str = grinder_fork.VERSION) -> Self:
        if stress and stress not in (*LINKS, 'basket', 'tamper'):
            raise ValueError('Unknown disturbance site')
        # Independent streams; matched quiet/stress resets and separate sensor noise RNG.
        rng = np.random.default_rng([seed, 310])
        u = rng.uniform
        pose = reset_scene(seed, vary_station=True)
        park = PARK+u(-.006, .006, 2)
        batch = Batch(u(.0132, .01365), u(.00025, .0008), u(-np.pi, np.pi), u(.9, 1.1))
        pulse = ()
        if stress:
            tool = stress in ('basket', 'tamper')
            at = 36000 if stress == 'tamper' else 6600
            disturbance = np.random.default_rng([seed, 311]).uniform
            force = disturbance(1., 3.) if tool else disturbance(8., 28.)
            a = disturbance(-np.pi, np.pi)
            pulse = (LINKS.get(stress, stress), int(at+disturbance(0, 400)), int(disturbance(30, 75)),
                     force*np.cos(a), force*np.sin(a))
        return cls(seed, tuple(pose), tuple(park), batch, (u(1.55, 1.85), u(.78, 1.02), u(.75, 1.05)),
                   u(.00565, .00615), u(.99, 1.01), tuple(u(-.001, .001, 3)),
                   u(.75, 1.2), tuple(u(.8, 1.15, 3)), int(rng.integers(1, 6)),
                   int(rng.integers(12, 46)), u(.6, 1.4), pulse, fork=fork)

    def configure(self, spec: mj.MjSpec) -> None:
        spec.body('tamper').pos[:2] = self.park
        spec.body('basket').ipos[:] += self.com
        grinder = spec.body('grinder')
        if self.fork in (grinder_fork.LONG, grinder_fork.VERSION):
            grinder_fork.install(spec, self.fork)
        elif self.fork == grinder_fork.LEGACY:
            fork = spec.geom('fork')
            for g, sign in ((fork, 1), (grinder.add_geom(name='fork_b', type=mj.mjtGeom.mjGEOM_BOX), -1)):
                g.size[:] = [.022, .004, .003]
                g.pos[:] = [.022, sign*.016, .123]
                g.contype, g.conaffinity, g.group = 1, 3, 0
                g.rgba[:] = [.53, .58, .62, 1.]
        else:
            raise ValueError('Unknown grinder fork: '+self.fork)
        # A visible short discharge lip and an actual machine-side light, not a HUD.
        grinder.add_geom(name='run_lamp', type=mj.mjtGeom.mjGEOM_SPHERE, size=[.011, 0., 0.],
                         pos=[-.014, .038, .258], contype=0, conaffinity=0, density=0.)
        grinder.add_geom(name='spout', type=mj.mjtGeom.mjGEOM_CYLINDER, size=[.007, .005, 0.],
                         pos=[.001, 0., .179], rgba=[.35, .37, .39, 1.], contype=1, conaffinity=3)
        # Fill the missing sloping steel shoulder above the base (not the walnut neck).
        from coforobo.scene.tools.tamper import parts
        steel = parts()['tamper_steel'].vertices
        spec.add_mesh(name='shoulder', uservert=steel[steel[:, 2] >= .0105].ravel().tolist())
        spec.body('tamper').add_geom(name='shoulder', type=mj.mjtGeom.mjGEOM_MESH, meshname='shoulder',
                                     density=0., rgba=[0., 0., 0., 0.], contype=1, conaffinity=3)
        # Close missing collision bands at the holder flange and lower basket wall.
        for j in range(24):
            a = j*np.pi/12
            for key, r, w, z, h in [('flange', .0368, .0022, .0075, .002),
                                    ('wall', .0277, .00065, -.0215, .0035)]:
                spec.body('basket').add_geom(name=f'{key}_{j}', type=mj.mjtGeom.mjGEOM_BOX,
                    size=[w, r*.132, h], pos=[r*np.cos(a), r*np.sin(a), z],
                    quat=[np.cos(a/2), 0., 0., np.sin(a/2)], density=0., rgba=[0., 0., 0., 0.],
                    contype=2, conaffinity=1)

    def build(self, *, material: Bed | None = None, fixed: bool = False) -> tuple[mj.MjModel, Bed]:
        bed = Bed(self.batch, peaks=self.peaks) if material is None else material
        m = scene(np.array(self.pose), powder=bed, refined=True, configure=self.configure, fixed=fixed)
        for j in range(m.ngeom):
            g = m.geom(j)
            if g.name.startswith('wood_'):
                # Approximate combined compliance of pad and wood. Not a calibrated Dex3 material.
                g.solref[0] = self.pad_time
                g.solimp[:3] = [.80, .84, .001]
                g.friction[0] = self.friction[1]
            if g.name.startswith('sleeve_'):
                g.friction[0] = self.friction[0]
        m.geom('mat').friction[0] = self.friction[2]
        m.actuator_gainprm[17:, 0] *= self.gain
        m.actuator_biasprm[17:, 1] *= self.gain
        m.light_diffuse[:] *= self.light
        m.mat('walnut').rgba[:3] *= self.tint
        m.geom('handle').rgba[:3] *= self.tint
        m.geom('counter').rgba[:3] *= self.tint[::-1]
        tamper = m.joint('tamper_free').qposadr.item()
        if not np.allclose(m.qpos0[tamper:tamper+2], self.park):
            raise ValueError('Invalid free tamper reset')
        return m, bed


class Cell(TampCycle):
    """One 1 ms native integration per command. Referee and raw state never enter observations."""
    powder: Bed

    def __init__(self, domain: Domain, model: mj.MjModel, bed: Bed, initial: np.ndarray) -> None:
        super().__init__(model, initial, Controller(), powder=bed)
        self.domain = domain
        self.names[model.geom('fork_b').id] = 'fork'
        self.return_tick = None
        self.fields = []
        self.wrench = np.zeros(3)
        self.rails = {model.geom(n).id for n in ('fork', 'fork_b')}
        self.base_id = model.geom('basket_base').id
        self.mass0 = model.body('basket').mass.item()
        self.ipos0 = model.body('basket').ipos.copy()
        self.inertia0 = model.body('basket').inertia.copy()

    @property
    def hybrid_coffee(self) -> bool:
        return self.powder.grains is not None

    def payload(self) -> None:
        # A co-moving load, not a scale or reward. Centre/inertia lumped about the basket axis.
        body = self.model.body('basket')
        bed = self.powder
        mass = .018*(bed.fill-bed.lost)
        centre = np.array([0., 0., -.006])
        if bed.grains is not None:
            from coforobo.env.bed import FLOOR, POINTS
            amount = bed.h.sum()
            mass = bed.dose_kg*amount/bed.capacity
            if amount:
                centre[:2] = bed.h @ POINTS/amount
                centre[2] = (FLOOR+bed.h @ bed.surface()/amount)/2
        delta = centre-self.ipos0
        body.mass[0] = self.mass0+mass
        body.ipos[:] = self.ipos0+delta*(mass/(mass+self.mass0))
        body.inertia[:] = self.inertia0 + mass*np.array([.00031, .00031, .00042]) + (
            self.mass0*mass/(self.mass0+mass))*(delta@delta-delta**2)

    def contacts(self, phase: str) -> ContactPair:
        result = super().contacts(phase)
        self.wrench.fill(0.)
        pads = np.zeros(2) if self.domain.fork != grinder_fork.LEGACY else None
        if result[0]:
            f = np.empty(6)
            for i in range(self.data.ncon):
                c = self.data.contact[i]
                a, b = c.geom
                if (a in self.rails and b == self.base_id) or (b in self.rails and a == self.base_id):
                    mj.mj_contactForce(self.model, self.data, i, f)
                    self.wrench += (1 if b == self.base_id else -1)*c.frame.reshape(3, 3).T @ f[:3]
                    if pads is not None:
                        pads[int((a if b == self.base_id else b) == self.model.geom('fork_b').id)] += f[0]
        if pads is not None:
            self.trace['fork_pads_n'].append(pads)
        return result

    def step(self, phase: str | np.ndarray, target: np.ndarray | None = None) -> str | bool | None:
        goal_target = phase if target is None else target
        if not isinstance(goal_target, np.ndarray):
            raise TypeError('Missing target')
        # Explicit reference replays can differ from the process default.
        self.powder.engine = self.physics.name
        t = len(self.trace['ctrl'])
        if self.domain.pulse:
            name, start, duration, fx, fy = self.domain.pulse
            if t in (start, start+duration):
                self.data.xfrc_applied[self.model.body(name).id, :2] = (fx, fy) if t == start else 0.
        if t % 100 == 0:
            self.fields.append(self.powder.surface().copy())
            particles = self.powder.particles()
            if particles is not None:
                self.powder.particle_frames.append(particles)
        problem = super().step(goal_target)
        if isinstance(problem, bool):
            problem = None if not problem else 'Step failed'
        self.trace['force_vectors'][-1][0] = self.wrench
        if self.returned and self.return_tick is None:
            self.return_tick = t+1
        basket = self.data.body('basket')
        self.powder.integrate(t+1, self.dose, basket.xpos, basket.xmat.reshape(3, 3), self.data.site('dose_target').xpos)
        if (t+1) % 10 == 0 and self.dose:
            self.payload()
        if self.powder.lost > .02:
            if not self.hybrid_coffee:
                return 'Spilled over 2% of loose dose'
            self.coffee_fault = self.coffee_fault or 'Spilled over 2% of loose dose'
        return problem
