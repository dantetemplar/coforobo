"""Privileged demonstration tools. Never part of the student's observation space."""


from __future__ import annotations

from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path

import mujoco as mj
import numpy as np

from coforobo.env.bed import Bed
from coforobo.env.cell import VERSION, Cell, Domain
from coforobo.paths import OUT
from coforobo.scene.grind import CycleError
from coforobo.scene.tool_geometry import load
from coforobo.teacher.press_motion import Stroke
from coforobo.teacher.tamp_teacher import grind_paths, supported, tamp_paths
from coforobo.types import JsonObject
from coforobo.util import save

PROFILES = OUT/'contact_rl/profiles_01/selected'


def distribute(model: mj.MjModel, start: np.ndarray, radius_mm: float, direction: float) -> np.ndarray:
    """Windowed horizontal orbits without constraining or moving the actual tool."""
    data = mj.MjData(model)
    data.qpos[:] = start
    mj.mj_forward(model, data)
    jac = np.empty((6, model.nv))
    mj.mj_jacBody(model, data, jac[:3], jac[3:], model.body('left_hand_mount').id)
    u = np.linspace(0., 1., 1400)
    phase = direction*2*np.pi*5*u
    xy = np.column_stack((np.cos(phase), np.sin(phase)))
    ramp = np.sin(np.minimum(1., np.minimum(u, 1-u)*5)*np.pi/2)**2
    xy *= .001*radius_mm*ramp[:, None]
    result = np.tile(start, (len(u), 1))
    result[:, 24:31] += xy @ np.linalg.pinv(jac[:, 23:30])[:, :2].T
    return result


class Teacher:
    plant = Cell
    horizon = 60000

    def __init__(self, domain: Domain, *, material: Bed | None = None) -> None:
        self.model, self.bed = domain.build(material=material)
        self.grips = load(PROFILES)
        self.early = grind_paths(self.model, self.grips['left'])
        self.first = next(self.early)
        self.last = self.first[1][0]
        self.cell = self.plant(domain, self.model, self.bed, self.last)
        self.stages = {}
        self.actions = []
        self.error = None
        self.stage = 'pickup'
        self.settle_mm = 0.
        self.spread = {}

    @property
    def tick(self) -> int:
        return len(self.cell.trace['ctrl'])

    def execute(self, key: str, goals: np.ndarray) -> None:
        self.stages[key] = self.tick
        q = goals[:, self.cell.pos]
        previous = getattr(self.cell, 'nominal', self.cell.prev)
        if not np.isfinite(q).all() or abs(np.diff(q, axis=0, prepend=previous[None])).max() > .004:
            raise CycleError('Discontinuous command')
        for goal in goals:
            if self.tick >= self.horizon:
                raise CycleError('Time budget exceeded')
            problem = self.cell.step(goal)
            if problem:
                raise CycleError(problem)
        self.last = goals[-1]
        print(key, self.tick, flush=True)

    def run_to(self, iterator: Iterator[np.ndarray], key: str) -> None:
        for name, block in iterator:
            self.execute(name, block)
            if name == key:
                return
        raise CycleError('Missing motion block')

    def act(self, kind: str, value: float) -> None:
        bounds = dict(pickup=(.9, 1.15), grind=(0., 600.), level=(-4., 4.), tamp=(7., 15.),
                      release=(.85, .97))
        if self.stage != kind or kind not in bounds or not bounds[kind][0] <= value <= bounds[kind][1]:
            raise ValueError(f'Expected {self.stage} within {bounds.get(self.stage)}')
        self.actions.append([kind, value])
        try:
            self.move(kind, value)
        except (ValueError, RuntimeError, FloatingPointError) as error:
            self.error = str(error)
            self.stage = 'failed'

    def move(self, kind: str, value: float) -> None:
        c, m = self.cell, self.model
        if kind == 'pickup':
            self.execute(*self.first)
            for name, block in self.early:
                if name in ('close', 'grasp'):
                    from scipy.interpolate import CubicSpline
                    block = CubicSpline(np.linspace(0., 1., len(block)), block)(np.linspace(0., 1., int(len(block)*value)))
                self.execute(name, block)
                if name == 'pickup':
                    break
            self.stage = 'grind'
        elif kind == 'grind':
            self.run_to(self.early, 'retract')
            if value >= 1:
                self.execute('dwell', np.tile(self.last, (int(value), 1)))
            self.run_to(self.early, 'withdraw')
            if not c.returned:
                raise CycleError('Missing loaded return')
            self.stage = 'level'
        elif kind == 'level':
            self.spread['before_mm'] = float(1000*np.std(self.bed.surface()))
            if value:
                self.execute('distribute', distribute(m, self.last, abs(value), np.sign(value)))
            self.run_to(self.early, 'lower')
            self.spread['after_mm'] = float(1000*np.std(self.bed.surface()))
            self.stage = 'tamp'
        elif kind == 'tamp':
            self.late = supported(m, c.data, tamp_paths(m, self.last, c.data, deeper=True,
                                  right=self.grips['right'], parking=c.domain.park))
            self.run_to(self.late, 'vertical')
            name, block = next(self.late)
            if name != 'stroke':
                raise CycleError('Missing stroke')
            self.stroke = Stroke(block, value)
            self.stage = 'release'
        else:
            # This teacher can see the seven latent states. The student cannot.
            self.stages['press'] = self.tick
            for i, goal in enumerate(self.stroke.down):
                error = c.step(goal)
                if error:
                    raise CycleError(error)
                fraction = self.bed.depth/self.bed.stroke
                if float(np.mean(fraction)) >= value and float(np.min(fraction)) >= .80:
                    break
            else:
                raise CycleError('No compression before travel limit')
            brake, withdraw = self.stroke.release(i+1)
            self.execute('brake', brake)
            self.execute('unload', withdraw)
            self.run_to(self.late, 'finish')
            # Teaching a correction, not an exception in the referee. The shoulder
            # unloads the left wrist slightly when the right arm retreats.
            if min(c.trace['heel_n'][-500:]) <= .1:
                self.reseat()
            self.stage = 'done'

    def reseat(self) -> None:
        from coforobo.scene.motion import ik, smooth_path
        from coforobo.scene.pickup_motion import arm_bounds
        m, c = self.model, self.cell
        d = mj.MjData(m)
        d.qpos[:] = self.last
        mj.mj_kinematics(m, d)
        hand = d.body('left_hand_mount')
        basket = c.data.body('basket')
        foot = basket.xpos+basket.xmat.reshape(3, 3) @ [-.175/np.sqrt(2), -.175/np.sqrt(2), -.026]
        self.settle_mm = float(np.clip((foot[2]-1.039)*1000+.38, 0., .9))
        goal = ik(m, self.last, 'left', 'left_hand_mount', hand.xpos-[0., 0., self.settle_mm*.001],
                  hand.xmat.reshape(3, 3), bounds=arm_bounds(m, 'left'), orientation_weight=.1, seed_weight=.0001)
        self.execute('reseat', smooth_path([self.last, goal])(np.linspace(0., 1., 450)))
        self.execute('rest', np.tile(goal, (750, 1)))

    def record(self, folder: Path, source: str) -> JsonObject:
        c = self.cell
        log: JsonObject = {k: np.asarray(v[:self.tick]) for k, v in c.trace.items() if v}
        log.update(truth=np.array(c.domain.pose), dt=.001, interrupted=self.stage != 'done',
                   initial_height=self.bed.initial, end_qpos=c.data.qpos.copy(), end_qvel=c.data.qvel.copy(),
                   fields=np.array(c.fields), spill=self.bed.lost, loose=self.bed.h)
        log.update(self.bed.particle_log())
        failure = self.error or (None if self.stage == 'done' else 'Incomplete episode')
        info = dict(environment=VERSION, domain=asdict(c.domain), source=source, mujoco=mj.__version__,
                    physics=c.physics.provenance(),
                    stages=self.stages, actions=self.actions, distribution=self.spread, status=self.stage,
                    settle_mm=self.settle_mm,
                    scene=list(c.domain.pose), batch=asdict(c.domain.batch), return_tick=c.return_tick)
        folder.mkdir(parents=True, exist_ok=False)
        save(folder/'initial.json', dict(info, failure=failure))
        with (folder/'world.npz').open('xb') as f:
            np.savez_compressed(f, **log)
        if c.controller.history:
            c.controller.save(folder/'telemetry.npz')
        # Persist physical evidence before any fallible postprocessing.
        from coforobo.audit.cell_score import assess

        result = assess(log, info, failure)
        save(folder/'result.json', {**info, **result})
        return result
