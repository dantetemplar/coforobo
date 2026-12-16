"""Physical development branch after the portafilter is safely on the mat."""

import json
from dataclasses import replace

import mujoco as mj
import numpy as np

from coforobo.control.proprio import Packet
from coforobo.env.press_cell import PressCell, Station
from coforobo.policy.pickup_bc import approach_from_park
from coforobo.scene.grinder_fork import LEGACY
from coforobo.scene.motion import smooth_path
from coforobo.scene.pickup_motion import pickup_plan
from coforobo.teacher.core import Teacher
from coforobo.teacher.press_data import STATE


class PressTeacher(Teacher):
    cell: PressCell
    plant = PressCell

    def prepare(self):
        for kind, value in [('pickup', 1.), ('grind', 0.), ('level', 1.65)]:
            self.act(kind, value)
            if self.error:
                raise ValueError(self.error)
        c = self.cell
        for _ in range(3):
            if c.free_left:
                break
            self.reseat()
            print('support', c.trace['base_n'][-1], c.trace['heel_n'][-1], flush=True)
        if not c.free_left:
            raise ValueError('Missing stable mat support')
        paths = approach_from_park(self.model, pickup_plan(self.model, lift_only=True))
        q = self.last.copy()
        q[31:38] = paths['close'](0.)[31:38]
        self.execute('loosen', smooth_path([self.last, q])(np.linspace(0, 1, 900)))
        for key in ('approach', 'align'):
            poses = paths[key](np.linspace(1., 0., 1600))
            poses[:, 22] = .82
            u = np.linspace(0., 1., len(poses))[:, None]
            poses += (1-u*u*(3-2*u))*(self.last-poses[0])
            self.execute('retreat_'+key, poses)
        print('resting', self.tick, c.data.qpos[53:], self.bed.initial, self.bed.lost, flush=True)

    def checkpoint(self, folder):
        folder.mkdir(parents=True, exist_ok=False)
        c, b = self.cell, self.bed
        state = np.empty(mj.mj_stateSize(self.model, STATE))
        mj.mj_getState(self.model, c.data, state, STATE)
        if not isinstance(c.domain, Station):
            raise TypeError('Expected press station')
        if b.grains is not None and len(b.grains.weight):
            raise ValueError('Wait for the dose to settle before checkpointing')
        previous = b.last if b.grains is None else b.grains.last
        if previous is None:
            raise ValueError('Missing material history at press checkpoint')
        particles = {} if b.grains is None else dict(
            rotation=b.grains.rotation, omega=b.grains.omega, tray=b.grains.tray,
            rng=json.dumps(b.grains.rng.bit_generator.state), settled=np.asarray(b.grains.settled),
            piles=np.array([(i, j, h) for (i, j), h in b.grains.piles.items()]))
        with (folder/'branch.npz').open('xb') as f:
            np.savez(f, seed=c.domain.seed, fork=c.domain.fork, last=self.last, state=state, h=b.h, lost=b.lost, vel=b.vel,
                     previous=previous, coffee=c.domain.coffee, tick=self.tick, allow_pickle=False,
                     **particles, **{k: getattr(c.bus, k) for k in ('last_tau', 'last_acc', 'last_touch')})
        c.controller.history = c.controller.history[-400:]
        c.controller.save(folder/'recent.npz')

    @classmethod
    def resume(cls, folder):
        with np.load(folder/'branch.npz') as src, np.load(folder/'recent.npz') as warm:
            s, recent = dict(src), dict(warm)
        if int(s['tick']) % 100:
            raise ValueError('Expect camera-aligned prefix')
        domain = Station.draw(int(s['seed']), fork=str(s.get('fork', LEGACY)))
        self = cls(replace(domain, coffee=str(s.get('coffee', 'columns'))))
        c, b = self.cell, self.bed
        b.h, b.lost, b.vel, b.last, b.fill = s['h'], float(s['lost']), s['vel'], s['previous'], 1.
        if b.grains is not None:
            b.grains.last = b.last
            b.grains.rotation, b.grains.omega, b.grains.tray = s['rotation'], s['omega'], s['tray']
            b.grains.rng.bit_generator.state = json.loads(str(s['rng']))
            b.grains.settled = s['settled'].tolist()
            b.grains.piles = {(int(i), int(j)): h for i, j, h in s['piles']}
        b.update_heights()
        c.payload()
        mj.mj_setState(self.model, c.data, s['state'], STATE)
        c.free_left = c.picked = c.returned = True
        c.fill_steps, c.dose = 3500, 1.
        self.last = s['last']
        c.prev = self.last[c.pos]
        for key in ('last_tau', 'last_acc', 'last_touch'):
            setattr(c.bus, key, s[key])
        for i, desired in enumerate(recent['desired']):
            p = Packet(**{k: recent[k][i] for k in Packet.__annotations__})
            c.controller.command(p, desired, recent['speed'][i])
        c.controller.history.clear()
        return self
