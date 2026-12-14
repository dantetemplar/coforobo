"""Physical development branch after the portafilter is safely on the mat."""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

from coforobo.world.motion import smooth_path
from coforobo.world.pickup_bc import approach_from_park
from coforobo.world.pickup_motion import pickup_plan
from experiments.common.cell_teacher import Teacher
from experiments.common.press_cell import Station, PressCell
from experiments.common.grinder_fork import LEGACY
from experiments.tamping.press_data import STATE
from experiments.common.proprio import Packet


class PressTeacher(Teacher):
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
        with (folder/'branch.npz').open('xb') as f:
            np.savez(f, seed=c.domain.seed, fork=c.domain.fork, last=self.last, state=state, h=b.h, lost=b.lost, vel=b.vel,
                     previous=b.last, tick=self.tick, **{k: getattr(c.bus, k) for k in ('last_tau', 'last_acc', 'last_touch')})
        c.controller.history = c.controller.history[-400:]
        c.controller.save(folder/'recent.npz')

    @classmethod
    def resume(cls, folder):
        with np.load(folder/'branch.npz') as src, np.load(folder/'recent.npz') as warm:
            s, recent = dict(src), dict(warm)
        if int(s['tick']) % 100:
            raise ValueError('Expect camera-aligned prefix')
        self = cls(Station.draw(int(s['seed']), fork=str(s.get('fork', LEGACY))))
        c, b = self.cell, self.bed
        b.h, b.lost, b.vel, b.last, b.fill = s['h'], float(s['lost']), s['vel'], s['previous'], 1.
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


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('seed', type=int)
    args = parser.parse_args()
    teacher = PressTeacher(Station.draw(args.seed))
    teacher.prepare()
    teacher.checkpoint(args.folder)
