"""Privileged offline right-hand labels from a real autonomous bare landing.

Never a controller or a scored autonomous attempt. Keep the attained torso
lean, left arm and fingers at their final commanded angles. No heel servo,
left IK, tool pose resets or replay of an old pressure or return motion.
"""
import argparse
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.bare.bare_landing import reproduce
from experiments.common.bare_score import evaluate
from experiments.common.cell_teacher import save
from experiments.common.palm_press import Tamp,smooth
from experiments.common.stable_review import load


class Continuation(Tamp):
    def __init__(self,cell):
        self.cell,self.model,self.bed = cell,cell.model,cell.powder
        self.last = self.model.qpos0.copy()
        self.last[cell.pos] = cell.prev
        self.stages = {}
        self.held = self.last[21:38].copy()

    def plan_transfer(self,yaw_end,incline):
        # The torso is already leaned during the new landing, unlike the
        # old heel-equipped teacher. Do not straighten it at the first knot.
        if abs(self.last[21]-incline)>1.e-5:
            raise ValueError('Different starting lean')
        self.centre = np.r_[self.cell.data.body('basket').xpos[:2],self.top[2]]
        carry = [self.last]
        for u in np.linspace(0.,1.,31)[1:]:
            target = self.top+u*(self.centre-self.top)
            carry.append(self.solve(carry[-1],target,25.+u*(yaw_end-25.)))
        self.carry = smooth(carry,1500)

    def check(self,key):
        # The old teacher's logger reads a non-existent heel. Actual support
        # and grip are evaluated from the new physical trace below.
        if key!='down':
            self.stages['observed_'+key] = self.tick
            print(key,self.tick,self.cell.trace['base_n'][-1],flush=True)


def run(folder,dest,yaw_end=25.):
    meta = load(folder/'initial.json')
    if meta['scope']!='heel-free-turn' or not load(folder/'result.json')['landed']:
        raise ValueError('No supported source landing')
    dest.mkdir(exist_ok=False)
    save(dest/'source.json',dict(scope='privileged continuation, training only',autonomous=False,
                                 source=str(folder),world=digest(folder/'world.npz'),seed=meta['domain']['seed'],
                                 yaw_end=yaw_end))
    cell = reproduce(folder,landed=True)
    teacher = Continuation(cell)
    start = teacher.tick
    print('Exact prefix',start,flush=True)
    failure = None
    try:
        teacher.pickup(incline=teacher.last[21],yaw_end=yaw_end)
        teacher.press()
        teacher.put_back()
    except (ValueError,RuntimeError,FloatingPointError) as exc:
        failure = str(exc)
    end = teacher.tick
    w = {k:np.asarray(v[start:end]) for k,v in cell.trace.items()}
    commands = np.array([h[6] for h in cell.controller.history[start:end]])
    if len(commands):
        np.testing.assert_allclose(commands[:,14:31],np.broadcast_to(teacher.held,(len(commands),17)),rtol=0.,atol=1.e-12)
    with (dest/'world.npz').open('xb') as f:
        np.savez_compressed(f,**w,nominal=commands,end_qpos=cell.data.qpos,end_qvel=cell.data.qvel,
                            spill=cell.powder.lost,final_surface=cell.powder.surface())
    report = dict(autonomous=False,scope='teacher only',seed=cell.domain.seed,exact=start,samples=end-start,
                  stages=teacher.stages,failure=failure,diagnosis=evaluate(cell,failure))
    if len(commands):
        press = w['tool_forces'][:,2,2]
        report.update(lift_mm=float((w['qpos'][:,62]-w['qpos'][0,62]).max()*1000),peak_N=float(press.max()),
                      min_digit_N=float(w['grip_n'].min()),unsupported_ms=int((w['base_n']<=.5).sum()),
                      unsupported_press_ms=int(((w['base_n']<=.5)&(press>.5)).sum()))
    cell.controller.history = cell.controller.history[start:end]
    cell.controller.save(dest/'packets.npz')
    save(dest/'report.json',report)
    print(report,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--yaw-end',type=float,default=25.)
    run(**vars(p.parse_args()))
