"""Privileged landing queries at the actual hover reached by a learner.

This is short supervised data only. Do not equate replaying learner commands
for other joints with deploying a closed-loop actor.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiments.common.carry_data import branch
from experiments.common.cell_teacher import save
from experiments.common.held_press import PLACE, HeldTamp


def collect(folder,wrist,dest):
    c,servo,previous,goals,source,tick = branch(folder,wrist)
    if c.support_n or tick!=34200:
        raise ValueError('Expected free approach over mat')
    dest.mkdir(exist_ok=False,parents=True)
    start = 34250+c.domain.rgb_lag_ms-tick
    if len(goals)<=start:
        raise ValueError('No hover')
    q = np.zeros(c.model.nq)
    for i,base in enumerate(goals[:start]):
        q[c.pos] = servo.correct(base,previous)
        problem = c.step(q)
        if problem:
            raise ValueError(problem)
        previous = c.controller.history[-1][0]
    with np.load(source/'world.npz') as data:
        np.testing.assert_array_equal(c.data.qpos,data['qpos'][tick+start])
    last = c.data.qpos.copy()
    last[c.pos] = c.prev
    # The IK trust region for wrist pitch is narrower than the actuator
    # bounds. Project the offline optimizer's initial guess only. The restored
    # MjData, original command history and future slew checks are unchanged.
    from coforobo.world.pickup_motion import arm_bounds
    seed = np.clip(last[24:31],*arm_bounds(c.model,'left'))
    distance = float(abs(seed-last[24:31]).max())
    if distance>.0005:
        raise ValueError('Too far from the offline IK trust region')
    last[24:31] = seed
    labels = []
    planner = SimpleNamespace(model=c.model,cell=c,last=last,execute=lambda _,path:labels.append(path))
    HeldTamp.land(planner,*PLACE[2:])
    landing, = labels
    ramp = np.linspace(0.,1.,100)
    landing[:100,24:31] += (1-ramp*ramp*(3-2*ramp))[:,None]*(c.prev[17:24]-seed)
    if len(landing)!=1250:
        raise ValueError('Unexpected contact plan')
    # Even for a learner that lost a finger, obtain a settling label with
    # the right hand still parked. No extrapolation of missing right motions.
    minimum = start+len(landing)+500
    n = max(minimum,min(len(goals),11000))
    ref = np.array([goals[min(j,len(goals)-1)] for j in range(n)])
    failure = None
    for i in range(start,n):
        q[c.pos] = ref[i]
        q[24:31] = landing[min(i-start,len(landing)-1),24:31]
        if i>=minimum:
            # Continue the observed coordinated motion of the torso and arms,
            # with a constant landing offset as the controller's starting guess.
            q[24:31] += ref[i,17:24]-ref[minimum-1,17:24]
            c.support_n = 6.
        try:
            failure = c.step(q)
        except (ValueError,RuntimeError,FloatingPointError) as e:
            failure = str(e)
        if failure:
            break
    count = len(c.trace['ctrl'])
    w = {k:np.asarray(v[:count]) for k,v in c.trace.items()}
    with (dest/'world.npz').open('xb') as f:
        np.savez_compressed(f,**w,nominal=ref[:count],end_qpos=c.data.qpos)
    c.controller.save(dest/'packets.npz')
    support = (w['base_n']>.5)&(w['heel_n']>.1)
    result = dict(source=str(source),seed=c.domain.seed,tick=tick,teacher_at=start,
                  samples=count,failure=failure,mode='expert-landing',autonomous=False,ik_seed_shift=distance,
                  grip_min_N=float(w['grip_n'].min()),heel_max_N=float(w['heel_n'].max()),
                  heel_N=float(w['heel_n'][-1]),base_N=float(w['base_n'][-1]),
                  settled=bool(not failure and count>=minimum and support[-250:].all()))
    save(dest/'result.json',result)
    print(result,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('folder','wrist','dest'):
        p.add_argument(key,type=Path)
    collect(**vars(p.parse_args()))
