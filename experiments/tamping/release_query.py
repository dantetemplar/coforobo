"""Privileged withdrawal labels *after* learner compression, never for execution.

Reproduce the refused or successful student's state from its verified 45 s
checkpoint. Keep the original left servo throughout. Only the right hand is
relabelled, beginning at the loaded training boundary. No resets of motion,
robot state, contacts, or material. No autonomous pass is reported here.
"""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.signal import lfilter

from coforobo.perception.dino_encoder import digest
from experiments.common.carry_data import branch
from experiments.common.cell_teacher import save
from experiments.common.proprio import Packet
from experiments.common.stable_review import load
from experiments.grip.stroke_data import assess


class Withdrawal:
    """Offline teacher based on the unloading portion of palm_press.Tamp.press."""
    def __init__(self,cell,last,closed,force):
        self.cell = cell
        self.scratch = mj.MjData(cell.model)
        self.hand = cell.model.body('right_hand_mount').id
        self.jac = np.empty((6,cell.model.nv))
        self.last = last.copy()
        self.closed = closed.copy()
        self.force = force
        self.speed = 0.

    def command(self):
        c,d = self.cell,self.cell.data
        body,basket = d.body('tamper'),d.body('basket')
        z = basket.xmat.reshape(3,3)[:,2]
        normal = body.xmat.reshape(3,3)[:,2]
        delta = body.xpos-basket.xpos
        height = delta @ z
        vertical = c.trace['tool_forces'][-1][2,2]
        self.force += .02*(vertical-self.force)
        if vertical>115.:
            raise ValueError('Excess contact load')
        rate = .005 if self.force>5. else .014*np.clip((.012-height)/.003,.05,1.)
        self.speed += .03*(rate-self.speed)
        lateral = -.024*(delta[:2]-z[:2]*delta[2])+.001*self.speed*.35*np.clip(self.force/12,0.,1.)
        step = np.r_[lateral.clip(-.000016,.000016),.001*self.speed,
                     (.025*np.cross(normal,z)).clip(-.00018,.00018)]
        q = self.last.copy()
        self.scratch.qpos[7:52] = q
        mj.mj_kinematics(c.model,self.scratch)
        mj.mj_comPos(c.model,self.scratch)
        mj.mj_jac(c.model,self.scratch,self.jac[:3],self.jac[3:],body.xpos,self.hand)
        q[31:38] += np.linalg.pinv(self.jac[:,37:44]) @ step
        # Do not jump the loaded learner's fingers to a reference grasp.
        finger = self.closed[[39,42]]+np.array([.025,.09])*np.clip((self.force-12.)/32.,0.,1.)
        q[[39,42]] += np.clip(finger-q[[39,42]],-.00035,.00035)
        self.last = q
        return q[31:],height


def collect(folder,wrist,dest,delay=0):
    info = load(folder/'source.json')
    c,left,previous,nominal,source,tick = branch(folder/'branch',wrist)
    if (c.support_n or info['seed']>=10**9 or not info.get('hand') or info['wrist']!=digest(wrist)
            or tick!=45000 or info['world']!=digest(source/'world.npz') or info['seed']!=c.domain.seed):
        raise ValueError('Unverified learner state')
    onset = info['teacher_from_ms']-tick
    # The 3050 samples come from the offline alignment of the motor targets.
    if not 0<=delay<=2000:
        raise ValueError('Unsupported label delay')
    start = onset+3050+delay
    if len(nominal)<=start:
        raise ValueError('No loaded branch')
    with np.load(source/'world.npz') as data:
        prefix = {k:data[k][tick:tick+start] for k in ('ctrl','qpos','qvel','desired','base_n','heel_n',
                                                       'grip_n','depth','tool_forces','patch_n')}
        final = data['qpos'][tick+start]
    q = np.zeros(c.model.nq)
    def advance(base,right):
        nonlocal previous
        goal = left.correct(base,previous)
        goal[31:] = right
        lo,hi = c.model.actuator_ctrlrange.T
        if not np.isfinite(goal).all() or (goal<lo-1.e-7).any() or (goal>hi+1.e-7).any():
            raise ValueError('Unsafe teacher command')
        q[c.pos] = goal
        error = c.step(q)
        if error:
            raise ValueError(error)
        previous = c.controller.history[-1][0]

    for base,right in zip(nominal[:start],prefix['desired'][:,31:],strict=True):
        advance(base,right)
    np.testing.assert_array_equal(c.data.qpos,final)
    for key,expected in prefix.items():
        actual = [h[6] for h in c.controller.history] if key=='desired' else c.trace[key]
        np.testing.assert_array_equal(actual,expected)
    with np.load(source/'packets.npz') as packets:
        for k in Packet.__annotations__:
            np.testing.assert_array_equal([getattr(h[0],k) for h in c.controller.history],packets[k][tick:tick+start])
    dest.mkdir(exist_ok=False,parents=True)
    force = lfilter([.02],[1.,-.98],prefix['tool_forces'][:-1,2,2])[-1]
    if not 5.<force<115. or prefix['tool_forces'][:,2,2].max()<50.:
        raise ValueError('No load or missing prior compression')
    teacher = Withdrawal(c,prefix['desired'][-1],prefix['desired'][onset-1],force)
    failure = None
    try:
        for i in range(5200):
            right,height = teacher.command()
            # Unchanged torso and nominal left stance, right arm supervised.
            advance(nominal[start-1],right)
            if height>.009:
                break
        else:
            raise ValueError('Unfinished withdrawal')
    except (ValueError,RuntimeError,FloatingPointError) as e:
        failure = str(e)
    count = len(c.trace['ctrl'])
    window = {k:np.asarray(c.trace[k][:count]) for k in prefix if k!='desired'}
    history = c.controller.history[:count]
    window['desired'] = np.stack([h[6] for h in history])
    window.update({k:np.stack([getattr(h[0],k) for h in history]) for k in Packet.__annotations__})
    window['nominal_prefix'] = nominal[:start]
    with (dest/'labels.npz').open('xb') as f:
        np.savez_compressed(f,**window)
    metrics = assess(window,start-1)
    report = dict(autonomous=False,scope='privileged withdrawal only',source=str(source),world=info['world'],
                  seed=info['seed'],prior=start,delay=delay,loaded_ms=tick+start,steps=count-start,force_N=float(force),
                  exact=list(prefix)+list(Packet.__annotations__),failure=failure,**metrics)
    save(dest/'report.json',report)
    print(report,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('folder','wrist','dest'):
        p.add_argument(key,type=Path)
    p.add_argument('--delay',type=int,default=0)
    args = p.parse_args()
    collect(**vars(args))
