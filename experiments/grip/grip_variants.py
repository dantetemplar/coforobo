"""Offline paired grasp augmentation. Not a policy, validation or full episode.

Only arm motor commands change while picking up the free tamper. Rejoin the
same nominal before the carry ends; never move either object directly. The
left servo runs throughout. After arriving above the basket, query the usual
privileged right-arm pressure teacher. A zero offset must match the original
paired teacher continuation exactly, including raw packets.
"""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

from coforobo.perception.dino_encoder import digest
from coforobo.world.pickup_motion import arm_bounds
from experiments.common.carry_data import branch,Pair
from experiments.common.cell_teacher import save
from experiments.common.held_press import HeldTamp
from experiments.common.proprio import Packet
from experiments.common.stable_review import load
from experiments.grip.stroke_data import assess


def envelope(t):
    ramp = np.clip(np.minimum((t-40100)/750.,(42100-t)/600.),0.,1.)
    return ramp*ramp*(3.-2.*ramp)


def perturb(model,nominal,t,xy_mm):
    if np.shape(xy_mm)!=(2,) or not np.isfinite(xy_mm).all() or np.linalg.norm(xy_mm)>.8:
        raise ValueError('Expected training offset within 0.8 mm')
    scratch = mj.MjData(model)
    scratch.qpos[7:52] = nominal[np.argmin(abs(t-41200))]
    mj.mj_kinematics(model,scratch)
    mj.mj_comPos(model,scratch)
    jac = np.empty((6,model.nv))
    mj.mj_jacBody(model,scratch,jac[:3],jac[3:],model.body('right_hand_mount').id)
    delta = np.linalg.pinv(jac[:,37:44])[:,:2] @ np.asarray(xy_mm)*.001
    drive = nominal.copy()
    drive[:,31:38] += envelope(t)[:,None]*delta
    if abs(np.diff(drive,axis=0)).max()>.004 or abs(delta).max()>.025:
        raise ValueError('Unsafe training perturbation')
    return drive


class AssistedCell:
    """Feed the left network the uncorrected command; step the plant on actual goals."""
    def __init__(self,cell,left,base):
        self.cell,self.left = cell,left
        self.nominal = base.copy()

    def __getattr__(self,key):
        return getattr(self.cell,key)

    def step(self,target):
        c = self.cell
        self.nominal = target[c.pos].copy()
        corrected = self.left.correct(self.nominal,c.controller.history[-1][0])
        lo,hi = c.model.actuator_ctrlrange.T
        if (not np.isfinite(corrected).all() or (corrected<lo-1.e-7).any() or (corrected>hi+1.e-7).any()):
            raise ValueError('Unsafe corrected teacher action')
        actual = target.copy()
        actual[c.pos] = corrected
        return c.step(actual)


def continue_press(c,pair,base):
    # The original left servo keeps its previous packet and exact filters.
    teacher = HeldTamp.__new__(HeldTamp)
    teacher.cell = AssistedCell(c,pair.left,base)
    teacher.bed,teacher.model,teacher.stages = c.powder,c.model,{}
    teacher.last = c.model.qpos0.copy()
    teacher.last[c.pos] = c.prev
    teacher.last[24:31] = base[17:24]
    teacher.vertical = teacher.last[None].copy()
    teacher.closed = teacher.last[45:52].copy()
    teacher.limits = arm_bounds(c.model,'right')
    teacher.limits[1,1] = .42
    return teacher


def collect(folder,wrist,reference,dest,xy_mm):
    c,pair,previous,goals,source,tick = branch(folder,wrist)
    meta = load(folder/'source.json')
    info = load(reference/'source.json')
    if (tick!=40000 or not isinstance(pair,Pair) or c.support_n or c.domain.pulse or c.domain.seed>=10**9
            or meta['wrist']!=digest(wrist) or meta['hash']!=info['world'] or info['hand']!=meta['hand']
            or info['source']!=str(source) or info['seed']!=c.domain.seed):
        raise ValueError('Different paired training state')
    count = info['teacher_from_ms']-tick
    if count!=5150+c.domain.rgb_lag_ms or len(goals)<=count:
        raise ValueError('Invalid prefix length')
    clock = np.arange(count)+tick-c.domain.rgb_lag_ms
    nominal = perturb(c.model,goals[:count],clock,xy_mm)
    np.testing.assert_array_equal(nominal[-3000:],goals[count-3000:count])
    zero = not np.any(xy_mm)
    if not zero:
        control = load(dest.parent/'zero/report.json')
        if not control.get('matched_teacher') or control['world']!=info['world']:
            raise ValueError('Missing paired control')
    dest.mkdir(exist_ok=False,parents=True)
    q = np.zeros(c.model.nq)
    fail = None
    stages = {}
    lo,hi = c.model.actuator_ctrlrange.T
    try:
        for base in nominal:
            target = pair.correct(base,previous)
            if not np.isfinite(target).all() or (target<lo-1.e-7).any() or (target>hi+1.e-7).any():
                raise ValueError('Unsafe motor target')
            q[c.pos] = target
            error = c.step(q)
            if error:
                raise ValueError(error)
            previous = c.controller.history[-1][0]
        rel = c.data.qpos[60:63]-c.data.qpos[53:56]
        if (not .006<rel[2]<.022 or np.linalg.norm(rel[:2])>.004 or c.powder.depth.any()
                or c.trace['park_n'][-1]>.1):
            raise ValueError('Not above the basket')
        teacher = continue_press(c,pair,nominal[-1])
        stages = teacher.stages
        teacher.press()
    except (ValueError,RuntimeError,FloatingPointError) as e:
        fail = str(e)
    n = len(c.trace['ctrl'])
    raw = {k:np.asarray(c.trace[k][:n]) for k in ('qpos','qvel','tool_forces','base_n','heel_n','right_n',
                                                  'palm_n','grip_n','depth','patch_n','ctrl','park_n')}
    hist = c.controller.history[:n]
    raw['desired'] = np.stack([h[6] for h in hist])
    raw.update({k:np.stack([getattr(h[0],k) for h in hist]) for k in Packet.__annotations__})
    with (dest/'trajectory.npz').open('xb') as f:
        np.savez_compressed(f,**raw,nominal_prefix=nominal[:n])
    common = count if zero else int(np.flatnonzero(envelope(clock)>0)[0])
    if n<common:
        raise ValueError('Lost unmodified prefix')
    with np.load(source/'world.npz') as data:
        for key in ('ctrl','qpos','qvel','desired','grip_n','heel_n','tool_forces'):
            np.testing.assert_array_equal(raw[key][:common],data[key][tick:tick+common])
    if zero:
        with np.load(reference/'labels.npz') as labels:
            for k in set(raw)&set(labels.files):
                np.testing.assert_array_equal(raw[k][count-3000:],labels[k])
        if fail or stages!={k:v-tick for k,v in load(reference/'report.json')['stages'].items()}:
            raise ValueError('Different pressure teacher on unmodified control')
    report = dict(autonomous=False,scope='offline grasp perturbation',seed=info['seed'],source=str(source),
                  reference=str(reference),world=info['world'],xy_mm=list(xy_mm),steps=n,prior=count,
                  matched_teacher=zero,common_prefix_ms=common,stages=stages,failure=fail,
                  **assess(raw,count))
    save(dest/'report.json',report)
    print(report,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('folder','wrist','reference','dest'):
        p.add_argument(key,type=Path)
    p.add_argument('xy_mm',type=float,nargs=2)
    args = p.parse_args()
    collect(**vars(args))
