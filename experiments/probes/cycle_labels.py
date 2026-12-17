"""Offline, opt-in BC label correction for free H2. No policy references at rollout.

The scripted collector logs nominal targets before wrist stabilization, but V5
executes joint targets without that IK. Invert bias/velocity compensation on the
recorded drive command, using measured velocity as a proxy for requested speed.
This is not exact torque inversion (saturation and the separate FF channel).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
import warp as wp
from coforobo_h2 import drives

from coforobo.env.bare import BareStation
from coforobo.expert.cycle_env import Cycle
from coforobo.expert.cycle_train import Bank, load_bank
from coforobo.expert.v5 import indices


def align(m,states):
    arms = indices(m)[14:]
    vel = m.jnt_dofadr[m.actuator_trnid[arms,0]]
    kp,kd = m.actuator_gainprm[arms,0],-m.actuator_biasprm[arms,2]
    lo,hi = m.actuator_ctrlrange[arms].T
    d = mj.MjData(m)
    bias = np.empty(m.nv)
    targets = states['prev'].copy()
    # At park there has been no command yet: ctrl is zero, not the initial posture.
    for i in range(1,len(targets)):
        d.qpos[:] = states['qpos'][i]
        d.qvel[:] = states['qvel'][i]
        mj.mj_kinematics(m,d)
        mj.mj_comPos(m,d)
        mj.mj_comVel(m,d)
        mj.mj_rne(m,d,0,bias)
        goal = states['ctrl'][i,arms]-(bias[vel]+kd*d.qvel[vel])/kp
        targets[i,arms] = goal.clip(lo,hi)
    if not np.isfinite(targets).all():
        raise ValueError('Nonfinite motor labels')
    return targets


def prepare(source: Path,dest: Path):
    seed,data,_ = load_bank(source.read_bytes())
    m,_ = BareStation.draw(seed).build()
    drives.apply(m)
    with np.load(source,allow_pickle=False) as archive:
        if 'motor_goal' in archive:
            raise ValueError('Expected original snapshot bank')
        targets = align(m,data)
        with dest.open('xb') as f:
            np.savez_compressed(f,**dict(archive),motor_goal=targets)
    return targets


@torch.no_grad()
def probe(source: Path,dest: Path,steps: int):
    """Paired diagnostic only: same physical reset, no feedback from future states."""
    seed,data,ids = load_bank(source.read_bytes())
    env = Cycle(2,seed)
    bank = Bank(env,data,ids)
    with np.load(dest,allow_pickle=False) as archive:
        corrected = torch.tensor(archive['motor_goal'],device=env.dev,dtype=torch.float32)
    reference = torch.stack((bank.data['prev'],corrected))[:,:,env.amo]
    if not 1<=steps<reference.shape[1]:
        raise ValueError('Invalid replay length')
    env.reset(bank.sample(True)[0],0.,True)
    durations = torch.zeros(2,dtype=torch.int64,device=env.dev)
    grips = torch.zeros_like(durations)
    peak = torch.zeros(2,device=env.dev)
    action = torch.zeros(2,36,device=env.dev)
    for i in range(steps):
        valid = ~env.bad
        action[:,:28] = (reference[:,i+1]-reference[:,i])/.1
        _,_,done = env.step(action)
        durations += valid
        grips += ~done & (env.contacts.loads[:,:3].amin(1)>.5)
        lift = env.w.qpos[:,-12]-env.ref[:,2]
        peak = torch.where(done,peak,torch.maximum(peak,lift))
    env.check()
    return dict(seed=seed,steps=steps,order=['nominal','motor_goal'],decisions=durations.tolist(),
                grip_endpoints=grips.tolist(),peak_mm=(1000*peak).tolist(),failed=done.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('dest',type=Path)
    parser.add_argument('--probe',action='store_true')
    args = parser.parse_args()
    files = sorted(args.source.glob('*.npz'))
    if not files:
        parser.error('No input banks')
    args.dest.mkdir(parents=True,exist_ok=False)
    for path in files:
        prepare(path,args.dest/path.name)
    if args.probe:
        wp.init()
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream),wp.ScopedStream(wp.stream_from_torch(stream)):
            for path in files:
                print(json.dumps(probe(path,args.dest/path.name,300)),flush=True)


if __name__=='__main__':
    main()
