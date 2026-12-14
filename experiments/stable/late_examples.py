"""Offline kinematic supervision only: distribution, turn, set down and tamper lift.

No plant is stepped or judged here. Land is a nominal prior from screened
training examples, not an assertion of physical support. Real verification
and corrective training must use autonomous states of the free tools.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from coforobo.perception.dino_encoder import digest
from coforobo.world.pickup_motion import wrist_pose
from experiments.common.cell_teacher import distribute, save
from experiments.common.held_press import PLACE
from experiments.common.palm_press import Tamp, smooth, WRAP
from experiments.common.press_cell import Station


def prior(root):
    spatial = root.parent/'spatial_01'
    index = json.loads((spatial/'index.json').read_text())
    signals = []
    for r in index['episodes']:
        if r['source']=='held-ik' and r['split']=='train':
            path = spatial/r['data']
            if digest(path)!=r['sha256']:
                raise ValueError('Different demonstration')
            with np.load(path) as src:
                signals.append(src['desired'][34250:42600:10,17:24])
    if len(signals)!=3:
        raise ValueError('Missing screened prior')
    return np.mean(signals,axis=0)


def plan(m,cfg,initial,left):
    q = m.qpos0.copy()
    q[7:52] = initial
    orbit = distribute(m,q,1.65,1.)
    x, y, yaw = PLACE[:3]
    current = np.r_[cfg.pose[:2],1.190]
    target = np.array([x,y,1.190])
    pose = [orbit[-1]]
    for u in np.linspace(0.,1.,51)[1:]:
        pose.append(wrist_pose(m,pose[-1],current+u*(target-current),cfg.pose[2]+u*(yaw-cfg.pose[2])))
    turn = smooth(pose,2450)
    pose = [turn[-1]]
    for z in np.linspace(target[2],1.075,41)[1:]:
        pose.append(wrist_pose(m,pose[-1],np.r_[x,y,z],yaw))
    lower = smooth(pose,1850)
    hover = np.tile(lower[-1],(350,1))
    start = hover[-1].copy()
    start[24:31] = left[175]
    kinematic = SimpleNamespace(model=m,cell=SimpleNamespace(domain=cfg),last=start)
    approach = Tamp.plan_reach(kinematic,36.5,.012,1.465,1.432,16.)
    above = kinematic.descend[-1]
    curled = above.copy()
    curled[45:52] = WRAP
    rest = kinematic.lift[0].copy()
    rest[45:52] = WRAP
    kinematic.lift[:,45:52] = kinematic.closed
    lift = smooth(kinematic.lift,1300)
    goals = np.vstack([orbit,turn,lower,hover,np.tile(start,(1750,1)),approach,kinematic.descend,
                       smooth([above,curled],500),smooth([curled,rest],450),
                       smooth([rest,kinematic.lift[0]],650),lift,np.tile(lift[-1],(50,1))])
    cmd = goals[::10,7:52].astype('f')
    cmd[605:,17:24] = left
    if cmd.shape!=(1440,45) or not np.isfinite(cmd).all() or abs(np.diff(cmd,axis=0)).max()>.04:
        raise ValueError('Inconsistent extension')
    return cmd


def collect(root, dest, shard):
    dest.mkdir(exist_ok=False,parents=True)
    with np.load(root/f'shard{shard}'/'examples.npz') as data:
        seeds = data['seeds']
        starts = data['goals'][:,-1]
    left = prior(root)
    m,_ = Station.draw(int(seeds[0])).build()
    rows = []
    for i,(seed,q) in enumerate(zip(seeds,starts,strict=True)):
        if seed>=1000000000:
            raise ValueError('Reserved seed')
        cfg = Station.draw(int(seed))
        rows.append(plan(m,cfg,q,left))
        if (i+1)%16==0:
            print(i+1,flush=True)
    with (dest/'targets.npz').open('xb') as f:
        np.savez_compressed(f,seeds=seeds,goals=rows)
    save(dest/'info.json',dict(shard=shard,labels=len(rows),physical_trials=0,
                               peak_delta_10ms=float(abs(np.diff(rows,axis=1)).max())))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('shard',type=int)
    collect(**vars(p.parse_args()))
