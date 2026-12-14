"""Kinematic end supervision only. No scored rollouts, no actor-side trajectory.

The stroke below is a mean *training target* in joint space, not a sensor
controller. Its transfer and need for force/centering feedback must be measured.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.common.palm_press import Tamp, WRAP, smooth
from experiments.common.press_cell import Station


def calibration(root):
    spatial = root.parent/'spatial_01'
    index = json.loads((spatial/'index.json').read_text())
    left, strokes, centres = [], [], []
    for r in index['episodes']:
        if r['source']!='held-ik' or r['split']!='train':
            continue
        path = spatial/r['data']
        if digest(path)!=r['sha256']:
            raise ValueError('Different screened record')
        teacher = root.parent/'hold_01'/f"s{r['seed']}"
        stages = json.loads((teacher/'initial.json').read_text())['stages']
        with np.load(path) as src, np.load(teacher/'world.npz') as data:
            q = src['desired'].astype(float)
            centres.append(data['qpos'][stages['carry'],53:55])
        starts = [stages[k] for k in ('carry','press','unload','rejoin','clear')]+[len(q)]
        lengths = [2550,3050,3850,600,7350]
        at = np.concatenate([np.linspace(a,b-1,n) for a,b,n in zip(starts[:-1],starts[1:],lengths,strict=True)])
        aligned = q[np.rint(at).astype(int)]
        left.append(aligned[:,17:24]-aligned[0,17:24])
        strokes.append(aligned[2550:10050,31:]-aligned[2550,31:])
    if len(left)!=3:
        raise ValueError('Require three non-validation base demonstrations')
    return np.mean(left,axis=0),np.mean(strokes,axis=0),np.mean(centres,axis=0)


def plan(m,cfg,initial,calib):
    left, stroke, xy = calib
    start = m.qpos0.copy()
    start[7:52] = initial
    teacher = SimpleNamespace(model=m,cell=SimpleNamespace(domain=cfg),last=start)
    Tamp.plan_reach(teacher,36.5,.012,1.465,1.432,16.)
    teacher.lift[:,45:52] = teacher.closed
    centre = np.r_[xy,teacher.top[2]]
    path = [start]
    for u in np.linspace(0.,1.,31)[1:]:
        pose = path[-1].copy()
        pose[21] = .115*u
        path.append(teacher.solve(pose,teacher.top+u*(centre-teacher.top),25.+30.*u))
    carry = smooth(path,1500)
    path = [carry[-1]]
    for z in np.linspace(centre[2],1.079,26)[1:]:
        path.append(teacher.solve(path[-1],np.r_[xy,z],55.))
    vertical = smooth(path,1050)
    push = np.tile(vertical[-1],(len(stroke),1))
    push[:,38:52] += stroke
    rest = teacher.lift[0].copy()
    rest[45:52] = WRAP
    above = teacher.descend[-1].copy()
    above[45:52] = WRAP
    sequence = np.vstack([carry,vertical,push,vertical[::-1],carry[::-1],smooth(teacher.lift[::-1],1450),
                          smooth([teacher.lift[0],rest],650),smooth([rest,above],450),
                          smooth([above,teacher.descend[-1]],500),teacher.descend[::-1],
                          np.tile(teacher.descend[0],(500,1))])[:,7:52]
    sequence[:,17:24] = initial[17:24]+left
    if sequence.shape!=(17400,45) or not np.isfinite(sequence).all() or abs(np.diff(sequence,axis=0)).max()>.004:
        raise ValueError('Bad synthetic target')
    return sequence[::10].astype('f')


def collect(root,dest,shard):
    dest.mkdir(exist_ok=False,parents=True)
    with np.load(root/f'late{shard}'/'targets.npz') as data:
        seeds = data['seeds']
        starts = data['goals'][:,-1]
    calib = calibration(root)
    m,_ = Station.draw(int(seeds[0])).build()
    rows = []
    for i,(seed,q) in enumerate(zip(seeds,starts,strict=True)):
        if seed>=1000000000:
            raise ValueError('Reserved seed')
        rows.append(plan(m,Station.draw(int(seed)),q,calib))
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
