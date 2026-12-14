"""Physical training roll-ins of kinematic labels. Never autonomous evaluations.

The teacher is indexed only here, by a verified training row. We record real
sensor/action histories even on failure. No recorded drive is used by Actor.
"""
import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from coforobo.perception.dino_encoder import digest
from experiments.common.bare import BareEnv,VERSION
from experiments.common.cell_teacher import save
from experiments.common.stable_review import load
from experiments.stable.stable_sight import crop


def collect(root,labels,index,dest,relief_mm=0.):
    with np.load(root/'visual1/supervision.npz') as data:
        if not 0<=index<int(data['train']):
            raise ValueError('Training scenes only')
        seed = int(data['seeds'][index])
    shard,row = divmod(index,128)
    source = root/f'shard{shard}/examples.npz'
    target = labels/f'shard{shard}/labels.npz'
    if load(target.parent/'fit.json')['source']!=digest(source):
        raise ValueError('Different supervision')
    with np.load(source) as a,np.load(target) as b:
        if seed!=a['seeds'][row] or seed!=b['seeds'][row] or seed>=10**9:
            raise ValueError('Different training row')
        knots = a['goals'][row].astype(float)
        knots[:,17:24] = b['left'][row]
        if 'right' in b:
            knots[:,31:38] = b['right'][row]
    if relief_mm:
        from experiments.bare.bare_seating import shifted,Chain
        from experiments.grip.pair_feedback import Arms
        knots = shifted(Chain(Arms().model),knots,relief_mm)
    path = CubicSpline(np.arange(2820)*10.,knots)(np.arange(28200).clip(max=28190))
    dest.mkdir(exist_ok=False,parents=True)
    with BareEnv(seed) as env:
        cell = env._cell
        save(dest/'initial.json',dict(scope='bare-kinematic-training',autonomous=False,index=index,
                                       source=digest(source),labels=digest(target),domain=asdict(cell.domain),
                                       relief_mm=relief_mm,tool=VERSION))
        if abs(np.diff(path,axis=0)).max()>.004:
            raise ValueError('Excess teacher command slew')
        lo,hi = cell.model.actuator_ctrlrange.T
        path = path.clip(lo,hi)
        obs = env.observe()
        rows = []
        try:
            while obs['rgb'] is None and not env.failure:
                obs = env.step(obs['previous'])
            for i,block in enumerate(np.split(path,282)):
                if env.failure:
                    break
                rows.append((crop(obs['rgb']),obs['sensors'],obs['previous'],env._tick))
                obs = env.step(block)
                if i%50==0:
                    print(i,flush=True)
        except (ValueError,RuntimeError,FloatingPointError) as exc:
            env.failure = str(exc)
        n = len(cell.trace['ctrl'])
        world = {k:np.asarray(v[:n]) for k,v in cell.trace.items()}
        with (dest/'world.npz').open('xb') as f:
            np.savez_compressed(f,**world,nominal=[h[6] for h in cell.controller.history[:n]],
                                end_qpos=cell.data.qpos,end_qvel=cell.data.qvel)
        with (dest/'observations.npz').open('xb') as f:
            np.savez_compressed(f,**dict(zip(('rgb','sensors','previous','ticks'),zip(*rows),strict=True)))
        tilt = np.degrees(np.arccos(np.clip(1.-2.*np.square(world['qpos'][:,57:59]).sum(1),-1.,1.)))
        report = dict(autonomous=False,seed=seed,queries=len(rows),steps=n,failure=env.failure,
                      picked=bool(cell.picked),return_tick=cell.return_tick,dose=float(cell.dose),
                      last_tilt_deg=float(tilt[-1]),fork_peak_N=float(world['fork_n'].max()),
                      max_lift_mm=float((world['qpos'][:,55]-cell.floor_z).max()*1000))
        save(dest/'training.json',report)
        print(report,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('labels',type=Path)
    p.add_argument('index',type=int)
    p.add_argument('dest',type=Path)
    p.add_argument('--relief-mm',type=float,default=0.)
    collect(**vars(p.parse_args()))
