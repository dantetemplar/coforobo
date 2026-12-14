"""Repeated initialization probe, not a scored episode or a motion policy.

Observe the unchanged live image before and after the sensor codec. Only
one decision from the usual inputs per process. Compare copies at the same
physical reset as well as deterministic replay of the saved actor input.
"""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common import cell_env
from experiments.common.cell_data import pack,unpack
from experiments.common.cell_teacher import save
from experiments.tamping.run_whole import WholeEnv
from experiments.stable.stable_actor import Actor
from experiments.common.stable_review import load
from experiments.stable.stable_sight import crop


def capture(root,dest,seed):
    if not 0<=seed<10**9:
        raise ValueError('Reserved evaluation scene')
    dest.mkdir(exist_ok=False)
    frames = []
    def monitor(rgb,noise,rng):
        frames.append(rgb.copy())
        return pack(rgb,noise,rng)
    actor = root/'field9/actor.pt'
    vision = root/'visual1/visual.npz'
    with patch.object(cell_env,'pack',monitor),WholeEnv(seed) as env:
        cell = env._cell
        initial = cell.data.qpos.copy()
        first, = frames
        # Observe a second scratch render of the same state. Do not feed
        # this rendering to the actor or change the sensor noise stream.
        duplicate = env._eyes.frame(initial,cell.powder.surface(),cell.dose,0).rgb
        np.testing.assert_array_equal(initial,cell.data.qpos)
        brain = Actor(actor,vision,cell.model.actuator_ctrlrange,gpu=True)
        obs = env.observe()
        while obs['rgb'] is None:
            obs = env.step(obs['previous'])
        codec = unpack(pack(first,cell.domain.noise,np.random.default_rng([seed,313])))
        np.testing.assert_array_equal(codec,obs['rgb'])
        goals = brain.act(obs)
        if goals.shape!=(100,45):
            raise ValueError('Unexpected decision')
        state = cell.data.qpos.copy()
        env.step(goals)
        if env.failure:
            raise ValueError(env.failure)
        trace = dict(initial=initial,first=first,duplicate=duplicate,delivered=obs['rgb'],
                     encoder_input=crop(obs['rgb']),sensors=obs['sensors'],previous=obs['previous'],
                     visual=brain.diagnostics[0]['raw'],goals=goals,at_decision=state,
                     final=cell.data.qpos.copy(),limits=cell.model.actuator_ctrlrange)
        with (dest/'start.npz').open('xb') as f:
            np.savez_compressed(f,**trace)
        info = dict(scope='single initial command chunk, no fast residuals',seed=seed,actor=digest(actor),
                    vision=digest(vision),lag=cell.domain.rgb_lag_ms,observations=digest(dest/'start.npz'))
        save(dest/'info.json',info)
        print(dest.name,seed,info['lag'],np.count_nonzero(first!=duplicate),flush=True)


def difference(a,b):
    if a.shape!=b.shape or a.dtype!=b.dtype:
        raise ValueError('Different stream format')
    delta = abs(a.astype(float)-b.astype(float))
    return dict(changed=int(np.count_nonzero(delta)),max_abs=float(delta.max()),mean_abs=float(delta.mean()))


def replay(root,folder):
    info = load(folder/'info.json')
    actor = root/'field9/actor.pt'
    visual = root/'visual1/visual.npz'
    if (digest(folder/'start.npz')!=info['observations'] or digest(actor)!=info['actor'] or
            digest(visual)!=info['vision'] or info['seed']>=10**9):
        raise ValueError('Different weights or trace')
    with np.load(folder/'start.npz') as data:
        item = dict(data)
    brain = Actor(actor,visual,item['limits'],gpu=True)
    goals = brain.act(dict(rgb=item['delivered'],sensors=item['sensors'],previous=item['previous']))
    np.testing.assert_array_equal(goals,item['goals'])
    np.testing.assert_array_equal(brain.diagnostics[0]['raw'],item['visual'])
    np.testing.assert_array_equal(crop(item['delivered']),item['encoder_input'])
    return info,item


def compare(root,folders):
    info,x = replay(root,folders[0])
    rows = []
    for folder in folders[1:]:
        meta,y = replay(root,folder)
        if meta|{'observations':info['observations']}!=info:
            raise ValueError('Different reset')
        diffs = {k:difference(x[k],y[k]) for k in x}
        rows.append(dict(folder=folder.name,trace=meta['observations'],differences=diffs,
                         repeat=difference(y['first'],y['duplicate'])))
        print(folder.name,[(k,d['changed'],d['max_abs']) for k,d in diffs.items() if d['changed']],flush=True)
    return dict(reference=info,repeat=difference(x['first'],x['duplicate']),pairs=rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--seed',type=int)
    p.add_argument('--folders',nargs='+',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    if args.seed is not None and not args.folders and not args.check:
        capture(args.root,args.dest,args.seed)
    elif args.seed is None and args.folders and len(args.folders)>=2:
        result = compare(args.root,args.folders)
        if args.check:
            if result!=load(args.dest):
                raise ValueError('Different comparison')
        else:
            save(args.dest,result)
    else:
        p.error('Choose one capture or compare multiple initialized processes')
