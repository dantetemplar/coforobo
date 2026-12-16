"""Fit the 7D task residual with a frozen fit01 prior on training states only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from coforobo.expert.env import EnvConfig
from coforobo.expert.ppo import PPOConfig, train

BOOST = 1.75
SEEDS = (31,47,83)
N_UPDATES = 40


def schedule(names, forks, root, cfg):
    if len(names)!=79 or len(forks)!=8 or not set(forks)<=set(names):
        raise ValueError('Expected training-only references and eight student prefixes')
    # Hold the minibatch of environments fixed across model seeds.
    rng = np.random.default_rng(746)
    shards = [[name] for name in sorted(forks)]
    for i,name in enumerate(rng.permutation(sorted(set(names)-set(forks)))):
        shards[i%8].append(str(name))
    shards[-1].append(shards[0][1])
    result=[]
    for shard in shards:
        for stage in range(5):
            row=[]
            for name in shard:
                case: dict = dict(ref_path=str(root/'refs'/(name+'.npz')),horizon_steps=cfg.rollout_steps)
                if name in forks and stage in (0,2,4):
                    case.update(phase='student',prefix=str(forks[name]),index={0:15,2:21,4:-2}[stage])
                else:
                    case.update(phase='loaded',path=str(root/'contact03'/(name+'.npz')))
                    if stage in (1,3):
                        case['pushes']=[dict(at=int(rng.integers(550,1050)),duration=40,
                                             body=str(rng.choice(['left_hand_mount','right_hand_mount'])),
                                             force=[0.,0.,float(rng.choice([-1.,1.]))])]
                row.append(case)
            result.append(row)
    return result


def fit(root: Path,out: Path,seed: int):
    torch.set_num_threads(1)
    parts = json.loads(Path(__file__).with_name('split01.json').read_text())
    names = sorted(parts['train'])
    forks = {}
    for name in names:
        path = root/'rollins'/(name+'.pt')
        if path.exists():
            r = torch.load(path,weights_only=True,map_location='cpu')
            forks[name] = out.parent/(name+'.npz')
            np.savez(forks[name],ticks=r['ticks'],q=r['q'].numpy(),dq=r['dq'].numpy(),
                     commands=r['commands'].numpy(),ctrl=r['ctrl'].numpy())
    cfg = PPOConfig(total_iterations=N_UPDATES,rollout_steps=82,num_envs=10,seed=seed,hidden=128,
                    minibatch=205,epochs=4,lr=.00014,save_every=N_UPDATES,log_std=-1.9,
                    contact_prior='/expert.pt',contact_boost=BOOST)
    windows = schedule(names,forks,root,cfg)
    refs = [root/'refs'/(name+'.npz') for name in names]
    train(refs,out,cfg,EnvConfig(action_scale=.0005),windows=windows)


if __name__ == '__main__':
    fit(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
