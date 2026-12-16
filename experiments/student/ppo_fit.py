"""Train a fresh residual from the training partition only; no visual inputs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from coforobo.expert.env import EnvConfig
from coforobo.expert.ppo import PPOConfig, train


def schedule(train_set, root: Path, prefixes: dict, cfg: PPOConfig):
    rng = np.random.default_rng(cfg.seed)
    if not prefixes or not set(prefixes) <= train_set.keys():
        raise ValueError('Unexpected student roll-in')
    names = sorted(prefixes) + list(rng.permutation(sorted(train_set.keys()-prefixes.keys())))
    width = cfg.num_envs
    names += names[:(-len(names)) % width]
    windows = []
    for first in range(0,len(names),width):
        shard = names[first:first+width]
        for stage in range(5):
            row = []
            for name in shard:
                p: dict = dict(ref_path=str(root/'refs'/(name+'.npz')),horizon_steps=cfg.rollout_steps)
                if name in prefixes and stage in (0,2,4):
                    p.update(phase='student',prefix=str(prefixes[name]),index={0:5,2:15,4:-1}[stage])
                else:
                    p['phase'] = ('slice','carry','grasp','slice','carry')[stage]
                    if stage == 3:
                        last = (train_set[name]['samples']-cfg.rollout_steps*20)//100
                        p['tick'] = 100*int(rng.integers(0,last+1))
                    if stage in (0,2,4):
                        p['pushes'] = [dict(at=int(rng.integers(200,850)),duration=40,
                                            body=str(rng.choice(['left_hand_mount','right_hand_mount'])),
                                            force=[0.,float(rng.choice([-1.,1.])),0.])]
                row.append(p)
            windows.append(row)
    return windows


def fit(root: Path, out: Path):
    torch.set_num_threads(1)
    parts = json.loads(Path(__file__).with_name('split01.json').read_text())
    train_set = parts['train']
    assert len(train_set) == 79 and len({row['seed'] for row in train_set.values()}) == 43
    prefixes = {}
    for name in sorted(train_set):
        path = root/'rollins'/(name+'.pt')
        if path.exists():
            record = torch.load(path,weights_only=True,map_location='cpu')
            prefixes[name] = out.parent/(name+'.npz')
            np.savez(prefixes[name],ticks=record['ticks'],q=record['q'].numpy(),dq=record['dq'].numpy(),
                     commands=record['commands'].numpy(),ctrl=record['ctrl'].numpy())
    if len(prefixes) != 8:
        raise ValueError('Expected the eight BC training traces')
    cfg = PPOConfig(total_iterations=40,rollout_steps=96,num_envs=10,seed=19,
                    minibatch=320,epochs=3,lr=4e-5,save_every=40)
    windows = schedule(train_set,root,prefixes,cfg)
    refs = [root/'refs'/(n+'.npz') for n in sorted(train_set)]
    train(refs,out,cfg,EnvConfig(action_scale=.0005),windows=windows)


if __name__ == '__main__':
    fit(Path(sys.argv[1]),Path(sys.argv[2]))
