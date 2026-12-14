"""Validate the changed parameters and compare actual unextended approach costs.

Distinguish optimization labels (proposal for each training state) from a
single readout deployed across the four separate diagnostic states.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.grip.fit_physical_readout import inspect
from experiments.common.physical_readout import LENGTH,reward
from experiments.common.stable_review import load


def changed_rows(before,after):
    if before.keys()!=after.keys():
        raise ValueError('Different model schema')
    count = 0
    for k in before:
        if k!='model' and before[k]!=after[k]:
            raise ValueError('Changed metadata')
    a,b = before['model'],after['model']
    if a.keys()!=b.keys():
        raise ValueError('Different architecture')
    for key in a:
        x,y = a[key],b[key]
        if x.shape!=y.shape or x.dtype!=y.dtype or not torch.isfinite(y).all():
            raise ValueError('Invalid tensor')
        permitted = key in ('net.4.weight','net.4.bias')
        torch.testing.assert_close(x[7:] if permitted else x,y[7:] if permitted else y,atol=0.,rtol=0.)
        count += int((x!=y).sum())
    if not 0<count<=7*97:
        raise ValueError('Expected only a new angular readout')
    return count


def verify(root):
    original,updated = [root/name/'hand.pt' for name in ('fine6','slopeNet1')]
    fit = load(updated.parent/'fit.json')
    if fit['base']!=digest(original) or fit['hand']!=digest(updated):
        raise ValueError('Changed model digest')
    changes = changed_rows(*(torch.load(p,weights_only=True,map_location='cpu') for p in (original,updated)))
    seen = set()
    rewards = []
    for r in fit['rows']:
        data = inspect(root/r['name'],original)
        if data['seed'] in seen or any(data[k]!=r[k] for k in ('seed','baseline','proposal')):
            raise ValueError('Repeated training seed or changed reward')
        seen.add(data['seed'])
        rewards.append([r['baseline'],r['proposal']])
    if len(seen)!=14:
        raise ValueError('Incomplete training set')
    rewards = np.array(rewards)
    summary = dict(training_seeds=len(seen),improved_local_proposals=int((rewards[:,1]>rewards[:,0]).sum()),
                   median_training_rms_mm=np.median(np.sqrt(-rewards),axis=0).tolist())
    rows = []
    for i in range(4):
        folder = root/f'nstroke{i}'
        info = load(folder/'source.json')
        replay = load(folder/'control/result.json')
        if info['seed'] in seen or max(replay['replay_errors'].values())!=0.:
            raise ValueError('Non-independent diagnostic or replay error')
        seen.add(info['seed'])
        with np.load(Path(info['source'])/'world.npz') as data:
            nominal = data['nominal'][45000:45000+LENGTH]
            start = data['qpos'][45000]
        row = dict(seed=info['seed'])
        for branch,model in [('base6',original),('tuned',updated)]:
            path = folder/branch
            note = load(path/'result.json')
            if note['autonomous'] or not note['projected'] or note['donor'] or note['hand']!=digest(model):
                raise ValueError('Wrong branch comparison')
            with np.load(path/'world.npz') as src:
                w = {k:src[k][:LENGTH] for k in ('qpos','base_n','heel_n','grip_n','right_n','palm_n','park_n')}
                n = len(w['qpos'])
                if n>note['recorded']:
                    raise ValueError('Extended commands in local cost')
                np.testing.assert_array_equal(src['nominal'][:n],nominal[:n])
                np.testing.assert_array_equal(w['qpos'][0],start)
            cost,xy = reward(w,note['failure'] if n<LENGTH else None)
            row[branch] = dict(samples=n,reward=cost,rms_mm=float(np.sqrt(-cost)) if xy is not None else None,
                               final_mean_mm=xy.tolist() if xy is not None else None)
        rows.append(row)
        print(row,flush=True)
    improved = sum(r['tuned']['reward']>r['base6']['reward'] for r in rows)
    print(summary,'improved diagnostic',improved,flush=True)
    return dict(scope='1250 ms approach, not autonomous',changes=changes,training=summary,
                diagnostic_improved=improved,diagnostic=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    report = verify(args.root)
    if args.check:
        if report!=load(args.dest):
            raise ValueError('Different physical optimization report')
    else:
        save(args.dest,report)
