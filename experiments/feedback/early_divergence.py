"""Diagnose paired full development runs before precision approach.

The nominal actions and the feedback states may both diverge in live runs.
Separately evaluate the base right network on the augmented run's *same*
nominal commands and packets; that contrast alone measures the additional
angular drive. It cannot attribute later mechanical divergence to one cause.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.common.compress_net import Hand
from experiments.common.proprio import Packet
from experiments.feedback.sham_sensitivity import first_cross,onset
from experiments.common.stable_review import load


def same_inputs(folder,base):
    n = min(load(folder/'prefix.json')['samples'],45000)
    net = Hand(base)
    with np.load(folder/'world.npz') as data,np.load(folder/'packets.npz') as sensors:
        command = data['nominal'][:n]
        issued = data['desired'][:n,31:38]
        signals = {k:sensors[k][:n] for k in Packet.__annotations__}
    predicted = command[:,31:38].copy()
    for i,nominal in enumerate(command[1:]):
        packet = Packet(**{k:v[i] for k,v in signals.items()})
        predicted[i+1] = net.correct(nominal,packet)[31:38]
    delta = abs(issued-predicted).max(1)
    if not np.isfinite(delta).all():
        raise ValueError('Nonfinite motor difference')
    return dict(steps=n,first=first_cross(delta,0.),first_micro=first_cross(delta,1.e-6),
                max_prelanding_rad=float(delta[:34200].max()),max_landing_rad=float(delta[34200:36000].max()),
                max_rad=float(delta.max()))


def inspect(root,series,i):
    a,b = [root/f'{series}{j}_{i}' for j in (0,1)]
    x,y = [load(p/'initial.json') for p in (a,b)]
    if (x['scope']!='full-development' or x['domain']['seed']>=10**9 or x['domain']['pulse'] or
            'intervention' in x or 'intervention' in y or x|{'hand':y['hand']}!=y):
        raise ValueError('Mismatched paired reset or actor')
    base = root/'fine8/hand.pt'
    model = root/load(root/f'{series}1_plan.json')['hand']/'hand.pt'
    if x['hand']!=digest(base) or y['hand']!=digest(model):
        raise ValueError('Different hand weights')
    state = torch.load(model,weights_only=True,map_location='cpu')
    if not state['history_motor'] or state['base_hash']!=x['hand']:
        raise ValueError('Unexpected base controller')
    with np.load(a/'world.npz') as left,np.load(b/'world.npz') as right:
        stop = min(45000,len(left['ctrl']),len(right['ctrl']))
        changes = {k:onset(left[k][:stop],right[k][:stop]) for k in ('nominal','desired','ctrl','qpos')}
        p,q = left['qpos'][:stop],right['qpos'][:stop]
        holder = np.linalg.norm(p[:,53:56]-q[:,53:56],axis=1)*1000
        left_drive = onset(left['desired'][:stop,17:24],right['desired'][:stop,17:24])
    control = same_inputs(a,base)
    if control['max_rad']!=0.:
        raise ValueError('Failed base replay')
    extra = same_inputs(b,base)
    print(series,i,changes['nominal']['first'],changes['desired']['first'],extra,flush=True)
    return dict(seed=x['domain']['seed'],shared_ms=stop,streams=changes,left=left_drive,
                first_holder_100um=first_cross(holder,.1),max_holder_mm=float(holder.max()),
                control=control,extra=extra,world=[digest(p/'world.npz') for p in (a,b)],
                signals=[digest(p/'packets.npz') for p in (a,b)],outcomes=[load(p/'prefix.json')['failure'] for p in (a,b)])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('groups',nargs='+')
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    records = [inspect(args.root,group,i) for group in args.groups for i in range(4)]
    if len(set(r['seed'] for r in records))!=len(records):
        raise ValueError('Repeated reset')
    result = dict(scope='paired pre-approach sensitivity; not a causal success claim',records=records)
    if args.check:
        if result!=load(args.dest):
            raise ValueError('Different onset comparison')
    else:
        save(args.dest,result)
