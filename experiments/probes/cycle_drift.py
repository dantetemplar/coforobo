"""Local development probe. Compare BC/PPO closed loops on identical train seeds.

The snapshot bank is opened for analysis only AFTER the unassisted trial.
Group swaps are offline diagnostics, not allowed observations or recovery actions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

import torch
from coforobo_h2.proprio import actuator_map

from coforobo.env.bare import BareStation
from coforobo.expert.cycle_audit import audit
from coforobo.expert.cycle_env import features
from coforobo.expert.cycle_train import TASK, Policy, load_bank
from coforobo.expert.v5 import indices, verify_runtime
from coforobo.expert.v5_scene import StationGeometry

GROUPS = {'q':(0,45),'dq':(45,90),'touch':(90,156),'previous':(156,201),'tools':(201,215),
          'scene':(215,247),'bed':(247,272),'base':(272,285),'tool_vel':(285,297),'loads':(297,317)}


def errors(net,actual,ref,y):
    """One-node command RMSE on the same first 0.5 s, normalized back to mrad."""
    n = min(len(actual),len(ref),15)
    if not n:
        raise ValueError('No decisions')
    def rms(x):
        e = (net(x[:n])[0][:,:28]-y[:n])*100.
        return round(float(e.square().mean().sqrt()),4)
    results = {'nodes':n,'demo':rms(ref),'live':rms(actual)}
    for key,(a,b) in GROUPS.items():
        modified = actual[:n].clone()
        modified[:,a:b] = ref[:n,a:b]
        results[key] = rms(modified)
    return results


@torch.no_grad()
def trial(net,seed,root,limit):
    inputs = []
    hook = net.register_forward_pre_hook(lambda module,args: inputs.append(args[0].detach().clone()))
    try:
        result = audit(net,seed,monotonic()+limit)
    finally:
        hook.remove()
    observed = torch.cat(inputs,0)
    domain,data,_ = load_bank((root/f'{seed}.npz').read_bytes())
    if seed!=domain:
        raise ValueError('Mismatched scene')
    model,_ = BareStation.draw(seed).build()
    joint = model.actuator_trnid[:,0]
    pos,vel = model.jnt_qposadr[joint],model.jnt_dofadr[joint]
    device = observed.device
    sdk = torch.as_tensor(actuator_map(model),device=device).argsort()
    q,v,prev,touch,loads,bed = (torch.as_tensor(data[k],dtype=torch.float32,device=device)
                               for k in ('qpos','qvel','motor_goal' if 'motor_goal' in data else 'prev','touch','loads','coffee'))
    demo = features(q,v,prev,touch,loads,bed,StationGeometry(model,device),pos,vel,sdk)[:-1]
    target = torch.diff(prev[:,indices(model)],dim=0)/.1
    return dict(result,one_step_mrad=errors(net,observed,demo,target))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('starts',type=Path)
    parser.add_argument('weights',type=Path,nargs='+')
    parser.add_argument('--limit',type=float,default=90.)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    runtime = verify_runtime()
    net = Policy().cuda().eval()
    with args.out.open('x') as out:
        for path in args.weights:
            data = torch.load(path,weights_only=True,map_location='cpu')
            if data['task']!=TASK or data['runtime']['sha256']!=runtime['sha256']:
                raise ValueError('Incompatible checkpoint')
            net.load_state_dict(data['net'])
            for bank in sorted(args.starts.glob('*.npz')):
                report = trial(net,int(bank.stem),args.starts,args.limit)
                line = json.dumps(dict(update=data['update'],**report),allow_nan=False)
                print(line,file=out,flush=True)
                print(line,flush=True)


if __name__=='__main__':
    main()
