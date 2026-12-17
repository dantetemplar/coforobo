"""Pickup-only denoising BC diagnostic. Never a replacement for end-to-end PPO.

Uses the initial portafilter pose and previous commands, no clock, replay or
online access to demonstration states. No proprioceptive feedback in this
ablation: passing a grasp is not evidence of recovery.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

import torch
from torch import nn

from coforobo.env.bare import BareStation
from coforobo.expert.cycle_audit import exercise
from coforobo.expert.cycle_train import load_bank
from coforobo.expert.v5 import indices, verify_runtime
from experiments.student.grasp_eval import audit


class Field(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(nn.Linear(32,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),
                                   nn.Linear(256,256),nn.SiLU(),nn.Linear(256,28))

    def forward(self,p,s):
        return self.model(torch.cat((p,s),-1))


def scene(q):
    return torch.stack(((q[:,0]-.38)*30,(q[:,1]-.04)*30,q[:,6]*10,q[:,2]*0),1)


class Pickup(nn.Module):
    def __init__(self,field,ids):
        super().__init__()
        self.field = field
        self.ids = ids
        self.initial = self.context = None

    def forward(self,x):
        prev = x[:,156:201][:,self.ids]
        if self.initial is None:
            self.initial = prev.clone()
            self.context = scene(x[:,201:208])
        cmd = x.new_zeros(len(x),36)
        cmd[:,:28] = self.field((prev-self.initial)*3,self.context)
        return cmd,None


def fit(banks,ids,device):
    contexts,positions,labels = [],[],[]
    for path in banks:
        _,data,_ = load_bank(path.read_bytes())
        p = torch.tensor(data['motor_goal'][:241],device=device,dtype=torch.float32)[:,ids]
        pose = torch.tensor(data['qpos'][:1,-14:-7],device=device,dtype=torch.float32)
        contexts.append(scene(pose).expand(240,-1))
        positions.append(p[:-1]-p[0])
        labels.append(torch.diff(p,dim=0)/.1)
    s,x,y = map(torch.cat,(contexts,positions,labels))
    torch.manual_seed(4217)
    net = Field().to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=1e-3,fused=True)
    for it in range(4500):
        if it in (2500,3500,4200):
            opt.param_groups[0]['lr'] *= .25
        idx = torch.randint(len(x),(512,),device=device)
        t = y[idx]
        noise = torch.randn_like(t)*.02
        u = t/t.norm(dim=1,keepdim=True).clamp_min(.01)
        noise = noise-u*(u*noise).sum(1,keepdim=True)
        if it>=3500:
            noise *= .35
        pred = net((x[idx]+noise)*3,s[idx])
        loss = (pred-t+.18*noise/.1).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('aligned',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--seeds',type=int,nargs='+',required=True)
    args = parser.parse_args()
    verify_runtime()
    m,_ = BareStation.draw(17980019).build()
    ids = indices(m)
    if args.weights:
        field = Field().cuda()
        field.load_state_dict(torch.load(args.weights,weights_only=True))
        field.eval()
    else:
        field = fit(sorted(args.aligned.glob('*.npz')),ids,'cuda')
    with args.out.open('x') as out:
        if not args.weights:
            with args.out.with_suffix('.pt').open('xb') as f:
                torch.save(field.state_dict(),f)
        for seed in args.seeds:
            c,failure = exercise(Pickup(field,ids),seed,monotonic()+180,240)
            result = dict(seed=seed,**audit(c,failure,8000))
            print(json.dumps(result),file=out,flush=True)
            print('PICKUP',result,flush=True)


if __name__=='__main__':
    main()
