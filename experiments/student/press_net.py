"""Train residual displacement from student hand telemetry. No scene IDs in the network."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from coforobo.control.relative_servo import slip_input

ROOT=Path('out/student06')
FOLDERS=('data1','data2','adapt','soft','trained','level','exBase','exSlip','exercise')


def samples(t,s,relative=False,history=False):
    if len(t)<100:
        return None
    active=(t[:,10]>0)&(t[:,14]<9.)
    if not active.any():
        return None
    start=int(np.argmax(active))
    x=np.c_[s[:,43:57],s[:,-66:]]
    xx=slip_input(x,np.broadcast_to(x[start],x.shape),t[:,14],t[:,15])
    key=np.r_[x[start],s[start,12:43]]
    inputs=np.c_[xx,np.broadcast_to(key,(len(x),len(key))),x[:,14:]]
    y=t[:,11:13]-t[:,1:3]
    use=(np.arange(len(t))>=start)&(t[:,14]<13.)&(t[:,10]>0)
    if use.sum()<25:
        return None
    if relative:
        if history:
            if start<100:
                raise ValueError('Short free-grasp history')
            key=np.r_[key,x[start-100:start].reshape(5,20,80).mean(1).ravel()]
        return inputs[use],y[use]-y[use][:15].mean(0),key,s[use][:15,:12].mean(0)
    return inputs[use],y[use],key,None


def train(x,y,seed,steps):
    torch.manual_seed(seed)
    model=nn.Sequential(nn.Linear(x.shape[1],64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,2))
    opt=torch.optim.AdamW(model.parameters(),lr=.004)
    for _ in range(steps):
        j=torch.randint(len(x),(320,))
        pred=model(x[j]+.075*torch.randn_like(x[j]))
        loss=nn.functional.smooth_l1_loss(pred,y[j],beta=.1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return {f'{name}{i}':getattr(layer,name).detach().numpy() for i,layer in enumerate(list(model.children())[::2])
            for name in ('weight','bias')}


def hand_fit(data):
    first=np.stack([r[2] for r in data])
    target=np.stack([r[3] for r in data])
    records=[]
    for i in range(2):
        idx=np.r_[7*i:7*i+7,14+33*i:14+33*i+33,80+15+7*i:80+22+7*i]
        floor=np.r_[np.full(7,.00003),np.full(33,.12),np.full(7,.002)]
        temporal=first.shape[1]>111
        if temporal:
            idx=np.r_[idx,np.concatenate([111+j*80+idx[:40] for j in range(5)])]
            floor=np.r_[floor,np.tile(floor[:40],5)]
        x=first[:,idx]
        y=target[:,6*i:6*i+3]
        std=np.maximum(x.std(0),floor)
        if not temporal:
            std[-7:]/=.3
        z=((x-x.mean(0))/std).clip(-4.,4.)
        norms=(z*z).sum(1)
        dist=np.maximum(0.,norms[:,None]+norms[None]-2*z@z.T)
        width=8.*np.median(dist)
        reg=.003 if temporal else .01
        coef=np.linalg.solve(np.exp(-dist/width)+reg*np.eye(len(z)),y-y.mean(0))
        records.append(dict(input_idx=idx,input_mean=x.mean(0),input_scale=std,training_keys=z,
                            output_mean=y.mean(0),width=width,coef=coef))
    return {k:np.stack([record[k] for record in records]) for k in records[0]}


def fit(target,folders=FOLDERS,relative=False,history=False):
    torch.set_num_threads(1)
    names=set(json.loads(Path(__file__).with_name('split01.json').read_text())['train'])
    names.update(f'train_{1427300000+i}' for i in range(220))
    data=[]
    seen=set()
    for folder in folders:
        for path in sorted((ROOT/folder).glob('*.npz')):
            if target.name=='contact.npz' and folder=='round1' and int(path.stem.split('_')[1])>=1427300160:
                continue
            if path.stem not in names:
                raise ValueError('Not a training scene')
            with np.load(path) as a:
                row=samples(a['trace'],a['samples'],relative,history)
                if row is not None:
                    data.append(row)
                    seen.add(path.stem)
    x=np.concatenate([row[0] for row in data])
    y=np.concatenate([row[1] for row in data])
    floor=np.r_[np.full(14,.00012),np.full(6,.25),np.full(14,.00012),np.full(8,.2),np.ones(5)*.1,
                np.full(14,.00008),np.full(66,.12),np.full(31,.002),np.full(66,.12)]
    mean=x.mean(0)
    scale=x.std(0).clip(floor)
    features=torch.tensor(((x-mean)/scale).clip(-4,4),dtype=torch.float32)
    labels=torch.tensor(y,dtype=torch.float32)
    learners=[train(features,labels,k,900) for k in (24,27,45)]
    weights={k:np.stack([r[k] for r in learners]) for k in learners[0]}
    with np.load(ROOT/'settle2.npz') as f:
        params=dict(f)
    params.update(net_mean=mean,net_scale=scale,**weights)
    if relative:
        params.update(hand_fit(data))
        if history:
            params['averages']=5
    with target.open('xb') as f:
        np.savez_compressed(f,**params)
    print(target,len(data),len(seen),len(x),flush=True)


if __name__=='__main__':
    import sys
    if len(sys.argv)>1:
        fit(ROOT/sys.argv[1],(*FOLDERS,*sys.argv[2:]),relative=True,history=sys.argv[1].startswith('memory'))
    else:
        fit(ROOT/'network.npz')
