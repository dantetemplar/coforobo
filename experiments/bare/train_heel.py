"""Distil the privileged support adjustment into a low-dimensional hand feedback field."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.signal import lfilter
from torch.nn import functional as F

from experiments.common.cell_teacher import save
from experiments.bare.heel_net import Wrist, channels


def data(folder):
    info = json.loads((folder/'result.json').read_text())
    if info['failure'] or info['seed']>=1000000000 or info['mode'] not in ('teacher','control'):
        raise ValueError('Not a valid training branch')
    with np.load(folder/'world.npz') as w, np.load(folder/'packets.npz') as p:
        nominal = w['nominal'][:,17:24]
        applied = p['desired'][:,17:24]
        delta = (applied-nominal)*1000
        heel = w['heel_n']
        x = channels(p['q'],p['tau'],p['touch'][:,0])
    # The correction has 1 ms feedback latency. Mirror the deployed IIR.
    smooth = lfilter([.06],[1.,-.94],x,axis=0,zi=.94*x[:1])[0]
    reaction = lfilter([.06],[1.,-.94],heel)
    t = np.arange(1,len(x),5)
    active = t+info['tick']>=35500
    obs = np.column_stack((nominal[t],smooth[t-1],delta[t-1,3]))
    return obs,reaction[t-1],active,delta[t]


def train(root,dest):
    torch.manual_seed(87420)
    torch.set_num_threads(1)
    rows = []
    for i in [1,2,3]:
        prefix = 'warm_' if i==2 else ''
        for mode in ('teacher','control'):
            folder = root/f'heel{i}'/(prefix+mode)
            if mode=='control':
                drift = json.loads((folder/'result.json').read_text())['max_drift']
                if max(drift.values())>1e-8:
                    raise ValueError('Inexact warm start')
            rows.append(data(folder))
    obs,reaction,active,delta = [np.concatenate(t) for t in zip(*rows,strict=True)]
    # One empirical direction describes the seven simultaneous corrections.
    direction = np.linalg.lstsq(delta[:,3:4],delta,rcond=None)[0][0]
    # Supervised extrapolation of the expert's bounded integrator. Heel force
    # is only a target. Both corrected and deficient supports receive labels.
    target = np.clip(obs[:,38]+1.8*np.clip(6.-reaction,-5.,5.),-3.5,21.)
    model = Wrist()
    model.mean.copy_(torch.tensor(obs[active,:38].mean(0)))
    low = np.repeat([.004,.012,.09,.003,.05,.6],[7,7,7,7,7,3])
    model.scale.copy_(torch.tensor(np.maximum(low,obs[active,:38].std(0))))
    # Screen against spurious wrist corrections across the learner approach,
    # including a failed roll-in before the landing. No future commands used.
    other = []
    for i in range(4):
        with np.load(root/f'both{i}'/'world.npz') as w:
            other.append(w['desired'][:34200:20,17:24])
    negative = np.vstack([*other,obs[~active,:7]])
    positive = torch.tensor(obs[active],dtype=torch.float32)
    quiet = torch.tensor(negative,dtype=torch.float32)
    labels = torch.tensor(target[active,None],dtype=torch.float32)
    scale = torch.tensor(np.repeat([.00035,.0002,.025,.0002,.025,.06,.02],[7,7,7,7,7,3,1]),dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.002)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt,1800,eta_min=.0002)
    for k in range(1800):
        ids = torch.randint(len(positive),(192,))
        batch = positive[ids]+torch.randn(192,39)*scale
        expected = labels[ids]
        quiet_pose = quiet[torch.randint(len(quiet),(192,))]
        quiet_pose += torch.randn_like(quiet_pose)*.00035
        neg = torch.cat((quiet_pose,batch[:,7:]),1)
        context,request = model(torch.cat([batch,neg]))
        a,b = context.chunk(2)
        y = request[:192]
        loss = F.smooth_l1_loss(y,expected,beta=.4)+.25*(F.softplus(-a).mean()+F.softplus(b).mean())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        decay.step()
    model.eval()
    with torch.no_grad():
        mae = float(abs(model(positive)[1]-labels).mean())
        activation = model.motor(((quiet-model.mean[:7])/model.scale[:7]).clamp(-5,5)).sigmoid()
    dest.mkdir(exist_ok=False,parents=True)
    with (dest/'wrist.pt').open('xb') as f:
        torch.save(dict(model=model.state_dict(),direction=torch.tensor(direction)),f)
    result = dict(training_branches=len(rows),positive=len(positive),negative=len(negative),train_mae_mrad=mae,
                  early_max_activation=float(activation.max()),direction=direction.tolist(),
                  max_residual_mrad=float(abs(delta-delta[:,3:4]*direction).max()))
    save(dest/'fit.json',result)
    print(result,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    train(**vars(p.parse_args()))
