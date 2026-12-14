"""Distil a common physical-probe correction into causal joint feedback.

All sampling intervals and probe identifiers are offline labels. Export only
network weights/normalization. Do not select different probes by scene.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.signal import lfilter
from torch.nn import functional as F

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.grip.pad_feedback import AXES,RATES,SLEW,SMOOTH,PadNet,channels
from experiments.common.stable_review import load


def bands(v):
    return np.column_stack([lfilter([a],[1.,a-1.],v,axis=0,zi=(1.-a)*v[:1])[0] for a in RATES])


def history(folder):
    info = load(folder/'initial.json')
    if info['domain']['seed']>=10**9 or 'intervention' in info or info['scope']!='full-development':
        raise ValueError('Require ordinary development streams')
    with np.load(folder/'world.npz') as world,np.load(folder/'packets.npz') as data:
        base = world['nominal']
        value = channels(base[1:],data['q'][:-1],data['tau'][:-1],data['touch'][:-1])
    return bands(value),info['domain']['seed']


def labels(root,record,key):
    folder = root/record['folder']
    info = load(folder/'source.json')
    source = Path(info['folder'])
    if (info['autonomous'] or record['record']!=digest(source/'world.npz') or info['world']!=record['record']
            or key in ('control','repeat') or record['rows'][key]['failure']):
        raise ValueError('Require an uninterrupted training probe from this roll-in')
    x,seed = history(source)
    if seed!=record['seed']:
        raise ValueError('Different source scene')
    start,end = info['start']-1,info['end']-1
    y = np.zeros((len(x),2))
    for variant,sign in ((key,1.),('control',-1.)):
        trace = folder/(variant+'.npz')
        if digest(trace)!=record['traces'][variant]:
            raise ValueError('Different physical trial')
        with np.load(trace) as data:
            y[start:end] += sign*data['desired'][:,AXES]
    if not 0.<abs(y).max()<=.040001:
        raise ValueError('Unexpected drive range')
    return x,y,start,end


def smooth(request):
    result = np.empty_like(request,dtype=np.float64)
    prev = np.zeros(2)
    for i,row in enumerate(request):
        prev += np.clip((row-prev)/SMOOTH,-SLEW,SLEW)
        result[i] = prev
    return result


def evaluate(net,x,reference=None):
    with torch.no_grad():
        drive = net(torch.as_tensor(x,dtype=torch.float32)).numpy()
    v = smooth(drive)*1000
    row = dict(first_nonzero_ms=int(np.flatnonzero(np.any(drive,axis=1))[0]+1) if drive.any() else None,
               peak_mrad=abs(v).max(0).tolist(),before_mrad=float(abs(v[:56499]).max()),
               after_mrad=float(abs(v[57999:]).max(initial=0.)))
    if reference is not None:
        row['max_error_mrad'] = float(abs(v-1000*reference).max())
    return row


def train(root,report,dest,probe,diagnostics,updates=3000,stale=False):
    torch.manual_seed(24597)
    torch.set_num_threads(1)
    evidence = load(report)
    records = evidence['records']
    seeds = [r['seed'] for r in records]
    if evidence['autonomous'] or len(set(seeds))!=len(records) or len(seeds)<3:
        raise ValueError('Need distinct training scenes')
    examples = [labels(root,r,probe) for r in records]
    pos,neg = [],[]
    for x,y,a,b in examples:
        target = y+(SMOOTH-1.)*np.gradient(y,axis=0)
        segment = np.arange(a,b)
        segment = segment[np.any(abs(target[segment])>1.e-7,axis=1)]
        pos.append(np.column_stack([x[segment],100.*target[segment]]))
        neg.append(np.vstack([x[:a:10],x[b::10],x[a:segment[0]],x[segment[-1]+1:b],x[39500:42500:2]]))
        if stale:
            from experiments.grip.pad_negatives import augment
            neg.append(augment(x,a))
    positive = torch.as_tensor(np.vstack(pos),dtype=torch.float32)
    negatives = torch.as_tensor(np.vstack(neg),dtype=torch.float32)
    net = PadNet()
    floor = torch.tensor(np.tile(np.repeat([.012,.003,.014,.3,2.],[7,5,7,7,4]),2),dtype=torch.float32)
    net.mean.copy_(positive[:,:-2].mean(0))
    net.scale.copy_(positive[:,:-2].std(0).maximum(floor))
    noise = net.scale*.012
    opt = torch.optim.AdamW(net.parameters(),lr=.004)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,updates,eta_min=.00008)
    for _ in range(updates):
        sample = positive[torch.randint(len(positive),(160,))]
        quiet = negatives[torch.randint(len(negatives),(160,))]
        x = torch.cat([sample[:,:-2],quiet])
        z = ((x+noise*torch.randn_like(x)-net.mean)/net.scale).clamp(-5.,5.)
        logits = net.net(z)
        a,b = logits[:160].relu().chunk(2,dim=-1)
        # A negative margin discourages any drive on pickup or loaded strokes.
        loss = F.smooth_l1_loss(a-b,sample[:,-2:],beta=.08)+.6*F.relu(logits[160:]+.1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    net.eval()
    metrics = [evaluate(net,x,y) for x,y,_,_ in examples]
    check = {}
    for folder in diagnostics:
        x,seed = history(folder)
        if seed in seeds or str(seed) in check:
            raise ValueError('Repeated diagnostic scene')
        check[str(seed)] = evaluate(net,x)
    dest.mkdir(exist_ok=False,parents=True)
    with (dest/'pad.pt').open('xb') as f:
        torch.save(net.state_dict(),f)
    result = dict(autonomous=False,scope='offline command comparison only',probe=probe,report=digest(report),
                  seeds=seeds,updates=updates,fit=metrics,diagnostics=check,stale=stale,negatives=len(negatives))
    save(dest/'fit.json',result)
    print(result,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','report','dest'):
        p.add_argument(key,type=Path)
    p.add_argument('probe')
    p.add_argument('--stale',action='store_true')
    p.add_argument('diagnostics',type=Path,nargs='+')
    train(**vars(p.parse_args()))
