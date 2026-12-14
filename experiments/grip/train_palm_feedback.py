"""Distil the same motor-space grasp refinement across selected training states.

Only offline labels are aligned by rollout position. The exported state_dict
has no time, alignment, Jacobian, probe selection or trajectory input.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.grip.pad_negatives import SLICES,stale
from experiments.grip.palm_feedback import PalmNet,SLEW,SMOOTH
from experiments.feedback.pickup_height import START,LENGTH
from experiments.common.stable_review import load
from experiments.grip.train_pad_feedback import history


def training_pair(root,row,index):
    p = root/f'palmy{index}'
    info = load(p/'source.json')
    src = Path(info['source'])
    candidate = row['results']['up2']
    if (info['autonomous'] or row['source']!=src.name or digest(src/'world.npz')!=info['world']
            or candidate['failure'] or candidate['samples']!=LENGTH or candidate['violations']
            or candidate['right_lost'] or candidate['lift_mm']<90. or candidate['left_min_N']<=.5):
        raise ValueError('Require a screened physical grasp probe for every training state')
    x,seed = history(src)
    if seed!=row['seed'] or len(x)<START+LENGTH-1:
        raise ValueError('Mismatched command stream')
    target = np.zeros((len(x),7))
    for key,sign in [('up2',1.),('control',-1.)]:
        path = p/(key+'.npz')
        if digest(path)!=row['hashes'][key]:
            raise ValueError('Changed supervised drive')
        with np.load(path) as data:
            target[START-1:START-1+LENGTH] += sign*1000.*data['nominal'][:,31:38]
    if not 0.<abs(target).max()<3. or abs(np.diff(target,axis=0)).max()>SLEW*1000.:
        raise ValueError('Unexpected label range')
    return x,target


def prediction(net,x):
    with torch.no_grad():
        request = net(torch.as_tensor(x,dtype=torch.float32))[1].numpy().astype(float)
    delta = np.empty_like(request)
    prev = np.zeros(7)
    for i,angle in enumerate(request):
        prev += np.clip((angle-prev)/SMOOTH,-1000.*SLEW,1000.*SLEW)
        delta[i] = prev
    return delta


def evaluate(net,x,reference=None):
    delta = prediction(net,x)
    active = np.flatnonzero(abs(delta).max(1)>1.e-6)
    result = dict(peak_mrad=abs(delta).max(0).tolist(),before_mrad=float(abs(delta[:START-1]).max()),
                  after_mrad=float(abs(delta[42999:]).max(initial=0.)),
                  first_ms=int(active[0]+1) if len(active) else None,last_ms=int(active[-1]+1) if len(active) else None)
    if reference is not None:
        result['error_mrad'] = np.percentile(abs(delta[START-1:42600]-reference[START-1:42600]),[95,100]).tolist()
    return result


def negative_pool(examples):
    # Oversample near-identical nominal poses on the return, with and
    # without stale measurements. Only actual *training* histories.
    pool = []
    for x,_ in examples:
        if len(x)<58000:
            continue
        ids = np.arange(55200,58500,4)
        ids = ids[ids<len(x)]
        pool.append(x[ids])
        for lag in (30,85,155,220):
            for span in SLICES:
                pool.append(stale(x,ids[::3],lag,span))
    if not pool:
        raise ValueError('No long training roll-ins')
    return torch.as_tensor(np.vstack(pool),dtype=torch.float32)


def train(root,report,dest,diagnostics,hard=False):
    archive = load(report)
    rows = archive['rows']
    seeds = [r['seed'] for r in rows]
    if archive['autonomous'] or len(set(seeds))!=6 or len(rows)!=6:
        raise ValueError('Different training cohort')
    torch.manual_seed(97479)
    torch.set_num_threads(1)
    examples = [training_pair(root,r,i) for i,r in enumerate(rows)]
    positive,negative = [],[]
    for x,y in examples:
        request = y+(SMOOTH-1.)*np.gradient(y,axis=0)
        strength = np.linalg.norm(request,axis=1)
        strength /= strength.max()
        ids = np.flatnonzero(strength>1.e-5)
        positive.append(np.column_stack([x[ids],request[ids],strength[ids]]))
        other = np.r_[0:ids[0]:10,ids[-1]+1:len(x):10,ids[0]-400:ids[0],ids[-1]+1:ids[-1]+401]
        negative.append(x[other])
        for lag in (50,200):
            for span in SLICES:
                negative.append(stale(x,other[::3],lag,span))
    pos = torch.as_tensor(np.vstack(positive),dtype=torch.float32)
    neg = torch.as_tensor(np.vstack(negative),dtype=torch.float32)
    hard_neg = negative_pool(examples) if hard else None
    net = PalmNet()
    floor = torch.tensor(np.tile(np.repeat([.012,.003,.014,.3,2.],[7,5,7,7,4]),2),dtype=torch.float32)
    net.mean.copy_(pos[:,:-8].mean(0))
    net.scale.copy_(pos[:,:-8].std(0).maximum(floor))
    with torch.no_grad():
        net.modulate[-1].bias.fill_(.35)
    opt = torch.optim.AdamW(net.parameters(),lr=.003)
    steps = 4500
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00005)
    for _ in range(steps):
        batch = pos[torch.randint(len(pos),(160,))]
        values = torch.cat((batch[:,:-8],neg[torch.randint(len(neg),(160,))]))
        if hard:
            values = torch.cat((values,hard_neg[torch.randint(len(hard_neg),(128,))]))
        logits,delta = net(values+.008*torch.randn_like(values)*net.scale)
        objective = F.smooth_l1_loss(delta[:160],batch[:, -8:-1],beta=.02)
        objective += .35*F.smooth_l1_loss(logits[:160,0],batch[:,-1],beta=.015)
        objective += .4*F.relu(logits[160:320]+.06).mean()
        if hard:
            # Include the largest erroneous response as well as mean loss.
            objective += .35*F.relu(logits[320:]+.15).mean()+.1*F.relu(logits[320:].max()+.08)
        opt.zero_grad(set_to_none=True)
        objective.backward()
        opt.step()
        sched.step()
    net.eval()
    fit = [evaluate(net,x,y) for x,y in examples]
    diagnostic = {}
    for folder in diagnostics:
        x,seed = history(folder)
        if seed in seeds or str(seed) in diagnostic:
            raise ValueError('Training and diagnostics overlap')
        diagnostic[str(seed)] = evaluate(net,x)
    dest.mkdir(exist_ok=False,parents=True)
    with (dest/'palm.pt').open('xb') as f:
        torch.save(net.state_dict(),f)
    save(dest/'fit.json',dict(autonomous=False,scope='offline command diagnostic',seeds=seeds,
                              measurements=digest(report),updates=steps,positive=len(pos),negative=len(neg),
                              fit=fit,diagnostic=diagnostic,hard_examples=len(hard_neg) if hard else 0))
    for key,row in zip([*seeds,*diagnostic],fit+list(diagnostic.values()),strict=True):
        print(key,row['first_ms'],row['last_ms'],row['before_mrad'],row['after_mrad'],max(row['peak_mrad']),row.get('error_mrad'))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root','report','dest'):
        p.add_argument(name,type=Path)
    p.add_argument('diagnostics',type=Path,nargs='+')
    p.add_argument('--hard',action='store_true')
    train(**vars(p.parse_args()))
