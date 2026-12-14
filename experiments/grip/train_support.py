"""Fit local wrist adjustments from real contacts and corrective teacher labels, offline only."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline
from scipy.signal import lfilter
from torch.nn import functional as F

from experiments.common.cell_teacher import save
from experiments.bare.heel_net import channels
from experiments.common.support_net import Adjust


def load(path):
    return json.loads(path.read_text())


def observed(packets):
    raw = channels(packets['q'],packets['tau'],packets['touch'][:,0])
    filtered = lfilter([.025],[1.,-.975],raw,axis=0,zi=.975*raw[:1])[0]
    return np.vstack((filtered[:1],filtered[:-1]))


def landmarks(root):
    with np.load(root/'late0/targets.npz') as data:
        start = data['goals'][0,:,17:24]
    return CubicSpline(np.arange(len(start))*10+28200,start)


def branch(root,i,prior,extra=(),*,prefix='state'):
    folder = root/f'{prefix}{i}'
    meta = load(folder/'source.json')
    if meta['domain']['seed']>=1000000000:
        raise ValueError('Reserved seed')
    if max(load(folder/'control/result.json')['exact_errors'].values())>1e-8:
        raise ValueError('Different learner state')
    teaching = 'aligned' if prefix=='hover' else 'landing'
    report = load(folder/teaching/'result.json')
    if not report['settled'] or report['autonomous']:
        raise ValueError('Require successful expert relabel')
    with np.load(folder/teaching/'packets.npz') as labels, np.load(folder/teaching/'world.npz') as w:
        target = labels['desired'][:,17:24]
        ref = w['nominal'][:,np.r_[14,17:24]]
    n = len(ref)
    t = np.arange(n)+meta['tick']-meta['domain']['rgb_lag_ms']
    # The original failed actor may have no commands after loss of contact.
    # Use the nominal left-arm prior in that gap, never future learner signals.
    count = load(folder/'control/result.json')['samples']
    if count<n:
        ref[count:,1:] = prior(t[count:])
    delta = (target-ref[:,1:])*1000
    change = np.gradient(delta,axis=0)
    desired = delta+85*change
    rows = []
    for variant in (teaching,'control',*extra):
        if variant in extra:
            record = load(folder/variant/'result.json')
            if record['mode']!='student' or record['seed']!=report['seed'] or record['tick']!=report['tick']:
                raise ValueError('Different learner branch')
        with np.load(folder/variant/'packets.npz') as packets:
            x = observed(packets)
        n = min(len(x),len(desired))
        rows.append((np.column_stack((ref[:n],x[:n]))[::5],desired[:n:5],t[:n:5]))
    return rows


def older(root):
    rows = []
    for i in [1,2,3]:
        prefix = 'warm_' if i==2 else ''
        folder = root/f'heel{i}'
        with np.load(folder/(prefix+'teacher')/'packets.npz') as p, np.load(folder/(prefix+'teacher')/'world.npz') as w:
            ref = w['nominal'][:,np.r_[14,17:24]]
            target = 1000*(p['desired'][:,17:24]-ref[:,1:])
        # A separately measured compensator covers low-grip poses not seen in
        # the new expert branches. Avoid a derivative spike at feedback onset.
        for mode in ('teacher','control'):
            with np.load(folder/(prefix+mode)/'packets.npz') as p:
                x = observed(p)
            rows.append((np.column_stack((ref,x))[::10],target[::10],np.arange(len(x))[::10]+34200))
    return rows


def press_samples(root):
    # Full expert contacts. A single offline wrist relation across torso lean,
    # identical to the coordinated nominal prior. Fit residuals in command
    # space only; rollout receives neither the prior curve nor teacher phase.
    from experiments.tamping.coordinated import coupled
    grid = np.linspace(0.,.115,121)
    q0 = landmarks(root)(42590)
    goals = np.zeros((1,len(grid),29))
    goals[0,:,0] = grid
    goals[0,:,1:8] = q0
    positions,_ = coupled(q0,goals)
    reference = CubicSpline(grid,positions[0])
    rows = []
    index = load(root.parent/'spatial_01/index.json')
    folders = [root.parent/'hold_01'/f"s{r['seed']}" for r in index['episodes']
               if r['source']=='held-ik' and r['split']=='train']
    folders.append(root/'dagger1')
    for folder in folders:
        info = load(folder/'initial.json')
        if not load(folder/'result.json')['success'] or info['domain']['seed']>=1000000000:
            raise ValueError('Not a training reference')
        with np.load(folder/'telemetry.npz') as data:
            x = observed(data)
            desired = data['desired']
        pose = desired[:,14]
        ref = reference(pose)
        offsets = 1000*(desired[:,17:24]-ref)
        target = offsets+85*np.gradient(offsets,axis=0)
        at = np.arange(info['stages']['carry'],len(x),10)
        rows.append((np.column_stack([pose,ref,x])[at],target[at],at))
    return rows


def train(root,dest,extra=(),press=False,hover=(),reaction=()):
    torch.manual_seed(85906)
    torch.set_num_threads(1)
    prior = landmarks(root)
    rows = [r for i in range(4) for r in branch(root,i,prior,extra)]+older(root)
    for i in hover:
        rows += branch(root,i,prior,prefix='hover')
    if press:
        rows += press_samples(root)
    if reaction:
        from experiments.grip.reaction_labels import teach
        rows += teach(reaction)
    x,y,t = [np.concatenate(items) for items in zip(*rows,strict=True)]
    # Time is strictly an offline teacher annotation. All packets, all poses
    # use the same seven continuous outputs at deployment.
    active = t>=34300
    early = []
    for name in ('both','sync'):
        for i in range(4):
            with np.load(root/f'{name}{i}'/'world.npz') as w:
                early.append(w['desired'][:34100:20,np.r_[14,17:24]])
    x = x.astype('f')
    model = Adjust()
    model.mean.copy_(torch.tensor(x[active].mean(0)))
    low = np.repeat([.04,.012,.02,.1,.002,.05,.6],[1,7,7,7,7,7,3])
    model.scale.copy_(torch.tensor(np.maximum(low,x[active].std(0))))
    features = torch.tensor(x)
    labels = torch.tensor(y,dtype=torch.float32)
    weights = torch.tensor(active,dtype=torch.float32)
    quiet = torch.tensor(np.vstack(early),dtype=torch.float32)
    onset = torch.tensor(np.flatnonzero(t<35500))
    tilt = torch.tensor(np.flatnonzero(t>42600))
    noise = torch.tensor(np.repeat([.0001,.00015,.00025,.012,.00009,.007,.035],[1,7,7,7,7,7,3]),dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,2200,eta_min=.00012)
    for step in range(2200):
        idx = torch.cat([torch.randint(len(x),(192,)),onset[torch.randint(len(onset),(96,))],
                         tilt[torch.randint(len(tilt),(64,))]])
        packet = features[idx]+noise*torch.randn(len(idx),39)
        others = quiet[torch.randint(len(quiet),(128,))]
        negative = torch.cat([others,packet[:128,8:]],dim=1)
        context,delta = model(torch.cat([packet,negative]))
        truth = torch.cat([weights[idx],torch.zeros(128)])
        loss = F.smooth_l1_loss(delta[:len(idx)],labels[idx],beta=.25)
        loss += F.binary_cross_entropy_with_logits(context.ravel(),truth)*.5
        loss += delta[len(idx):].abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        scheduler.step()
    with torch.no_grad():
        err = abs(model(features)[1]-labels).mean(1).numpy()
        modulation = model.modulate(((quiet-model.mean[:8])/model.scale[:8]).clamp(-5,5)).sigmoid()
    result = dict(branches=len(rows),examples=len(x),quiet=len(quiet),extra=list(extra),
                  hover=list(hover),reaction=[str(p) for p in reaction],
                  train_mae_mrad=float(err.mean()),tilt_mae_mrad=float(err[t>42600].mean()),
                  approach_mae_mrad=float(err[t<35500].mean()),max_early_activation=float(modulation.max()))
    dest.mkdir(exist_ok=False,parents=True)
    with (dest/'wrist.pt').open('xb') as f:
        torch.save(dict(model=model.state_dict(),layout='vector'),f)
    save(dest/'fit.json',result)
    print(result,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--extra',nargs='+',default=[])
    p.add_argument('--press',action='store_true')
    p.add_argument('--hover',type=int,nargs='+',default=[])
    p.add_argument('--reaction',type=Path,nargs='+',default=[])
    train(**vars(p.parse_args()))
