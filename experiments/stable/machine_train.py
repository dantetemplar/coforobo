"""Offline paired supervision of contact-contingent motion; no step labels in the actor."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.stable.stable_net import STRIDE, LAGS, Machine

# Teacher window adjacent to the first departure from the support. All indices
# below are confined to building training examples from aligned demonstrations.
BOUNDARY = 192//STRIDE


def images(pairs, device):
    groups = []
    for i in range(4):
        with np.load(pairs/f'{i}.npz') as data:
            groups.append(data['pairs'])
    train, val = [torch.as_tensor(batch,device=device) for batch in (np.vstack(groups[:3]),groups[-1])]
    net = Machine().to(device)
    head = nn.Linear(8,1).to(device)
    opt = torch.optim.AdamW([*net.parameters(),*head.parameters()],lr=.003)
    for _ in range(320):
        selected = train[torch.randint(len(train),(48,),device=device)].flatten(0,1).float()
        selected *= .78+.44*torch.rand(96,1,1,1,1,device=device)
        selected += 3.*torch.randn_like(selected)
        selected = selected.roll([int(v) for v in np.random.randint(-2,3,2)],dims=(2,3))
        output = head(net(selected.clamp(0,255))).reshape(-1,2)
        loss = F.softplus(1.+output[:,0]).mean()+F.softplus(1.-output[:,1]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        samples = []
        for group in (train,val):
            encoded = net(group.flatten(0,1)).reshape(len(group),2,8)
            delta = head(encoded).squeeze(-1)
            errors = int((delta[:,0]>=0).sum()+(delta[:,1]<=0).sum())
            print('machine',len(group)*2,'wrong',errors,'gap',float((delta[:,1]-delta[:,0]).min()),flush=True)
            samples.append(encoded)
    return net, samples


def delayed_histories(x, scenes, k, delay, lags, settle=None):
    # Insert stationary, paired histories into the training data. For identical
    # preceding commands, both continuing and waiting are valid, depending only
    # on the CURRENT visual observation. A resumed episode has a shifted history.
    raw = k[:,None]*STRIDE-lags
    past = torch.where(raw>=BOUNDARY*STRIDE,raw,
                       torch.minimum(raw+delay[:,None]*STRIDE,torch.full_like(raw,BOUNDARY*STRIDE)))
    batch = x[scenes[:,None],past.clip(min=0)]
    if settle is not None:
        # Prior field's measured change after a voluntary hold. Do not copy
        # stale arm rates from a still-moving arm over a stationary command.
        age = raw+(delay[:,None]-BOUNDARY)*STRIDE
        holding = (age>0) & (raw<=BOUNDARY*STRIDE)
        diff = settle[age.clip(0,len(settle)-1)]
        batch[:,:,:221] += holding[:,:,None]*diff
    return batch


def augment(x, ids, count, representations, lags, settle=None):
    n = len(x)
    scenes, k = ids//count, ids%count
    # Regular examples plus many counterfactual pairs with a variable stop.
    extra = torch.randint(n,(48,),device=x.device)
    repeated = torch.full_like(extra,BOUNDARY)
    delay = torch.randint(0,11,k.shape,device=x.device)
    delay[k<=BOUNDARY] = 0
    wait = torch.randint(0,11,extra.shape,device=x.device)
    delay = torch.cat((delay,wait,wait))
    scenes = torch.cat((scenes,extra,extra))
    k = torch.cat((k,repeated,repeated))
    batch = delayed_histories(x,scenes,k,delay,lags,settle)
    # Either indicator appearance is possible around button activation;
    # neither implies abandoning a press in progress. Do not correlate the
    # arrival of the first lit frame with an exact right-hand configuration.
    onset = torch.randint(153,161,k.shape,device=x.device)
    running = ((k*STRIDE>=onset) & (k<BOUNDARY)).long()
    running[-len(wait):] = 1
    target = k.clone()
    target[-len(wait):] = count
    groups = torch.randint(len(representations),running.shape,device=x.device)
    groups[-len(wait):] = groups[-2*len(wait):-len(wait)]
    vision = representations[groups,running]
    return batch, target, vision


def counterfactual(net, x, signatures, representations):
    n = len(x)
    lags = torch.tensor(LAGS,device=x.device)
    scenes = torch.arange(n,device=x.device)
    ids = scenes%len(representations)
    results = []
    for delay in (0,1,3,6,9,10):
        wait = torch.full_like(scenes,delay)
        k = torch.full_like(scenes,BOUNDARY)
        batch = delayed_histories(x,scenes,k,wait,lags)
        record = []
        for i in range(2):
            raw = net(batch,representations[ids,i])
            expected = signatures[BOUNDARY if i==0 else -1]
            record.append(int(((raw.sign()==expected).all(1)).sum()))
        results.append(record)
    return results
