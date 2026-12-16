"""Tiny end-to-end H2 projection update through the frozen Psi0 motor stream.

This is a wiring and gradient check, not a budget for training a new flow.
Only train scenes are used, including the fixed batch for the loss check.
"""
from __future__ import annotations

import json
from time import perf_counter

import torch
from torch import nn

from experiments.probes.psi_transfer import HEADER, ROOT, features, inputs, sample, weights


def ports(width):
    modules = inputs(width)
    modules['output'] = nn.Linear(width,90)
    return modules


def flow_batch(clean,noise,sigma):
    if clean.shape!=noise.shape or sigma.shape!=(len(clean),):
        raise ValueError('Mismatched batch')
    s = sigma[:,None,None]
    return (1-s)*clean+s*noise,noise-clean


def velocity(w,modules,state,noisy,sigma):
    return modules['output'](features(w,modules,state,noisy,1000*sigma))


def update(w,modules,optimizer,state,clean,noise,sigma):
    noisy,target = flow_batch(clean,noise,sigma)
    optimizer.zero_grad(set_to_none=True)
    pred = velocity(w,modules,state,noisy,sigma)
    loss = (pred-target).square().mean()
    loss.backward()
    grads = {}
    for key,layer in modules.items():
        grads[key] = sum(float(p.grad.norm()) for p in layer.parameters() if p.grad is not None)
        if not grads[key]>0.:
            raise ValueError(f'No gradient for {key}')
    nn.utils.clip_grad_norm_(modules.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()
    return dict(loss=float(loss.detach()),grads=grads)


def smoke():
    start = perf_counter()
    torch.manual_seed(173)
    x,y,n,rows = sample(173)
    scale = y[:n].abs().amax((0,1)).clamp_min(torch.tensor([.002]*45+[1.e-6]*45))
    state,clean = x[:2],y[:2]/scale
    noise,sigma = torch.randn_like(clean),torch.tensor([.35,.85])
    modules = ports(1536)
    w = weights()
    optimizer = torch.optim.AdamW(modules.parameters(),lr=1.e-4)
    steps = []
    for _ in range(3):
        steps.append(update(w,modules,optimizer,state,clean,noise,sigma))
        print(steps[-1],flush=True)
    noisy,target = flow_batch(clean,noise,sigma)
    with torch.no_grad():
        final = velocity(w,modules,state,noisy,sigma)
        loss = float((final-target).square().mean())
        if not loss<steps[0]['loss']:
            raise RuntimeError('Smoke batch loss did not decrease')
        dest = ROOT/'smoke_ports.pt'
        with dest.open('xb') as f:
            torch.save(dict(modules=modules.state_dict(),scale=scale,header=HEADER),f)
        saved = torch.load(dest,weights_only=True)
        fresh = ports(1536)
        fresh.load_state_dict(saved['modules'])
        again = velocity(w,fresh,state,noisy,sigma)
        torch.testing.assert_close(final,again,atol=0.,rtol=0.)
    return dict(training_only=True,header=HEADER,rows=rows[:2],steps=steps,loss_after=loss,
                trainable=sum(p.numel() for p in modules.parameters()),reload_exact=True,
                seconds=perf_counter()-start)


if __name__=='__main__':
    torch.set_num_threads(1)
    result = smoke()
    with (ROOT/'smoke.json').open('x') as out:
        json.dump(result,out,indent=2,allow_nan=False)
    print(result)
