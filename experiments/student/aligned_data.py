"""Causal view of 1 kHz action chunks from an audited episode or a verified BC handoff."""
from __future__ import annotations

import torch

from coforobo.policy.visual_student import MEMORY

HORIZON = 300


def example(item, index: int | None = None):
    """Return only observations available at delivery. Timing is used for indexing, not as input."""
    common = {'vision','sensors','desired','trim'}
    if index is None:
        if set(item)!=common:
            raise ValueError('Expected a single correction')
        x={k:item[k] for k in ('vision','sensors')}
        t=0
    else:
        if set(item)!=common|{'ticks'} or not 0<=index<len(item['ticks']):
            raise ValueError('Invalid BC decision or unsafe archive')
        history=torch.arange(index-MEMORY+1,index+1).clamp_min(0)
        x={k:item[k][history] for k in ('vision','sensors')}
        t=int(item['ticks'][index])
        if not 0<t<len(item['desired']) or not torch.equal(item['desired'][t-1],x['sensors'][-1,-45:]):
            raise ValueError('Misaligned previous action')
    if (x['vision'].shape!=(MEMORY,20,817) or x['sensors'].shape!=(MEMORY,2255)
            or item['desired'].shape!=item['trim'].shape or item['desired'].shape[1:]!=(45,)):
        raise ValueError('Unexpected student schema')
    future=t+torch.arange(HORIZON)
    valid=future<len(item['desired'])
    idx=future.clamp_max(len(item['desired'])-1)
    y=dict(delta=item['desired'][idx]-x['sensors'][-1,-45:],trim=item['trim'][idx],valid=valid)
    return x,y
