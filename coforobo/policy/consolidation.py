"""Online, bounded, ordered history. No episode clock or future observations."""
from __future__ import annotations

import torch

from coforobo.policy.visual_student import MEMORY

ARCHIVE = 24
SLOTS = ARCHIVE+MEMORY
MOTORS = 8
CONTEXT = SLOTS*MOTORS
# Current 2 x 6x8, recent 7 x 2 x 2x4, archived 24 x 2 x 1x1.
IMAGE_COUNTS = (2,)*ARCHIVE+(16,)*(MEMORY-1)+(96,)


def current_grid(x):
    """Average non-overlapping 2x2 patches separately in RGB and depth."""
    return x.unflatten(-2,(2,6,2,8,2)).mean((-4,-2)).flatten(-4,-2)


def recent_grid(x):
    """6x8 to 2x4. Applied to token embeddings or already projected K/V."""
    return x.unflatten(-2,(2,2,3,4,2)).mean((-4,-2)).flatten(-4,-2)


def archive_grid(x):
    return x.unflatten(-2,(2,8)).mean(-2)


def collect(weights,x):
    """Apply the same ordered time summaries to all tokens of a modality."""
    b,t,n,d = x.shape
    return torch.bmm(weights.flatten(1,2).to(x.dtype),x.flatten(2)).reshape(b*t,-1,n,d)


def signature(sensors):
    """Last delivered joint angles and loads. Bound force outliers; no scene state."""
    packet = sensors[..., -266:-45].float()
    return torch.cat([packet[..., :45],.1*torch.tanh(packet[...,155:]/10.)],dim=-1)


def merge(values, index, fraction):
    """Remove a different adjacent pair per lane, preserving chronological order."""
    batch = torch.arange(len(values),device=values.device)
    slots = torch.arange(values.size(1)-1,device=values.device)[None,:]
    src = slots+(slots>index[:,None]).long()
    result = values[batch[:,None],src]
    shape = (len(values),)+(1,)*(values.ndim-2)
    result[batch,index] = torch.lerp(values[batch,index],values[batch,index+1],
                                     fraction.to(values.dtype).reshape(shape))
    return result


class Consolidator:
    """Keep eight separate observations. Older entries represent contiguous runs."""
    counts: torch.Tensor | None
    keys: torch.Tensor | None

    def __init__(self):
        self.counts = None
        self.keys = None

    def push(self,key):
        if key.ndim!=2:
            raise ValueError('Expected one key per lane')
        one = key.new_ones((len(key),1),dtype=torch.long)
        if self.keys is None:
            self.keys = key[:,None].clone()
            self.counts = one
            return None
        assert self.counts is not None
        if self.keys[:,0].shape!=key.shape:
            raise ValueError('Reset the history before changing lanes')
        if self.keys.size(1)<SLOTS:
            self.keys = torch.cat([self.keys,key[:,None]],1)
            self.counts = torch.cat([self.counts,one],1)
            return None
        # The oldest recent observation has just aged into the archive. Of
        # those entries, combine the neighbors with the smallest increase
        # in squared reconstruction error (adjacent Ward cost).
        n = self.counts[:,:ARCHIVE+1].float()
        left,right = n[:,:-1],n[:,1:]
        distance = self.keys[:,:ARCHIVE+1].diff(dim=1).square().sum(-1)
        index = (distance*left*right/(left+right)).argmin(1)
        batch = torch.arange(len(key),device=key.device)
        fraction = (right/(left+right))[batch,index]
        self.keys = torch.cat([merge(self.keys,index,fraction),key[:,None]],1)
        self.counts[batch,index] += self.counts[batch,index+1]
        positions = torch.arange(SLOTS-1,device=key.device)[None,:]
        src = positions+(positions>index[:,None]).long()
        self.counts = torch.cat([self.counts.gather(1,src),one],1)
        return index,fraction


@torch.no_grad()
def history_weights(sensors):
    """[episodes, decisions, past slots, observations], left-pad with the first frame.

    Compute once per training set. Values are fixed before encoding or augmentation.
    Only the trainer needs this matrix; inference stores bounded K/V summaries.
    """
    keys = signature(sensors)
    t = keys.size(1)
    bank = Consolidator()
    rows = []
    for key in keys.unbind(1):
        bank.push(key)
        counts = bank.counts
        assert counts is not None
        rows.append(torch.nn.functional.pad(counts[:,:-1],(SLOTS-counts.size(1),0)))
    sizes = torch.stack(rows,dim=1)
    end = sizes.cumsum(-1)[...,None]
    pos = torch.arange(t,device=keys.device)
    mask = (pos<end)&(pos>=end-sizes[...,None])
    return (mask | ((sizes==0)[...,None] & (pos==0))).float()/sizes.clamp_min(1)[...,None]
