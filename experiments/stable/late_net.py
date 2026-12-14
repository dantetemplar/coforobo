"""Extended field: bimanual action and context dimensions, without an actor switch."""
from itertools import combinations_with_replacement

import numpy as np
import torch
from torch import nn

from experiments.stable.stable_net import Field, ARMS, components

# Actuator order differs from PR packet order for the right index and middle fingers.
BOTH = np.r_[ARMS,38,39,40,43,44,41,42]
FULL = np.r_[14,BOTH]
JOINTS = np.r_[14,17:45]


def context(latent,degree):
    z = np.asarray(latent,float)
    early = components(z,degree)
    fine = [z[:,ids].prod(1) for order in range(1,4)
            for ids in combinations_with_replacement((5,6),order)]
    return np.column_stack([early,*fine])


class BothHands(Field):
    def __init__(self, *, sight=True, trunk=False):
        super().__init__(sight=sight)
        n = len(FULL if trunk else BOTH)
        self.mean = torch.zeros(221+n)
        self.std = torch.ones(221+n)
        self.embed = nn.Linear(221+n,96)
        self.motor = nn.Linear(2*n,96)

    @torch.no_grad()
    def calibrate(self,x):
        self.mean.copy_(x.mean(0))
        low = torch.full_like(self.mean,.04)
        low[45:90] = .25
        low[90:135] = 1.
        low[135:155] = .2
        low[155:221] = .4
        low[:221] *= 3.
        self.std.copy_(x.std(0).maximum(low))
