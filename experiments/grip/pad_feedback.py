"""Continuous middle/index proximal motor feedback from H2 sensor history."""
import numpy as np
import torch
from torch import nn

AXES = np.array([41,43])  # actuator order: middle_0, index_0
NOMINAL = np.r_[31:38,39,41:45]
RATES = (.04,.004)
WIDTH = 12+7+7+4
SLEW = .00014
SMOOTH = 20.


def channels(base,q,tau,touch):
    # SDK right arm is 22:29, NOT actuator order. Only delayed sensor packets.
    pads = touch[...,1,:]
    loads = np.stack([pads[...,i:j].sum(-1) for i,j in ((0,7),(7,14),(14,21),(21,33))],axis=-1)
    return np.concatenate([base[...,NOMINAL],q[...,22:29],tau[...,22:29],loads],axis=-1)


class PadNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean',torch.zeros(2*WIDTH))
        self.register_buffer('scale',torch.ones(2*WIDTH))
        self.net = nn.Sequential(nn.Linear(2*WIDTH,48),nn.Tanh(),nn.Linear(48,24),nn.Tanh(),nn.Linear(24,4))

    def forward(self,x):
        z = ((x-self.mean)/self.scale).clamp(-5.,5.)
        # Learned positive and negative drive for each motor. No stage choice.
        hi,lo = self.net(z).relu().chunk(2,dim=-1)
        return (hi-lo).clamp(-4.,4.)*.01


class PadFeedback:
    def __init__(self,path):
        self.net = PadNet().eval()
        self.net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
        self.filtered = None
        self.offset = np.zeros(2)

    @torch.no_grad()
    def step(self,base,packet):
        v = channels(base,packet.q,packet.tau,packet.touch)
        if self.filtered is None:
            self.filtered = np.stack([v,v])
        for band,alpha in zip(self.filtered,RATES,strict=True):
            band += alpha*(v-band)
        x = torch.from_numpy(self.filtered.ravel().astype('f'))
        request = self.net(x).numpy()
        self.offset += np.clip((request-self.offset)/SMOOTH,-SLEW,SLEW)
        return self.offset.copy()
