"""Continuous prehension refinement: raw prior H2 packet and nominal only."""
import numpy as np
import torch
from torch import nn

from experiments.grip.pad_feedback import RATES,WIDTH,channels

SLEW = .00003
SMOOTH = 25.


class PalmNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean',torch.zeros(2*WIDTH))
        self.register_buffer('scale',torch.ones(2*WIDTH))
        self.modulate = nn.Sequential(nn.Linear(2*WIDTH,48),nn.Tanh(),nn.Linear(48,24),nn.Tanh(),nn.Linear(24,1))
        self.angles = nn.Sequential(nn.Linear(2*WIDTH,32),nn.Tanh(),nn.Linear(32,7))

    def forward(self,x):
        z = ((x-self.mean)/self.scale).clamp(-5.,5.)
        response = self.modulate(z)
        return response,(self.angles(z)*response.relu()).clamp(-3.,3.)


class PalmFeedback:
    def __init__(self,path):
        self.net = PalmNet().eval()
        self.net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
        self.filtered = None
        self.offset = np.zeros(7)

    @torch.no_grad()
    def step(self,base,packet):
        value = channels(base,packet.q,packet.tau,packet.touch)
        if self.filtered is None:
            self.filtered = np.stack([value,value])
        for band,alpha in zip(self.filtered,RATES,strict=True):
            band += alpha*(value-band)
        x = torch.from_numpy(self.filtered.ravel().astype('f'))
        request = self.net(x)[1].numpy().astype(float)*.001
        self.offset += np.clip((request-self.offset)/SMOOTH,-SLEW,SLEW)
        return self.offset.copy()
