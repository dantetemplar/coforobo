"""Continuous seven-angle support policy distilled from physical corrective branches."""
import numpy as np
import torch
from torch import nn

from experiments.bare.heel_net import channels


class Adjust(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean',torch.zeros(39))
        self.register_buffer('scale',torch.ones(39))
        self.modulate = nn.Sequential(nn.Linear(8,32),nn.SiLU(),nn.Linear(32,1))
        self.feedback = nn.Sequential(nn.Linear(39,80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,7))

    def forward(self,x):
        z = ((x-self.mean)/self.scale).clamp(-5,5)
        context = self.modulate(z[...,:8])
        return context,context.sigmoid()*self.feedback(z).clamp(-3,3)*7.


class Support:
    def __init__(self,path):
        state = torch.load(path,weights_only=True,map_location='cpu')
        self.net = Adjust().eval()
        self.net.load_state_dict(state['model'])
        self.offset = np.zeros(7)
        self.request = np.zeros(7)
        self.filtered = None
        self.samples = 0

    @torch.no_grad()
    def correct(self,nominal,packet):
        x = channels(packet.q,packet.tau,packet.touch[0])
        if self.filtered is None:
            self.filtered = x.copy()
        self.filtered += .025*(x-self.filtered)
        if self.samples%10==0:
            z = np.r_[nominal[14],nominal[17:24],self.filtered].astype('f')
            self.request = self.net(torch.from_numpy(z))[1].numpy().astype(float)
        self.samples += 1
        self.offset += np.clip((self.request-self.offset)/85.,-.05,.05)
        result = nominal.copy()
        result[17:24] += self.offset*.001
        return result
