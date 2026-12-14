"""Continuous wrist-load adaptation from past packets. No contact or phase query."""
import numpy as np
import torch
from torch import nn


def channels(q,tau,touch):
    pads = touch[...,:21].reshape(*touch.shape[:-1],3,7).sum(-1)
    return np.concatenate([q[...,15:22],tau[...,15:22],q[...,31:38],tau[...,31:38],pads],axis=-1)


class Wrist(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean',torch.zeros(38))
        self.register_buffer('scale',torch.ones(38))
        self.motor = nn.Sequential(nn.Linear(7,32),nn.SiLU(),nn.Linear(32,1))
        self.feedback = nn.Sequential(nn.Linear(32,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))

    def forward(self,obs):
        x = ((obs[...,:38]-self.mean)/self.scale).clamp(-5,5)
        context = self.motor(x[...,:7])
        state = torch.cat((x[...,7:],obs[...,38:]/10.),dim=-1)
        # Smooth learned modulation; no threshold or transition event.
        action = obs[...,38:]+self.feedback(state)*8.
        return context,context.sigmoid()*action.clamp(-3.5,21.)


class Servo:
    def __init__(self,path):
        state = torch.load(path,weights_only=True,map_location='cpu')
        self.model = Wrist().eval()
        self.model.load_state_dict(state['model'])
        self.direction = state['direction'].numpy()
        self.offset = 0.
        self.request = 0.
        self.filtered = None
        self.samples = 0
        self.log = []

    @torch.no_grad()
    def correct(self,nominal,packet):
        sample = channels(packet.q,packet.tau,packet.touch[0])
        if self.filtered is None:
            self.filtered = sample.copy()
        self.filtered += .06*(sample-self.filtered)
        if self.samples%10==0:
            x = np.r_[nominal[17:24],self.filtered,self.offset].astype('f')
            _,value = self.model(torch.from_numpy(x))
            self.request = float(value.item())
        self.samples += 1
        self.offset += np.clip((self.request-self.offset)/180.,-.05,.05)
        result = nominal.copy()
        result[17:24] += .001*self.direction*self.offset
        self.log.append((self.offset,self.request))
        return result
