"""Angular feedback using two sensed wrist frames and five causal sensor averages."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from coforobo.perception.dino_encoder import digest
from experiments.common.compress_net import Hand,NOMINAL
from experiments.grip.grasp_motor import angular,dynamics
from experiments.grip.pair_feedback import Arms

LAGS = (0,150,650,1600,2600)


class Bands:
    def __init__(self):
        self.ring = None
        self.head = 0
        self.lookback = np.array(LAGS)[:,None]+np.arange(1,51)

    def append(self,value):
        if self.ring is None:
            self.ring = np.tile(value,(max(LAGS)+50,1,1))
        self.ring[self.head] = value
        self.head = (self.head+1)%len(self.ring)

    def read(self):
        return self.ring[(self.head-self.lookback)%len(self.ring)].mean(1)


class Trust(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(136,32),nn.Tanh(),nn.Linear(32,1),nn.Sigmoid())

    def forward(self,history):
        return self.net(history[...,0,:,:].flatten(-2)).squeeze(-1)


class HistoryMotor:
    """One smooth proportional correction, not an accumulated position error."""
    def __init__(self,state):
        path = Path(state['base'])
        if digest(path)!=state['base_hash'] or tuple(state['lags'])!=LAGS:
            raise ValueError('Different base weights or history')
        self.base = Hand(path)
        self.arms = Arms()
        self.history = Bands()
        self.trust = Trust().eval()
        self.trust.load_state_dict(state['trust'])
        self.params = [state[k].numpy() for k in ('mean','scale','translation','products')]
        self.request = np.zeros(7)
        self.correction = np.zeros(7)
        self.output = np.zeros(7)
        self.gain = float(state['gain'])

    @property
    def samples(self):
        return self.base.samples

    @samples.setter
    def samples(self,value):
        self.base.samples = value

    @torch.no_grad()
    def correct(self,nominal,packet):
        out = self.base.correct(nominal,packet)
        self.history.append(dynamics(packet.q,packet.dq,packet.tau,packet.touch))
        if self.samples%10==1:
            observed = self.history.read().transpose(1,0,2).reshape(2,-1)
            delta = angular(*self.arms.forward(packet.q),observed,*self.params)
            mean,scale = self.params[:2]
            z = ((observed-mean)/scale).reshape(2,len(LAGS),68).transpose(1,0,2)
            trust = float(self.trust(torch.from_numpy(z.clip(-5.,5.).astype('f'))))
            model = self.base.model
            base = torch.from_numpy(nominal[NOMINAL].astype('f'))
            context = ((base-model.mean[:22])/model.scale[:22]).clamp(-5,5)
            active = float(model.pose(context).sigmoid().item())
            self.request = self.gain*active*trust*delta.clip(-10.,10.)
        self.correction += ((self.request-self.correction)/55.).clip(-.08,.08)
        target = (self.base.offset[:7]+self.correction).clip(-40.,40.)
        self.output += (target-self.output).clip(-.14,.14)
        out[31:38] = nominal[31:38]+.001*self.output
        return out
