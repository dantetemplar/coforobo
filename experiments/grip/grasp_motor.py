"""Continuous angular feedback from hand telemetry and bare-robot wrist frames.

The angular readout consumes a relative wrist displacement and products of
wrist rotations with filtered sensor channels. No object pose, inverse
kinematics, goal lookup, phase input, or simulator reference at inference.
"""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from coforobo.perception.dino_encoder import digest
from experiments.common.compress_net import Hand,NOMINAL
from experiments.grip.pair_feedback import Arms


def channels(q,tau,touch):
    return np.concatenate([q[...,31:].reshape(*q.shape[:-1],2,7),
                           tau[...,31:].reshape(*q.shape[:-1],2,7),touch],axis=-1)


def dynamics(q,dq,tau,touch):
    pairs = [v[...,15:29].reshape(*q.shape[:-1],2,7) for v in (q,dq,tau)]
    return np.concatenate([channels(q,tau,touch),*pairs],axis=-1)


class Confidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean',torch.zeros(116))
        self.register_buffer('scale',torch.ones(116))
        self.net = nn.Sequential(nn.Linear(116,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))

    def forward(self,x):
        return self.net(((x-self.mean)/self.scale).clamp(-5.,5.)).squeeze(-1)


def angular(points,frames,readings,mean,scale,translation,products):
    z = ((readings-mean)/scale).clip(-5.,5.)
    z = np.concatenate((z,np.ones((*z.shape[:-1],1))),axis=-1)
    terms = (frames[...,None]*z[...,None,None,:]).reshape(*z.shape[:-2],-1)
    return (points[...,1,:]-points[...,0,:]) @ translation+terms @ products


class GraspMotor:
    def __init__(self,state):
        base = Path(state['base'])
        if digest(base)!=state['base_hash']:
            raise ValueError('Different frozen hand network')
        self.base = Hand(base)
        self.arms = Arms()
        self.confidence = Confidence().eval()
        self.confidence.load_state_dict(state['confidence'])
        self.params = [state[k].numpy() for k in ('mean','scale','translation','products')]
        self.dynamic = bool(state.get('dynamic',False))
        self.gain = float(state['gain'])
        self.ring = None
        self.head = 0
        self.correction = np.zeros(7)
        self.change = np.zeros(7)
        self.output = np.zeros(7)

    @property
    def samples(self):
        return self.base.samples

    @samples.setter
    def samples(self,value):
        self.base.samples = value

    @torch.no_grad()
    def correct(self,nominal,packet):
        out = self.base.correct(nominal,packet)
        if self.dynamic:
            sample = dynamics(packet.q,packet.dq,packet.tau,packet.touch)
        else:
            sample = channels(packet.q,packet.tau,packet.touch)
        if self.ring is None:
            self.ring = np.tile(sample,(50,1,1))
        self.ring[self.head] = sample
        self.head = (self.head+1)%50
        if self.samples%10==1:
            observed = self.ring.mean(0)
            delta = angular(*self.arms.forward(packet.q),observed,*self.params)
            inputs = torch.from_numpy(np.concatenate([nominal[NOMINAL],observed[:,:47].ravel()]).astype('f'))
            confidence = float(self.confidence(inputs).sigmoid())
            base = self.base.model
            current = ((inputs[:22]-base.mean[:22])/base.scale[:22]).clamp(-5,5)
            active = float(base.pose(current).sigmoid().item())
            # Leaky integration with continuous learned confidence. The
            # actuator clamp remains shared with the ordinary hand readout.
            self.change = self.gain*.1*active*confidence*delta.clip(-12.,12.)
            self.change -= (.0005+.035*(1.-active))*self.correction
        self.correction = (self.correction+self.change.clip(-.08,.08)).clip(-12.,12.)
        request = (self.base.offset[:7]+self.correction).clip(-40.,40.)
        self.output += (request-self.output).clip(-.14,.14)
        out[31:38] = nominal[31:38]+.001*self.output
        return out
