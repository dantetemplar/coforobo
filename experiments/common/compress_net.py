"""Causal right-arm polishing servo. No environment, clock, force schedule, pose or IK."""
import numpy as np
import torch
from torch import nn

NOMINAL = np.r_[14,17:24,31:45]


def channels(q,tau,touch):
    groups = touch[...,:21].reshape(*touch.shape[:-1],3,7).sum(-1)
    pressure = np.concatenate((groups[...,0,:],groups[...,1,:],touch[...,1,21:].sum(-1,keepdims=True)),axis=-1)
    return np.concatenate([q[...,15:29],q[...,31:45],tau[...,15:29],tau[...,31:45],pressure],axis=-1)


class PressAdjustment(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean',torch.zeros(22+63+63))
        self.register_buffer('scale',torch.ones(22+63+63))
        self.pose = nn.Sequential(nn.Linear(22,48),nn.SiLU(),nn.Linear(48,1))
        self.net = nn.Sequential(nn.Linear(148,160),nn.SiLU(),nn.Linear(160,96),nn.SiLU(),nn.Linear(96,14))

    def forward(self,x):
        z = ((x-self.mean)/self.scale).clamp(-5.,5.)
        modulation = self.pose(z[...,:22])
        return modulation,modulation.sigmoid()*self.net(z).clamp(-4.,4.)*10.


def load_hand(path):
    state = torch.load(path,weights_only=True,map_location='cpu')
    if state.get('layout')=='continuous-refinement-1':
        from experiments.grip.refined_hand import RefinedHand
        return RefinedHand(state)
    if state.get('history_motor'):
        from experiments.grip.history_motor import HistoryMotor
        return HistoryMotor(state)
    return Hand(path)


class Hand:
    def __init__(self,path):
        state = torch.load(path,weights_only=True,map_location='cpu')
        self.encoder = channels
        network = PressAdjustment
        if state.get('taxels',False):
            from experiments.grip.fine_features import FinePress,fine
            self.encoder,network = fine,FinePress
        self.memory = None
        if state.get('tracking'):
            if not state.get('taxels') or state.get('memory_ms') or state.get('mean_press'):
                raise ValueError('Different relative input layout')
            from experiments.grip.relative_press import RelativePress
            network = RelativePress
        if state.get('mean_press'):
            if not state.get('taxels') or state.get('memory_ms'):
                raise ValueError('Different ensemble input layout')
            from experiments.grip.mean_hand import MeanPress
            network = MeanPress
        if state.get('memory_ms'):
            from experiments.grip.tactile_memory import LAGS,MemoryPress,TactileBuffer
            if not state.get('taxels') or tuple(state['memory_ms'])!=LAGS:
                raise ValueError('Different tactile memory layout')
            network = MemoryPress
            self.memory = TactileBuffer()
        self.model = network().eval()
        self.model.load_state_dict(state['model'])
        self.fast = self.slow = None
        self.offset = np.zeros(14)
        self.request = np.zeros(14)
        self.samples = 0

    @torch.no_grad()
    def correct(self,nominal,packet):
        current = self.encoder(packet.q,packet.tau,packet.touch)
        if self.fast is None:
            self.fast,self.slow = current.copy(),current.copy()
        self.fast += .05*(current-self.fast)
        self.slow += .005*(current-self.slow)
        if self.memory is not None:
            self.memory.append(packet.touch)
        if self.samples%10==0:
            features = [nominal[NOMINAL],self.fast,self.slow]
            if self.memory is not None:
                features.append(self.memory.features())
            x = np.concatenate(features).astype('f')
            self.request = self.model(torch.from_numpy(x))[1].numpy().astype(float)
        self.samples += 1
        self.offset += np.clip((self.request-self.offset)/60.,-.14,.14)
        corrected = nominal.copy()
        corrected[31:45] += .001*self.offset
        return corrected
