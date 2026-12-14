"""Deployable field5 residual. No simulator, teacher, critic or episode metadata."""
import numpy as np
import torch
from torch import nn

from coforobo.perception.dino_encoder import digest

PERIOD = 20
AXES = np.array([17,25,29])  # left shoulder pitch, thumb and index flexion
LIMIT = np.array([.0016,.007,.010])
VERSION = 'bare-residual-1'
U = np.arange(1,PERIOD+1,dtype=float)[:,None]/PERIOD
BLEND = U*U*(3.-2.*U)


def readings(packet):
    # SDK order, prior packet only. Use pressures as measured, not contact IDs.
    return np.concatenate((packet.q[15:22],packet.dq[15:22],packet.tau[15:22],
                           packet.q[31:38],packet.tau[31:38],packet.touch[0]))


def features(samples,goal,offset):
    if samples.shape!=(100,68) or goal.shape!=(45,) or offset.shape!=LIMIT.shape:
        raise ValueError('Different policy inputs')
    now = samples[-PERIOD:].mean(0)
    change = now-samples.mean(0)
    pads = now[35:56].reshape(3,7).sum(1)
    shift = change[35:56].reshape(3,7).sum(1)
    x = np.concatenate((goal[17:24],(now[:7]-goal[17:24])*40.,now[7:14]*2.,now[14:21]/6.,
                        (now[21:28]-goal[24:31])*30.,now[28:35]*2.,now[35:]/4.,
                        change[14:21],change[28:35]*10.,change[35:]/2.,
                        (pads-[13.,8.,6.])/3.,shift/2.,offset/LIMIT))
    if not np.isfinite(x).all():
        raise ValueError('Invalid sensor history')
    return x.clip(-5.,5.).astype('f')


INPUTS = 131


class Motor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(INPUTS,48),nn.Tanh(),nn.Linear(48,32),nn.Tanh(),nn.Linear(32,len(AXES)))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,x):
        # Smooth load-dependent features in the last layer. No thresholds or
        # mode transitions. The same mapping is evaluated for every decision.
        pressure = x[...,42:63].reshape(*x.shape[:-1],3,7).sum(-1)
        scale = torch.tanh(pressure).prod(-1,keepdim=True)
        return self.net(x)*scale


def blend(goals,offset,latent,limits,previous):
    if goals.shape!=(PERIOD,45) or not np.isfinite(latent).all() or latent.shape!=LIMIT.shape:
        raise ValueError('Invalid action block')
    # The latent normal is sampled before this fixed, bounded actuator map.
    new = offset+.45*(LIMIT*np.tanh(latent)-offset)
    corrected = goals.copy()
    corrected[:,AXES] += offset+BLEND*(new-offset)
    lo,hi = limits.T
    if (not np.isfinite(corrected).all() or (corrected<lo-1.e-7).any() or (corrected>hi+1.e-7).any()
            or abs(np.diff(corrected,axis=0,prepend=previous[None])).max()>.004):
        raise ValueError('Residual target or slew outside bounds')
    return corrected,new


def load_motor(path,actor,visual):
    state = torch.load(path,weights_only=True,map_location='cpu')
    if (set(state)!={'version','actor','visual','motor','update'} or state['version']!=VERSION or
            state['actor']!=digest(actor) or state['visual']!=digest(visual)):
        raise ValueError('Mismatched or non-deployable checkpoint')
    motor = Motor().eval()
    motor.load_state_dict(state['motor'])
    return motor


class Residual:
    """20 ms decisions with 1 kHz interpolation and up to 100 ms of history."""
    def __init__(self,motor,limits):
        self.motor = motor
        self.limits = limits.copy()
        self.samples = None
        self.offset = np.zeros(len(AXES))

    def append(self,packet):
        value = readings(packet)
        if self.samples is None:
            self.samples = np.tile(value,(100,1))
        self.samples[:-1] = self.samples[1:]
        self.samples[-1] = value

    @torch.no_grad()
    def adjust(self,goals,previous):
        x = features(self.samples,goals[0],self.offset)
        latent = self.motor(torch.from_numpy(x)).numpy().astype(float)
        result,self.offset = blend(goals,self.offset,latent,self.limits,previous)
        return result,x,latent
