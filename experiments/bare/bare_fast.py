"""5 ms residual inference; sensor buffers and angular limits shared with PPO1."""
import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.bare.bare_residual import AXES,LIMIT,Motor,Residual,features

PERIOD = 5
VERSION = 'bare-fast-1'
U = np.arange(1,PERIOD+1)[:,None]/PERIOD
RAMP = U*U*(3.-2.*U)
MAX_CHANGE = np.array([.00040,.00090,.00120])


def observe(samples,goal,offset):
    x = features(samples,goal,offset)
    # Newest 5 ms relative to the preceding 20 ms of skin and torque,
    # retaining the 100 ms baseline for the remaining features.
    recent = samples[-PERIOD:].mean(0)-samples[-25:-PERIOD].mean(0)
    x[75:82] = recent[14:21].clip(-5.,5.)
    x[82:89] = (recent[28:35]*10).clip(-5.,5.)
    x[89:122] = recent[35:].clip(-5.,5.)
    x[125:128] = recent[35:56].reshape(3,7).sum(1).clip(-5.,5.)
    return x


def interpolate(goals,offset,latent,limits,previous):
    if goals.shape!=(PERIOD,45) or latent.shape!=LIMIT.shape or not np.isfinite(latent).all():
        raise ValueError('Different fast command layout')
    step = (.38*(LIMIT*np.tanh(latent)-offset)).clip(-MAX_CHANGE,MAX_CHANGE)
    new = offset+step
    corrected = goals.copy()
    corrected[:,AXES] += offset+RAMP*step
    lo,hi = limits.T
    if (not np.isfinite(corrected).all() or (corrected<lo-1.e-7).any() or (corrected>hi+1.e-7).any()
            or abs(np.diff(corrected,axis=0,prepend=previous[None])).max()>.004):
        raise ValueError('Fast residual outside actuator limits')
    return corrected,new


class Fast(Residual):
    @torch.no_grad()
    def adjust(self,goals,previous):
        x = observe(self.samples,goals[0],self.offset)
        latent = self.motor(torch.from_numpy(x)).numpy().astype(float)
        result,self.offset = interpolate(goals,self.offset,latent,self.limits,previous)
        return result,x,latent


def load_fast(path,actor,visual):
    state = torch.load(path,weights_only=True,map_location='cpu')
    if (set(state)!={'version','actor','visual','motor','update'} or state['version']!=VERSION or
            state['actor']!=digest(actor) or state['visual']!=digest(visual)):
        raise ValueError('Unexpected fast checkpoint')
    net = Motor().eval()
    net.load_state_dict(state['motor'])
    return net
