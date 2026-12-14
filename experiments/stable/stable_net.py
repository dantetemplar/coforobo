"""Observation-conditioned angular policy. No simulator or teacher imports."""
from itertools import combinations_with_replacement

import numpy as np
import torch
from torch import nn

LAGS = (42,36,30,27,24,21,18,15,12,9,6,3,2,1,0)
WIDTH = 221+21
LATENT = 256
STRIDE = 3  # interpolate 300 ms between motor queries, stereo every 100 ms
KNOTS = STRIDE*10+1
ARMS = np.r_[15:22,31:38,22:29]


def components(latent, degree):
    z = np.asarray(latent, float)
    if z.ndim != 2 or z.shape[1] != 7 or not np.isfinite(z).all() or not 1 <= degree <= 6:
        raise ValueError('Unexpected motor factors or degree')
    parts = [np.ones(len(z))]
    for group in (range(3), range(3,5)):
        for order in range(1,degree+1):
            parts.extend(z[:, selection].prod(1) for selection in combinations_with_replacement(group, order))
    return np.stack(parts,axis=1)


class Reliability(nn.Module):
    """Estimate precision from robot configuration and consistency of sensory readings."""
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(28,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))

    def forward(self, pose, error):
        return self.layers(torch.cat([pose,error.abs().clamp(max=4.)],-1)).squeeze(-1)


class Machine(nn.Module):
    """Learn continuous appearance features, never read simulator lamp/dose state."""
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(6,16,3,padding=1),nn.SiLU(),nn.MaxPool2d(2),
                                  nn.Conv2d(16,16,3,padding=1),nn.SiLU(),nn.MaxPool2d(2),
                                  nn.Conv2d(16,8,3,padding=1),nn.AdaptiveMaxPool2d(1),nn.Flatten())
        self.out = nn.Sequential(nn.Linear(8,8),nn.Tanh())

    def forward(self, image):
        x = image.permute(0,1,4,2,3).reshape(-1,6,32,32).float()/255.
        return self.out(self.conv(x))


class Field(nn.Module):
    def __init__(self, *, sight=False):
        super().__init__()
        self.register_buffer('mean',torch.zeros(WIDTH))
        self.register_buffer('std',torch.ones(WIDTH))
        self.embed = nn.Linear(WIDTH,96)
        self.motor = nn.Linear(42,96)
        self.view = nn.Linear(8,96,bias=False) if sight else None
        self.lags = nn.Parameter(torch.randn(1,len(LAGS),96)*.13)
        layer = nn.TransformerEncoderLayer(96,4,192,batch_first=True,norm_first=True,
                                           activation='gelu',dropout=0.)
        self.attend = nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.regress = nn.Sequential(nn.LayerNorm(96),nn.Flatten(),nn.Linear(96*len(LAGS),LATENT))

    @torch.no_grad()
    def calibrate(self,x):
        self.mean.copy_(x.mean(0))
        low = x.new_full((WIDTH,),.04)
        low[45:90] = .25
        low[90:135] = 1.
        low[135:155] = .2
        low[155:221] = .4
        low[:221] *= 3.
        self.std.copy_(x.std(0).maximum(low))

    def forward(self,x,vision=None):
        z = ((x-self.mean)/self.std).clamp(-5,5)
        change = torch.diff(x[:,:,221:],dim=1,prepend=x[:,:1,221:])
        motion = torch.cat((z[:,:,221:],(change*10).clamp(-3.,3.)),dim=2)
        encoded = self.embed(z)+self.motor(motion)+self.lags
        if self.view is not None:
            encoded = encoded+self.view(vision)[:,None,:]
        return self.regress(self.attend(encoded))
