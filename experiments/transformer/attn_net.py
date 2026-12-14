"""One observation transformer, with a factorized joint-space decoder and a sustain logit."""
import numpy as np
import torch
from torch import nn

LAGS = (30, 25, 20, 16, 12, 9, 6, 4, 3, 2, 1, 0)
# q, dq, torque (SDK order), pelvis + chest IMU, both tactile arrays,
# last commanded joint angles, previous visual embedding, finger tracking error.
WIDTH = 3*45+20+66+45+6+7
HIDDEN = 128
HORIZON = 600
KNOT = 10
KNOTS = HORIZON//KNOT+1


def features(q, dq, torque, imu, touch, previous, vision):
    n = len(q)
    x = np.concatenate([q, dq, torque, imu.reshape(n, 20), touch.reshape(n, 66), previous, vision,
                        q[:, 31:38]-previous[:, 24:31]], axis=1)
    if x.shape != (n, WIDTH) or not np.isfinite(x).all():
        raise ValueError('Bad observation')
    return x.astype(np.float32)


class ActionTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean', torch.zeros(WIDTH))
        self.register_buffer('scale', torch.ones(WIDTH))
        self.embed = nn.Linear(WIDTH, 96)
        self.pose = nn.Linear(45, 96)
        self.lags = nn.Parameter(torch.randn(1, len(LAGS), 96)*.2)
        layer = nn.TransformerEncoderLayer(96, 4, 192, batch_first=True, norm_first=True,
                                           activation='gelu', dropout=0.)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(96)
        self.compress = nn.Linear(96*len(LAGS), HIDDEN)
        self.sustain = nn.Sequential(nn.Linear(96+47, 48), nn.SiLU(), nn.Linear(48, 1))

    def forward(self, history):
        # Every token is in the causal past, with learned relative lags only.
        z = ((history-self.mean)/self.scale).clamp(-4., 4.)
        targets = z[:, :, 221:266]
        x = self.embed(z) + self.pose(targets) + self.lags
        memory = self.norm(self.encoder(x))
        hand = torch.cat((targets[:, -1, 24:31], z[:, -1, -7:], z[:, -1, 155:188]), 1)
        hold = self.sustain(torch.cat([memory[:, -1], hand], 1))[:, 0]
        return self.compress(memory.flatten(1)), hold

    @torch.no_grad()
    def calibrate(self, training):
        self.mean.copy_(training.mean(0))
        minimum = training.new_full((WIDTH,), .03)
        minimum[45:90] = .2
        minimum[90:135] = .5
        minimum[155:221] = .25
        minimum[-7:] = .005
        self.scale.copy_(training.std(0).maximum(minimum))
