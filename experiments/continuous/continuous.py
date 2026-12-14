"""Sensor-only continuous 10 Hz pickup actor. No IK, trajectory files, pose or clock."""
from collections import deque

import numpy as np
import torch
from scipy.interpolate import CubicSpline

from coforobo.perception.dino_encoder import digest
from experiments.transformer.attn_net import ActionTransformer, LAGS, features
from experiments.continuous.stream_sight import DIM, Sight


class Continuous:
    def __init__(self, path, *, gpu=False, blind=False):
        torch.set_num_threads(1)
        state = torch.load(path, map_location='cpu', weights_only=True)
        sight = path.parent.parent/'sight.npz'
        if digest(sight) != state['sight']:
            raise ValueError('Different stereo readout')
        self.sight = Sight(sight, gpu=gpu) if not blind else None
        self.net = ActionTransformer().eval()
        self.net.load_state_dict(state['net'])
        self.weight, self.bias = state['weight'], state['bias']
        self.start = state['start'].numpy().astype(float)
        self.last = self.start.copy()
        self.history = deque(maxlen=max(LAGS)+1)
        self.visual = np.zeros(DIM)
        self.mass = 0.
        self.bounded = state.get('bounded', False)
        self.chart = {k: v.numpy() for k, v in state.get('chart', {}).items()}
        self.offset = 0
        self.pending = deque()
        self.increment = np.zeros(14)
        self.records = []

    @torch.no_grad()
    def act(self, rgb, packet, previous_touch):
        sample = features(packet.q[None], packet.dq[None], packet.tau[None], packet.imu[None],
                          previous_touch[None], self.last[None], self.visual[None, :6])[0]
        self.history.append(sample)
        x = np.stack([self.history[max(-len(self.history), -1-lag)] for lag in LAGS])
        latent, logit = self.net(torch.from_numpy(x[None]))
        if not torch.isfinite(latent).all() or not torch.isfinite(logit).all():
            raise ValueError('Invalid policy state')
        current = self.sight.read(rgb) if self.sight else np.zeros(DIM)
        confidence = float(logit.sigmoid().item())
        # Smooth learned weighting: keep accepting new stereo while the wrist
        # does not obscure the working area. No clock or hard lock.
        self.mass = .8*self.mass+confidence
        gain = confidence/max(self.mass, 1. if self.bounded else 1.e-8)
        change = gain*(current-self.visual)
        if self.records:
            self.pending.append((0, change))
        self.visual += change
        if self.offset == 0:
            knots = torch.addmv(self.bias, self.weight.T, latent[0].tanh()).numpy().reshape(DIM+1, -1, 14)
            self.spline = CubicSpline(np.arange(knots.shape[1])*10, knots.astype(float), axis=1)
        t = np.arange(100)
        weights = np.tile(np.r_[1., self.visual], (100, 1))
        for age, delta in self.pending:
            u = np.minimum(1., (age+t)/500.)[:, None]
            weights[:, 1:] -= (1.-u*u*(3.-2.*u))*delta
        self.pending = deque((age+100, delta) for age, delta in self.pending if age+100 < 500)
        if self.chart:
            from experiments.transformer.motor_chart import denoise
            weights[:, 1:] = denoise(weights[:, 1:], self.chart)
        goal = np.tile(self.start, (100, 1))
        goal[:, 17:31] += np.einsum('td,dtj->tj', weights, self.spline(t+self.offset))
        if self.offset == 0:
            shift = self.last[17:31]+self.increment-goal[0, 17:31]
            if np.max(abs(shift)) > .01:
                raise ValueError('Discontinuous Transformer readout')
            u = t[:, None]/99.
            goal[:, 17:31] += (1.-u*u*(3-2*u))*shift
        self.offset = (self.offset+100) % 300  # position in the current spline only
        if not np.isfinite(goal).all() or np.max(abs(np.diff(goal, axis=0, prepend=self.last[None]))) > .004:
            raise ValueError('Invalid angular target')
        self.increment = goal[-1, 17:31]-goal[-2, 17:31]
        self.last = goal[-1].copy()
        self.records.append((current.copy(), self.visual.copy(), confidence, gain))
        return goal
