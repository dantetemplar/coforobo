"""Feedback field for the H2. Only observations and issued motor goals enter act()."""
from collections import deque

import numpy as np
import torch
from scipy.interpolate import CubicSpline

from coforobo.perception.dino_encoder import digest
from experiments.stable.stable_net import ARMS, Field, LAGS, STRIDE, KNOTS, Machine, Reliability, components
from experiments.stable.stable_sight import Stereo, crop


class Actor:
    def __init__(self, path, visual, limits, *, gpu=False):
        torch.set_num_threads(1)
        state = torch.load(path, map_location='cpu',weights_only=True)
        if state['visual'] != digest(visual):
            raise ValueError('Different stereo model')
        self.eyes = Stereo(visual,gpu=gpu)
        self.machine = None
        if 'machine' in state:
            self.machine = Machine().eval()
            self.machine.load_state_dict(state['machine'])
        self.axes = int(state.get('axes',21))
        network, self.expand = Field, components
        self.joints = slice(17,17+self.axes)
        if self.axes in (28,29):
            from functools import partial
            from experiments.stable.late_net import BothHands, context, JOINTS
            network,self.expand = partial(BothHands,trunk=self.axes==29),context
            if self.axes==29:
                self.joints = JOINTS
        elif self.axes!=21:
            raise ValueError('Unknown policy layout')
        self.net = network(sight=self.machine is not None).eval()
        self.net.load_state_dict(state['net'])
        self.reliability = Reliability().eval()
        self.reliability.load_state_dict(state['confidence'])
        self.degree = state['degree']
        self.whiten = state['whiten'].numpy()
        self.weight = state['weight']
        self.bias = state['bias']
        self.history = deque(maxlen=max(LAGS)+1)
        self.limits = limits.copy()
        self.estimate = None
        self.mass = 0.
        self.buffer = deque()
        self.increment = np.zeros(self.axes)
        self.diagnostics = []

    @torch.no_grad()
    def act(self, obs):
        last = obs['previous']
        packets = obs['sensors']
        measured = packets[-1]
        if last.shape != (45,) or packets.shape != (10,221) or not np.isfinite(packets).all():
            raise ValueError('Bad observation')
        raw = self.eyes.read(obs['rgb'])
        error = raw-self.estimate if self.estimate is not None else np.zeros_like(raw)
        prec = self.reliability(torch.as_tensor(measured[ARMS]),torch.as_tensor(error,dtype=torch.float32))
        precision = float(prec.sigmoid())
        self.mass = .95*self.mass+precision
        gain = precision/max(self.mass,1.e-9)
        if self.estimate is None:
            self.estimate = raw.astype(float)
        else:
            self.estimate += gain*error
        self.history.append(np.concatenate([measured,last[self.joints]]).astype('f'))
        diag = dict(raw=raw,estimate=self.estimate.copy(),precision=precision,gain=gain,shift=0.,min_activation=1.)
        self.diagnostics.append(diag)
        if not self.buffer:
            x = np.stack([self.history[max(-len(self.history),-1-lag)] for lag in LAGS])
            vision = None
            if self.machine is not None:
                region = crop(obs['rgb'])[:,32:64,:32]
                vision = self.machine(torch.from_numpy(region[None]))
            code = self.net(torch.from_numpy(x[None]),vision)[0].tanh()
            diag['min_activation'] = float(code.abs().min())
            coefficients = torch.addmv(self.bias,self.weight.T,code).numpy().reshape(len(self.whiten),-1)
            visual = self.expand(self.estimate[None],self.degree) @ self.whiten
            knots = (visual @ coefficients).reshape(KNOTS,self.axes)
            curve = CubicSpline(np.arange(KNOTS)*10.,knots)(np.arange(STRIDE*100))
            # Refuse large jumps; make the fresh solution continuous with the
            # last delivered target, including the actual incoming slew.
            correction = last[self.joints]+self.increment-curve[0]
            diag['shift'] = float(abs(correction).max())
            if not np.isfinite(curve).all() or diag['shift'] > .025:
                raise ValueError('Discontinuous field output')
            u = np.linspace(0.,1.,100)[:,None]
            curve[:100] += correction*(1.-u*u*(3.-2.*u))
            self.buffer.extend(np.split(curve,STRIDE))
        goals = np.broadcast_to(last,(100,45)).astype(float).copy()
        goals[:,self.joints] = self.buffer.popleft()
        goals = np.clip(goals,*self.limits.T)
        self.increment = goals[-1,self.joints]-goals[-2,self.joints]
        if not np.isfinite(goals).all() or abs(np.diff(goals,axis=0,prepend=last[None])).max() > .004:
            raise ValueError('Angular velocity limit')
        return goals
