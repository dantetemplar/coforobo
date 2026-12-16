"""One stochastic joint-space actor. No oracle, reference, phase or clock input."""
from __future__ import annotations

from collections import deque
from dataclasses import replace

import numpy as np
from scipy.fft import idct

from coforobo.control.relative_servo import Gains, RelativeServo
from coforobo.policy.motor_field import visual_features

KNOTS = 10
JOINTS = 45
GAIN_NAMES = ('bx', 'by', 'squeeze', 'orient')
DIM = KNOTS*JOINTS + len(GAIN_NAMES)
NEIGHBORS = 4
SCHEMA = 'solo-ppo-v1'


def physical_basis(x):
    """Fixed invertible Gaussian scale: low frequencies explore more than jerk."""
    x = np.asarray(x, dtype=np.float64)
    if x.shape[-1] != DIM or not np.isfinite(x).all():
        raise ValueError('Invalid policy vector')
    spectrum = 1. / (1. + np.arange(KNOTS)**2)
    sigma = np.full(JOINTS, .000035)
    sigma[24:31] = sigma[38:45] = .00018
    waves = x[..., :-4].reshape(*x.shape[:-1], KNOTS, JOINTS)
    knots = idct(waves*spectrum[:, None], axis=-2, norm='ortho')*sigma
    knobs = x[..., -4:]*np.array([.025,.025,.0004,.0008])
    return np.concatenate([knots.reshape(*x.shape[:-1], -1), knobs], axis=-1)


def design(code, touch):
    # Six digits and two palms. Only readings already delivered to the robot.
    skin = np.asarray(touch).reshape(2,33)
    digits = skin[:, :21].reshape(6,7).sum(1)
    palms = skin[:, 21:].sum(1)
    return np.r_[code, np.tanh(digits/10.), np.tanh(palms/30.)]


class Solo:
    """BC-initialized RBF features with ONE trainable absolute action matrix.

    Keys are fixed basis centers in proprioceptive space, not action values.
    The head maps those features directly to all targets and servo setpoints.
    """
    def __init__(self, path):
        with np.load(path,allow_pickle=False) as data:
            if str(data['schema']) != SCHEMA:
                raise ValueError('Expected a solo actor')
            self.encoder = {k[4:]:data[k] for k in data if k.startswith('enc_')}
            calib = {k[4:]:data[k] for k in data if k.startswith('cal_')}
            self.head = data['head']
            settings: dict = dict(zip(map(str,data['gain_keys']),map(float,data['gains']),strict=True))
            settings['lock'] = bool(settings['lock'])
            self.gains = Gains(**settings)
        self.servo = RelativeServo(calib, self.gains)
        self.past = deque(maxlen=int(max(self.encoder['lags']))+1)
        self.code = None

    def observe(self, stereo, *, blind=False):
        self.code, quality = visual_features(self.encoder,stereo,blind=blind)
        self.centers = np.tensordot(self.code,self.encoder['keys'],axes=1)
        return quality

    def features(self, previous, encoders, touch):
        if self.code is None:
            raise RuntimeError('No stereo observation')
        w = self.encoder
        q = encoders[w['order']]
        self.past.append(previous.copy())
        cost = (self.centers[:,0]-previous)**2+.04*(self.centers[:,1]-q)**2
        for i,lag in enumerate(w['lags']):
            old = self.past[-min(len(self.past),int(lag)+1)]
            cost += .25*(self.centers[:,i+2]-old)**2
        d = cost.sum(1)
        ids = np.argsort(d)[:NEIGHBORS]
        phi = np.exp(-(d[ids]-d[ids[0]])/1.e-6)
        phi /= phi.sum()
        return ids, phi, design(self.code,touch)

    def act(self, previous, encoders, touch, rng=None):
        ids, phi, x = self.features(previous,encoders,touch)
        mean = np.einsum('i,j,ijd->d',phi,x,self.head[ids])
        eps = np.zeros(DIM) if rng is None else rng.standard_normal(DIM)
        action = mean + physical_basis(eps)
        # Bounds are part of the environment interface, not the sampled density.
        params = action[-4:].clip([-.4,-.4,0.,0.],[.4,.4,.03,.05])
        self.servo.g = replace(self.gains, **dict(zip(GAIN_NAMES,params,strict=True)))
        return action[:-4].reshape(KNOTS,JOINTS), (ids,phi,x,eps)
