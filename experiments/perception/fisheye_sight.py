"""Actor and environment for the H2 fisheye head camera (h2-fisheye-1).

Same sensor-only contract as the pinhole version: 176x144 binned windows of
both eyes, q/dq/tau, IMUs, taxels and own commands. The fixed windows below
are the previous pinhole windows mapped through both lens models (outer
bounding boxes), not tuned on outcomes.
"""
import numpy as np
import torch
from scipy.interpolate import CubicSpline

from experiments.perception import fisheye
from experiments.common.bare import BareEnv
from experiments.stable.stable_actor import Actor
from experiments.stable.stable_net import ARMS, KNOTS, LAGS, STRIDE
from experiments.stable.stable_sight import Stereo

VERSION = fisheye.VERSION
WINDOWS = ((81, 153, 81, 138), (9, 79, 15, 85), (118, 150, 68, 101))
REGION = (slice(37, 69), slice(0, 32))  # run lamp, previously rows 32:64
SHIFT = 15  # binned stereo disparity at the mat is 15.6 px (pinhole: 15)


def crop(rgb):
    if rgb.shape != (2, *fisheye.SHAPE, 3) or rgb.dtype != np.uint8:
        raise ValueError('Expected binned H2 fisheye windows')
    return rgb.copy()


def region(rgb):
    return crop(rgb)[:, REGION[0], REGION[1]]


def features(images, tokens, index):
    x, stop, y, end = WINDOWS[index]
    local, coarse = [], []
    for i, shift in enumerate((0, SHIFT)):
        a, b = max(0, x-shift), stop-shift
        roi = images[:, i, y:end, a:b]
        lum = (roi @ np.array([.30, .58, .12], dtype='f')+2.)**.5
        local.append(lum.reshape(len(lum), -1))
        part = tokens[:, :, i, y//14:(end+13)//14, a//14:(b+13)//14]
        coarse.append(part.reshape(len(lum), -1))
    return np.hstack(local), np.hstack(coarse)


class FisheyeStereo(Stereo):
    def read(self, rgb):
        from experiments.stable.stable_sight import patches
        batch = crop(rgb)[None]
        z = patches(self.encoder, batch)
        codes = []
        for i, (mu, w) in enumerate(self.params):
            x = np.hstack(features(batch, z, i))
            codes.append(((x-mu) @ w)[0])
        return np.concatenate(codes)


class FisheyeActor(Actor):
    """stable_actor.Actor with the fisheye windows; identical control law."""
    def __init__(self, path, visual, limits, *, gpu=False):
        super().__init__(path, visual, limits, gpu=gpu)
        self.eyes.__class__ = FisheyeStereo
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state.get('camera') != VERSION:
            raise ValueError('Actor not trained for the fisheye camera')

    @torch.no_grad()
    def act(self, obs):
        last = obs['previous']
        packets = obs['sensors']
        measured = packets[-1]
        if last.shape != (45,) or packets.shape != (10, 221) or not np.isfinite(packets).all():
            raise ValueError('Bad observation')
        raw = self.eyes.read(obs['rgb'])
        error = raw-self.estimate if self.estimate is not None else np.zeros_like(raw)
        prec = self.reliability(torch.as_tensor(measured[ARMS]), torch.as_tensor(error, dtype=torch.float32))
        precision = float(prec.sigmoid())
        self.mass = .95*self.mass+precision
        gain = precision/max(self.mass, 1.e-9)
        if self.estimate is None:
            self.estimate = raw.astype(float)
        else:
            self.estimate += gain*error
        self.history.append(np.concatenate([measured, last[self.joints]]).astype('f'))
        diag = dict(raw=raw, estimate=self.estimate.copy(), precision=precision, gain=gain, shift=0., min_activation=1.)
        self.diagnostics.append(diag)
        if not self.buffer:
            x = np.stack([self.history[max(-len(self.history), -1-lag)] for lag in LAGS])
            vision = None
            if self.machine is not None:
                vision = self.machine(torch.from_numpy(np.ascontiguousarray(region(obs['rgb']))[None]))
            code = self.net(torch.from_numpy(x[None]), vision)[0].tanh()
            diag['min_activation'] = float(code.abs().min())
            coefficients = torch.addmv(self.bias, self.weight.T, code).numpy().reshape(len(self.whiten), -1)
            visual = self.expand(self.estimate[None], self.degree) @ self.whiten
            knots = (visual @ coefficients).reshape(KNOTS, self.axes)
            curve = CubicSpline(np.arange(KNOTS)*10., knots)(np.arange(STRIDE*100))
            correction = last[self.joints]+self.increment-curve[0]
            diag['shift'] = float(abs(correction).max())
            if not np.isfinite(curve).all() or diag['shift'] > .025:
                raise ValueError('Discontinuous field output')
            u = np.linspace(0., 1., 100)[:, None]
            curve[:100] += correction*(1.-u*u*(3.-2.*u))
            self.buffer.extend(np.split(curve, STRIDE))
        goals = np.broadcast_to(last, (100, 45)).astype(float).copy()
        goals[:, self.joints] = self.buffer.popleft()
        goals = np.clip(goals, *self.limits.T)
        self.increment = goals[-1, self.joints]-goals[-2, self.joints]
        if not np.isfinite(goals).all() or abs(np.diff(goals, axis=0, prepend=last[None])).max() > .004:
            raise ValueError('Angular velocity limit')
        return goals


class FisheyeEnv(BareEnv):
    """BareEnv with the H2 fisheye sensor; capture each 100 ms, delivery after rgb_lag_ms."""
    def __init__(self, seed, *, stress=None):
        self._fish = None
        super().__init__(seed, stress=stress)

    def _observe(self):
        import mujoco as mj
        from experiments.common.cell_data import CHANNELS, distort
        c, t = self._cell, self._tick
        cfg = c.domain
        if self._fish is None:
            self._fish = fisheye.Eyes(c.model)
        if t % 100 == 0:
            self._pending = self._fish.frame(c.data.qpos, c.powder.surface(), c.dose, t, cfg.noise, self._rng)
        if t % 100 == cfg.rgb_lag_ms:
            self._last, self._pending = self._pending, None
        scratch = self._eyes.data
        scratch.qpos[:] = c.data.qpos
        scratch.qvel[:] = c.data.qvel
        mj.mj_step1(c.model, scratch)
        p = c.bus.read(scratch.sensordata)
        values = {k: getattr(p, k)[None].astype('f') for k in CHANNELS}
        distort(values, cfg.noise, self._rng)
        self._sensors.append(np.concatenate([values[k].ravel() for k in CHANNELS]))

    def close(self):
        super().close()
        if self._fish is not None:
            self._fish.close()

