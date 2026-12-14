"""Closed-loop Transformer BC. No action table, lookup, teacher invocation or episode clock."""
from collections import deque
import hashlib
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline

from coforobo.perception.dino_chunks import Vision, expand
from coforobo.perception.dino_encoder import Dino, crop
from coforobo.policies.stream_net import StreamNet, preprocess, stereo_patch
from experiments.transformer.attn_net import ActionTransformer, HORIZON, KNOT, KNOTS, LAGS, features
from experiments.transformer.student_net import GripMemory, MotorMemory, pixels


class StereoFeatures:
    """Frozen binocular representations; only the pretrained perception layers are loaded."""
    def __init__(self, path):
        data = torch.load(path, weights_only=True, map_location='cpu')
        if set(data) != {'mean', 'proj', 'vision', 'flow', 'placement', 'pickup'}:
            raise ValueError('Expected perception-only parameters')
        self.encoder = Dino()
        self.mean, self.projection = data['mean'], data['proj']
        self.vision, self.flow = Vision().eval(), StreamNet().eval()
        self.placement, self.pickup = MotorMemory().eval(), GripMemory().eval()
        for name in ('vision', 'flow', 'placement', 'pickup'):
            getattr(self, name).load_state_dict(data[name])
        self.distance = np.inf
        self.hidden = self.station = None
        self.age = 0

    @torch.no_grad()
    def read(self, rgb, encoders):
        q = torch.tensor(encoders[None, None], dtype=torch.float32)
        novelty = write = 0.
        if self.age == 0:
            patch = crop(rgb)
            if patch.std((1, 2, 3)).min() < 5 or np.array_equal(*patch):
                raise ValueError('Missing binocular observation')
            tokens = self.encoder(patch[None])[0].half().float().reshape(-1, 384)
            centered = tokens-self.mean
            novelty = float(centered.square().mean())
            if novelty < self.distance:
                x = torch.bmm(centered.unsqueeze(1), self.projection).reshape(1, 3, 2, 10, 12, 8)
                self.anchor = self.vision(x)[:, :4].clip(-3, 3)
                self.grasp = self.anchor
                self.hidden = None
                self.distance = novelty
            obs = pixels(torch.from_numpy(patch.mean(-1).astype(np.uint8)[None, None]))
            codes, gains = self.placement(obs, q, self.station)
            self.station = codes[:, -1]
            write = float(gains[0, 0])
        image = preprocess(torch.from_numpy(stereo_patch(rgb)[None, None]))
        candidate, confidence, self.hidden = self.flow(image, q, self.anchor, self.hidden)
        update = self.pickup(q, confidence)[:, 0]
        self.grasp = self.grasp+update*(candidate[:, 0]-self.grasp)
        code = torch.cat((self.grasp, self.station), 1)[0].clip(-3, 3).numpy()
        self.age = (self.age+100) % 1200  # rate divider, never supplied to the network
        return code, float(update.item()), write, novelty


class TransformerActor:
    policy_name = 'transformer'
    ablation = None
    decision_ms = 100
    needs_image = True

    motor_gain = 1.

    def __init__(self, folder, *, motor_gain=1.):
        if not 1. <= motor_gain <= 4.:
            raise ValueError('Motor projection gain out of range')
        self.motor_gain = motor_gain
        folder = Path(folder)
        sources = {'actor': folder/'actor.pt', 'vision': folder.parent/'vision.pt'}
        self.models = {k: hashlib.sha256(path.read_bytes()).hexdigest() for k, path in sources.items()}
        self.sight = StereoFeatures(sources['vision'])
        model = torch.load(sources['actor'], weights_only=True, map_location='cpu')
        self.net = ActionTransformer().eval()
        self.net.load_state_dict(model['net'])
        self.weight, self.bias = model['weight'], model['bias']
        self.start = model['start'].numpy().copy()
        self.join = model.get('join', False)
        self.increment = np.zeros_like(self.start)
        self.last = self.start.copy()
        self.touch = deque(maxlen=40)
        self.history = deque(maxlen=max(LAGS)+1)
        self.records = []
        self.code = np.zeros(6, dtype=np.float32)
        self.offset = 0
        self.deltas = deque()
        self.last_basis = None

    def observe_packet(self, packet):
        self.touch.append(packet.touch.copy())

    def context(self, packet):
        touch = np.mean(self.touch, axis=0) if self.touch else np.zeros((2, 33))
        sample = features(packet.q[None], packet.dq[None], packet.tau[None], packet.imu[None],
                          touch[None], self.last[None], self.code[None])[0]
        self.history.append(sample)
        window = np.stack([self.history[max(-len(self.history), -1-lag)] for lag in LAGS])
        return torch.from_numpy(window[None])

    def decode(self, hidden, code):
        # Dense bilinear output: Transformer state x continuous stereo features
        # -> absolute 45-joint spline knots. No keys, indices, phases or templates.
        if self.offset == 0:
            curve = torch.addmv(self.bias, self.weight.T, hidden.tanh())
            knots = curve.numpy().reshape(-1, KNOTS, 45)
            self.spline = CubicSpline(np.arange(KNOTS)*KNOT, knots, axis=1)
        t = np.arange(self.decision_ms)
        basis = expand(code)
        if self.last_basis is not None:
            self.deltas.append((0, self.last_basis-basis))
        self.last_basis = basis
        blended = np.tile(basis, (len(t), 1))
        for age, delta in self.deltas:
            u = np.minimum((age+t)/600., 1.)
            blended += (1.-u*u*(3.-2.*u))[:, None]*delta
        self.deltas = deque((age+len(t), delta) for age, delta in self.deltas if age+len(t) < 600)
        chunk = self.start+np.einsum('td,dtj->tj', blended, self.spline(self.offset+t))
        if self.join and self.offset == 0 and np.abs(chunk[0]-self.last).max() <= .025:
            # Match the extrapolated previous endpoint, taper only the offset.
            # Large discontinuities still go to the independent refusal check.
            shift = self.last+self.increment-chunk[0]
            u = t/(len(t)-1)
            chunk += (1.-3*u**2+2*u**3)[:, None]*shift.clip(-.005, .005)
        self.increment = chunk[-1]-chunk[-2]
        self.offset = (self.offset+len(t)) % HORIZON
        return chunk

    @torch.no_grad()
    def act_packet(self, rgb, packet, order):
        state, brake = self.net(self.context(packet))
        # Optional calibration for off-distribution contact telemetry. Affects
        # only the signed motor projection, never the hold decision or limits.
        if self.motor_gain != 1.:
            state = state*self.motor_gain
        if not torch.isfinite(state).all() or not torch.isfinite(brake).all():
            raise ValueError('Nonfinite action distribution')
        hold = bool(brake[0] > 0)
        fresh = self.offset == 0 and not hold
        if hold:
            self.increment.fill(0.)
            chunk = np.tile(self.last, (self.decision_ms, 1))
            pickup = write = novelty = 0.
        else:
            self.code, pickup, write, novelty = self.sight.read(rgb, packet.q[order])
            chunk = self.decode(state[0], self.code)
            self.last = chunk[-1].copy()
        self.records.append((float(brake.sigmoid().item()), hold, pickup, write, self.code.copy(), fresh))
        return chunk, state[0].tanh().numpy(), novelty

    def diagnostics(self):
        p, held, grip, station, codes, query = map(np.array, zip(*self.records))
        return dict(hand_probability=p, waiting=held, pickup_gain=grip, placement_gain=station,
                    motor_codes=codes, motor_query=query, policy=np.array(self.policy_name))
