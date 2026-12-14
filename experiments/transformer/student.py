"""BC actor: stereo and robot history in, bimanual action windows out. No teacher access."""
from collections import deque
import hashlib
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline

from coforobo.perception.dino_chunks import CHUNK, STRIDE, DinoChunks, expand
from coforobo.perception.dino_encoder import crop
from coforobo.policies.stream_net import StreamNet, preprocess, stereo_patch
from experiments.common.policy import OUT
from experiments.transformer.student_net import GripMemory, HandAction, MotorMemory, pixels


class Student(DinoChunks):
    decision_ms = 100
    needs_image = True

    def __init__(self, folder, *, ablation=None):
        super().__init__()
        if ablation not in (None, 'no_hold', 'no_visual_update', 'no_pickup_update'):
            raise ValueError('Unknown ablation')
        self.ablation = ablation
        self.models = {}
        self.flow = StreamNet().eval()
        self.flow.load_state_dict(torch.load(OUT.parent/'night/stream_v1.pt', weights_only=True,
                                             map_location='cpu')['net'])
        self.placement, self.pickup, self.hand = MotorMemory(), GripMemory(), HandAction()
        for name, head in [('visual', self.placement), ('pickup', self.pickup), ('hand', self.hand)]:
            path = Path(folder)/(name+'.pt')
            params = torch.load(path, weights_only=True, map_location='cpu')
            if params['head'] != name:
                raise ValueError('Wrong BC checkpoint')
            self.models[name] = hashlib.sha256(path.read_bytes()).hexdigest()
            head.load_state_dict(params['model'])
            head.eval()
        self.offset = 0
        self.pressure = deque(maxlen=40)
        self.last = self.start.copy()
        self.hidden = self.station = self.grasp = None
        self.changes = deque()
        self.basis = None
        self.records = []
        self.weights = None

    def observe_touch(self, hand):
        self.pressure.append(hand.copy())

    def decode(self, action):
        # Smooth overlapping differences in *decoder* space, not scene coordinates.
        basis = expand(action)
        if self.basis is not None:
            self.changes.append((0, self.basis-basis))
        self.basis = basis
        t = np.arange(self.decision_ms)
        blended = np.tile(basis, (len(t), 1))
        for age, difference in self.changes:
            u = np.minimum((age+t)/600., 1.)
            blended += (1.-u*u*(3.-2.*u))[:, None]*difference
        self.changes = deque((age+len(t), delta) for age, delta in self.changes if age+len(t) < 600)
        knots = np.arange(0, CHUNK+1, STRIDE)
        coeffs = CubicSpline(knots, self.coefficients, axis=1)(self.offset+t)
        self.offset = (self.offset+len(t)) % CHUNK
        return np.einsum('td,dtj->tj', blended, coeffs)

    @torch.no_grad()
    def act(self, rgb, encoders):
        # The categorical action is learned from sustained vs changing expert
        # motor windows. No angle threshold, finger contact test or retry timer.
        touch = np.mean(self.pressure, 0) if self.pressure else np.zeros(33)
        hand = self.last[24:31]
        state = np.r_[hand, encoders[24:31]-hand, touch]
        logits = self.hand(torch.as_tensor(state, dtype=torch.float32))
        if not torch.isfinite(logits).all():
            raise ValueError('Nonfinite hand action')
        hold = bool(logits.argmax()) and self.ablation != 'no_hold'
        if hold:
            if self.weights is None:
                raise ValueError('Cannot sustain a missing command')
            self.records.append((float(logits.softmax(0)[1]), True, 0., 0., self.records[-1][-1]))
            return np.tile(self.last, (self.decision_ms, 1)), self.weights, 0.

        q = torch.tensor(encoders[None, None], dtype=torch.float32)
        novelty = write = 0.
        if self.offset == 0:
            old = self.memory
            # Reuse the frozen visual/joint dictionary, not StreamingActor's
            # confidence votes, finger lock or movement-trigger state machine.
            _, self.weights, novelty = super().act(rgb, encoders)
            if old is not self.memory:
                self.hidden = None
                self.anchor = torch.from_numpy(self.memory[None, :4].copy()).clip(-3, 3)
                self.grasp = self.anchor
            patch = crop(rgb).mean(-1).astype(np.uint8)
            obs = pixels(torch.from_numpy(patch[None, None]))
            codes, gains = self.placement(obs, q, self.station)
            self.station = codes[:, -1]
            write = float(gains[0, 0])
        image = preprocess(torch.from_numpy(stereo_patch(rgb)[None, None]))
        proposal, confidence, self.hidden = self.flow(image, q, self.anchor, self.hidden)
        update = self.pickup(q, confidence)[:, 0]
        self.grasp = self.grasp+update*(proposal[:, 0]-self.grasp)
        action = torch.cat((self.grasp, self.station), 1)[0].clip(-3, 3).numpy()
        if self.ablation == 'no_visual_update':
            action[4:] = self.memory[4:].clip(-3, 3)
        elif self.ablation == 'no_pickup_update':
            action[:4] = self.anchor[0].numpy()
        if not np.isfinite(action).all():
            raise ValueError('Nonfinite student output')
        chunk = self.decode(action)
        self.last = chunk[-1].copy()
        self.records.append((float(logits.softmax(0)[1]), False, float(update.item()), write, action))
        return chunk, self.weights, novelty

    def diagnostics(self):
        p, held, grip, station, codes = map(np.array, zip(*self.records))
        return dict(hand_probability=p, waiting=held, pickup_gain=grip, placement_gain=station,
                    motor_codes=codes, policy=np.array('student'))
