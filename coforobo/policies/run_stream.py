"""10 Hz detector-free visual action updates inside proprioceptive DINO chunks."""
from collections import deque
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline

from coforobo.perception.dino_chunks import CHECKPOINT, CHUNK, STRIDE, DinoChunks, expand
from coforobo.perception.dino_encoder import OUT, digest
from coforobo.policies.stream_net import StreamNet, preprocess, stereo_patch


class StreamingActor(DinoChunks):
    """The residual is in left-arm command space, never a 2D/3D object estimate.

    Use a coarse DINO+proprioceptive key every 1.2 s, and issue only 100 ms
    of commands at a time. Between keyframes the recurrent network updates
    joint coefficients from fresh pixels. The cursor addresses only samples
    inside the current action window, not a phase or an episode clock.
    """
    decision_ms = 100
    blend_ms = 600
    elbow_lock_z = 1.5  # normalized elbow angle; the thumb latch is independent

    def __init__(self, path):
        super().__init__()
        params = torch.load(path, map_location='cpu', weights_only=True)
        if 'vision' in params:
            if params['base_digest'] != digest(CHECKPOINT):
                raise ValueError('Photometric head requires its original DINO action dictionary')
            self.vision.load_state_dict(params['vision'])
        if 'extra_visual_keys' in params:
            if digest(OUT / 'dino_history.npy') != params['clean_history_hash']:
                raise ValueError('Mismatched clean visual keybank')
            keys = params['extra_visual_keys'].float().numpy()
            if keys.ndim != 3 or keys.shape[1:] != self.visual_keys.shape or not np.isfinite(keys).all():
                raise ValueError('Invalid additional visual keys')
            self.extra_visual_keys = keys
        self.net = StreamNet()
        self.net.load_state_dict(params['net'])
        self.net.eval()
        self.offset = 0
        self.updates = []
        self.deltas = deque(maxlen=3)
        self.target_code = None
        self.initial = None
        self.hidden = None
        self.last_confidence = 0.
        self.committed = False
        self.locked = False
        self.log = []

    @property
    def needs_image(self):
        # Never render an image that neither policy will use. DINO still
        # observes the live scene at *every* coarse action boundary.
        return self.offset == 0 or (self.initial is not None and not self.locked)

    def residual_pixels(self, rgb):
        """The GRU camera input, separated from DINO for controlled ablations."""
        return stereo_patch(rgb)

    def residual_encoders(self, q):
        """Only the GRU's sensor input; the one-way latch always uses live joints."""
        return q

    def condition(self, rgb, encoders):
        # The trained observation range is the open-hand approach. Do not
        # reinterpret the gripped tool as an unexpected slide. The one-way
        # latch is based on measured joints, not simulator contacts or time.
        if self.initial is None or self.locked:
            return 0.
        q = torch.as_tensor(encoders, dtype=torch.float32)
        normalized = (q-self.net.mean) / self.net.scale
        if normalized[20] > self.elbow_lock_z or abs(normalized[25]) > 6:
            self.locked = True
            return 0.
        patch = self.residual_pixels(rgb)
        if patch.std((1, 2)).min() < 5 or np.array_equal(*patch):
            raise ValueError('Missing binocular update')
        x = preprocess(torch.from_numpy(patch[None, None]))
        sensed = self.residual_encoders(q)
        code, gate, self.hidden = self.net(x, sensed[None, None], self.initial, self.hidden)
        confidence = gate.sigmoid().item()
        self.deltas.append(code[0, 0].numpy().copy())
        if confidence > .8 and self.last_confidence > .8:
            self.committed = True
        self.last_confidence = confidence
        if self.committed and confidence > .5:
            target = self.target_code.copy()
            target[:4] = np.median(np.stack(self.deltas), axis=0).clip(-3, 3)
            if not np.isfinite(target).all():
                raise ValueError('Non-finite action update')
            self.updates.append((0, expand(self.target_code)-expand(target)))
            self.target_code = target
        return confidence

    @torch.no_grad()
    def act(self, rgb, encoders):
        if self.offset == 0:
            self.base, self.weights, self.score = super().act(rgb, encoders)
            # Initialize from the first in-distribution visual memory. The
            # static blank/forward view before the neck moves is far outside it.
            if self.initial is None and self.distance < 1.5:
                self.target_code = self.memory.clip(-3, 3).copy()
                self.initial = torch.tensor(self.target_code[None, :4], dtype=torch.float32)
        confidence = self.condition(rgb, encoders)
        t = np.arange(self.decision_ms)
        if self.committed:
            knots = np.arange(0, CHUNK+1, STRIDE)

            def decode(coeff):
                joint_knots = np.tensordot(coeff, self.coefficients, axes=1)
                return CubicSpline(knots, joint_knots)(self.offset+t)

            actions = decode(expand(self.target_code))
            for age, difference in self.updates:
                u = np.minimum((age+t) / self.blend_ms, 1.)[:, None]
                actions += (1-u*u*(3-2*u))*decode(difference)
            self.updates = [(age+self.decision_ms, d) for age, d in self.updates
                            if age+self.decision_ms < self.blend_ms]
        else:
            actions = self.base[self.offset:self.offset+self.decision_ms]
        self.offset = (self.offset+self.decision_ms) % CHUNK
        target = self.memory if self.target_code is None else self.target_code
        self.log.append((confidence, self.committed, self.locked, target.copy()))
        return actions, self.weights, self.score

    def diagnostics(self):
        confidence, active, locked, code = map(np.array, zip(*self.log))
        return dict(stream_confidence=confidence, stream_active=active,
                    stream_locked=locked, stream_code=code)


def create_actor(method):
    if not method.startswith('stream_') or Path(method).name != method:
        raise ValueError('Unknown actor')
    return StreamingActor(OUT / 'night' / (method+'.pt'))
