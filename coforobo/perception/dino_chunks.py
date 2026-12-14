"""Image-conditioned action chunks. No task clock, object state, IK or phase input."""
from collections import deque
from itertools import combinations_with_replacement

import numpy as np
import torch
from torch import nn
from scipy.interpolate import CubicSpline

from coforobo.perception.dino_encoder import Dino, OUT, crop

CHECKPOINT = OUT / 'dino_chunks.pt'
CHUNK = 1200  # milliseconds of joint commands per decision
STRIDE = 10
HISTORY = [0, 400, 800, 1200, 1800]


def groups(features):
    # Spatial rows from both eyes and two transformer depths. Preserve the
    # left/right halves of the worktop rather than pooling to a CLS vector.
    b = len(features)
    x = features[:, :2].permute(0, 2, 3, 4, 1, 5)
    return (x[:, :, :, 6:].reshape(b, 20, -1), x[:, :, :, :6].reshape(b, 20, -1))


class ActionQueries(nn.Module):
    """Cross-attend learned action queries to ordered stereo patch strips."""
    def __init__(self, outputs):
        super().__init__()
        self.key = nn.Linear(96, 48)
        self.pos = nn.Parameter(torch.randn(1, 20, 48) * .2)
        self.queries = nn.Parameter(torch.randn(1, outputs, 48)*.2)
        self.attend = nn.MultiheadAttention(48, 4, batch_first=True)
        self.readout = nn.Sequential(nn.LayerNorm(48), nn.Linear(48, 64), nn.GELU(), nn.Linear(64, 1))
        self.local = nn.Sequential(nn.Flatten(), nn.Linear(1920, 96), nn.GELU(), nn.Linear(96, outputs))

    def forward(self, x):
        memory = self.key(x) + self.pos
        queries = self.queries.expand(len(x), -1, -1)
        attn, _ = self.attend(queries, memory, memory, need_weights=False)
        return self.local(x) + self.readout(attn + queries).squeeze(-1)


class Vision(nn.Module):
    def __init__(self):
        super().__init__()
        self.left = ActionQueries(4)
        self.right = ActionQueries(2)

    def forward(self, features):
        a, b = groups(features)
        return torch.cat([self.left(a), self.right(b)], dim=-1)


def expand(code):
    # Nonlinear readout of joint-space principal components.
    out = [np.ones(code.shape[:-1])]
    for group in (range(4), range(4, 6)):
        for degree in (1, 2, 3):
            for ids in combinations_with_replacement(group, degree):
                out.append(code[..., ids].prod(-1))
    return np.stack(out, axis=-1)


def sparse_readout(weights, values):
    """Mix all nonzero keys without promoting the entire dictionary to float64."""
    nonzero = np.flatnonzero(weights)
    if not len(nonzero):
        raise ValueError('Missing action key')
    first = nonzero[0]
    result = np.multiply(values[first], weights[first], dtype=np.float64)
    for i in nonzero[1:]:
        result += np.multiply(values[i], weights[i], dtype=np.float64)
    return result


def visual_cost(clean, current, extra=None):
    """Return all key distances for one image-selected appearance regime.

    Never combine individual best keys across different banks; a single
    regime must explain the observation. The rejection threshold is unchanged.
    """
    scores = np.mean((clean - current)**2, axis=1)
    if extra is not None:
        for bank in extra:
            candidate = np.mean((bank - current)**2, axis=1)
            if candidate.min() < scores.min():
                scores = candidate
    return scores


class DinoChunks:
    def __init__(self, path=CHECKPOINT):
        params = torch.load(path, map_location='cpu', weights_only=True)
        self.encoder = Dino()
        self.vision = Vision().eval()
        self.vision.load_state_dict(params.pop('vision'))
        self.mean = params.pop('mean')
        self.proj = params.pop('proj')
        self.keys = params['keys'].numpy()
        keys = np.load(OUT / 'dino_history.npy').astype(np.float32).mean(0)
        self.visual_keys = keys.reshape(len(keys), -1)
        self.extra_visual_keys = None
        if self.keys.shape[1] != len(keys):
            raise ValueError('Mismatched sensor and action dictionaries')
        self.values = params['values'].numpy()
        self.start = params['start'].numpy()
        self.memory = None
        self.distance = np.inf
        self.history = deque(maxlen=max(HISTORY)+1)

    @torch.no_grad()
    def observe(self, rgb):
        image = crop(rgb)
        if image.std((1, 2, 3)).min() < 5 or np.array_equal(*image):
            raise ValueError('Missing binocular observation')
        tokens = self.encoder(image[None])[0].half().float().reshape(-1, 384)
        centered = tokens - self.mean
        score = centered.square().mean().item()
        # Final-layer patch embeddings participate in *every* decision.
        current = tokens.view(3, -1)[-1].numpy()
        self.image_cost = visual_cost(self.visual_keys, current, self.extra_visual_keys)
        # Keep the most in-distribution observation in visual memory. Later
        # frames often show the back of the hand instead of the tool.
        if score < self.distance:
            x = torch.bmm(centered.unsqueeze(1), self.proj).reshape(1, 3, 2, 10, 12, 8)
            self.memory = self.vision(x)[0].numpy()
            self.distance = score
        return score

    def remember(self, encoders):
        self.history.append(encoders.copy())

    def act(self, rgb, encoders):
        if not self.history:
            self.history.append(encoders.copy())
        score = self.observe(rgb)
        query = np.stack([encoders if lag == 0 else self.history[-min(lag, len(self.history))]
                          for lag in HISTORY])
        # Radial attention over empirical proprioceptive keys. No ordered
        # cursor or preceding chunk index: the same observation and memory
        # always select the same distribution over learned action decoders.
        distances = ((self.keys - query)**2).sum((-1, -2))
        logits = -(distances + .15*self.image_cost) / .0008
        weights = np.exp(logits - logits.max()).mean(axis=0)
        weights /= weights.sum()
        if self.image_cost[weights.argmax()] > 1.8:
            raise ValueError('Stereo scene inconsistent with joint history')
        if not np.isfinite(weights).all() or distances.min() > 1.5:
            raise ValueError('Unfamiliar joint history')
        # Decode an entire short action window, not a phase or an object pose.
        code = self.memory.clip(-3, 3)
        if self.encoder.graph is not None:
            self.coefficients = sparse_readout(weights, self.values)
        else:
            self.coefficients = np.tensordot(weights, self.values, axes=1)
        targets = np.tensordot(expand(code), self.coefficients, axes=1)
        if not np.isfinite(targets).all():
            raise ValueError('Invalid motor prediction')
        spline = CubicSpline(np.arange(0, CHUNK+1, STRIDE), targets)
        return spline(np.arange(CHUNK)), weights, score
