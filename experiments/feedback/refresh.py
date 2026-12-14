"""Detector-free revision of the last two DINO action coefficients from live stereo."""
import numpy as np
import torch
from scipy.interpolate import CubicSpline

from coforobo.perception.dino_chunks import CHUNK, STRIDE, expand
from coforobo.perception.dino_encoder import crop


class StationVision:
    """No environment, pose estimates, task labels, or scheduled movement times."""
    def __init__(self):
        self.reference = None
        self.original = self.previous = self.accepted = None
        self.age = 0
        self.trace = []

    @staticmethod
    def composite(reference, current):
        # Fixed stereo field, independent of the station location. Keep the
        # old context where the arm otherwise occludes the original tool.
        image = reference.copy()
        image[:, :72, :80] = current[:, :72, :80]
        return image

    @torch.no_grad()
    def propose(self, actor, rgb):
        view = self.composite(self.reference, crop(rgb))
        tokens = actor.encoder(view[None])[0].half().float().reshape(-1, 384)
        centered = tokens-actor.mean
        novelty = float(centered.square().mean())
        features = torch.bmm(centered.unsqueeze(1), actor.proj).reshape(1, 3, 2, 10, 12, 8)
        return actor.vision(features)[0, 4:].numpy().clip(-3, 3), novelty

    def confirm(self, candidate, novelty):
        # Out-of-distribution views, weak changes and inconsistent pairs abstain.
        if (not np.isfinite(candidate).all() or not np.isfinite(novelty) or novelty > 1.5
                or np.linalg.norm(candidate-self.original) < .9):
            self.previous = None
            return
        if self.previous is not None and np.linalg.norm(candidate-self.previous) < .5:
            self.accepted = .5*(candidate+self.previous)
        self.previous = candidate.copy()

    def adjust(self, actor, rgb, encoders, chunk):
        # Called after StreamingActor.act. Its decoder offset is internal to
        # the learned chunk, not an episode step. Live DINO reads use offset 0.
        offset = (actor.offset-len(chunk)) % CHUNK
        proposal, novelty = np.zeros(2), -1.
        if offset == 0 and self.accepted is None:
            if self.reference is None:
                if actor.initial is not None:
                    self.reference = crop(rgb).copy()
                    self.original = actor.memory[4:].clip(-3, 3).copy()
            elif encoders[18] < .50:  # arm clear of fixed view, before reaching over the stand
                proposal, novelty = self.propose(actor, rgb)
                self.confirm(proposal, novelty)
            else:
                self.previous = None
        self.trace.append([*proposal, novelty, self.accepted is not None])
        if self.accepted is None:
            return chunk
        # Add only the station-dependent part of the existing nonlinear joint
        # decoder. This leaves concurrent GRU pickup corrections intact.
        code = (actor.target_code if actor.committed else actor.memory).clip(-3, 3)
        revised = code.copy()
        revised[4:] = self.accepted
        knots = np.tensordot(expand(revised)-expand(code), actor.coefficients, axes=1)
        t = np.arange(len(chunk))
        change = CubicSpline(np.arange(0, CHUNK+1, STRIDE), knots)(offset+t)
        x = np.minimum((self.age+t)/600., 1.)
        self.age += len(chunk)
        return chunk+change*(x*x*(3-2*x))[:, None]

    def held(self):
        """Record an unchanged output while waiting for finger contact, no new pixels."""
        self.trace.append([0., 0., -1., self.accepted is not None])

    def diagnostics(self):
        return dict(station_vision=np.asarray(self.trace),
                    station_code=self.accepted if self.accepted is not None else np.empty(0))
