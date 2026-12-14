"""Sensor and rate adapter between a detector-free actor and WBC-Mjlab."""
import numpy as np


class ChunkBridge:
    """Consume short or long detector-free actor windows one WBC step at a time."""
    def __init__(self, policy, camera, step_dt):
        self.policy = policy
        self.camera = camera
        self.stride = round(step_dt * 1000)
        if self.stride < 1 or abs(step_dt - self.stride/1000) > 1e-8:
            raise ValueError('Expected an integral number of milliseconds per WBC action')
        self.pending = iter(())
        self.previous = policy.start
        self.samples = 0
        self.observations = []
        self.choices = []
        self.jumps = []

    def step(self, encoders):
        target = next(self.pending, None)
        if target is None:
            rgb = None
            if getattr(self.policy, 'needs_image', True):
                rgb, _ = self.camera()
                self.observations.append(self.samples)
            window, weights, novelty = self.policy.act(rgb, encoders)
            if (window.ndim != 2 or window.shape[1] != len(self.previous) or not len(window)
                    or len(window) % self.stride or not np.isfinite(window).all()):
                raise ValueError('Invalid policy action window')
            jump = float(np.max(np.abs(window[0] - self.previous)))
            if jump > .025:
                raise RuntimeError(f'Discontinuous action at {self.samples} ms: {jump:.6f} rad')
            self.jumps.append(jump)
            self.choices.append(int(weights.argmax()))
            if rgb is not None:
                print(f'DINO: peak weight {weights.max():.3f}, novelty {novelty:.3f}', flush=True)
            self.pending = iter(window[self.stride-1::self.stride])
            target = next(self.pending)
        for _ in range(self.stride):
            self.policy.remember(encoders)
        self.previous = target
        self.samples += self.stride
        return target

    def telemetry(self):
        info = dict(image_ms=self.observations, action_keys=self.choices, action_jump_rad=self.jumps)
        if hasattr(self.policy, 'diagnostics'):
            info.update(self.policy.diagnostics())
        return info
