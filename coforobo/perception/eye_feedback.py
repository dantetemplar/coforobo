"""Stereo observations for approach feedback; mounted on H2, not on the table."""
import numpy as np

from coforobo.perception.stereo_model import CENTER, SCALE

# Fixed grid on the known work surface, not centred on a simulator body.
# Head odometry is used only for ego-motion compensation, not as a target.
RIM_HEIGHT = 1.0785
u, v = np.meshgrid(np.linspace(.058, -.058, 32), np.linspace(.058, -.058, 32))
GRID = np.stack((v + CENTER[0], u + CENTER[1], np.full_like(u, RIM_HEIGHT)), -1)


def patch(pair):
    import cv2
    from coforobo.perception.head_camera import project

    images = []
    for rgb, origin, rotation in zip(pair.rgb, pair.origins, pair.rotations, strict=True):
        uv = project(GRID, origin, rotation).astype(np.float32)
        crop = cv2.remap(rgb, uv, None, cv2.INTER_LINEAR)
        images.append(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY))
    return np.stack(images)


def pixels(x):
    return x.reshape(len(x), -1).astype(np.float32) / 255


def normalize(xy):
    return (xy - CENTER[:2]) / SCALE[:2]


class Feedback:
    """10 Hz visual corrections. The network never sees the applied impulse."""
    def __init__(self, path, *, direct=False, gated=False):
        self.direct = direct
        self.gated = gated
        self.active = not gated
        with np.load(path, allow_pickle=False) as archive:
            self.p = dict(archive)
        self.history = None
        self.target = None
        self.steps = 0
        self.log = []

    @property
    def needs_image(self):
        return self.steps <= 100 and self.steps % 5 == 0

    def update(self, policy, pair, initial=None):
        if self.needs_image:
            crop = patch(pair)
            if crop.shape != (2, 32, 32) or crop.std((1, 2)).min() < 15:
                raise ValueError('Missing basket observation')
            p = self.p
            x = pixels(crop[None])[0] - p['mean']
            xy = np.tanh(x @ p['eyew0'] + p['eyeb0']) @ p['eyew1'] + p['eyeb1']
            if not np.isfinite(xy).all() or abs(xy).max() > 1.4:
                raise ValueError('Visual correction outside workspace')
            if initial is not None:
                self.first = xy.copy()
                self.target = initial.copy()
                self.history = np.repeat(xy[:, None], 3, axis=1)
            else:
                self.history = np.column_stack((xy, self.history[:, :2]))
                if not self.active and self.steps >= 10:
                    displacement = np.linalg.norm(np.median(self.history, axis=1) - self.first)
                    self.active = bool(displacement > p['threshold'])
                if self.active:
                    innovation = self.history - self.target[:2, None]
                    delta = (innovation[:, :1] if self.direct else
                             np.tanh(innovation @ p['actorw0']) @ p['actorw1'])
                    self.target[:2] = np.clip(self.target[:2] + delta[:, 0].clip(-.7, .7), -1.06, 1.06)
                    policy.retarget(self.target)
            self.log.append((policy.progress, xy.copy(), self.target.copy(), crop))
        self.steps += 1
