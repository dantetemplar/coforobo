"""Seven local columns of ground coffee. Phenomenological material, not measured beans."""


from __future__ import annotations

from dataclasses import dataclass

import mujoco as mj
import numpy as np

VERSION = 'puck-3'
BORE = .0301  # 60.2 mm straight upper bore, flat 58 mm tamper
LIP = .012
CROWN = .0175
RADIUS = .0095
ANGLES = np.arange(6)*np.pi/3
XY = .019*np.vstack(([0., 0.], np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))))


@dataclass(frozen=True)
class Batch:
    loose: float  # average loose fill height relative to basket origin, m
    slope: float  # peak height variation, m
    azimuth: float
    hardness: float

    @classmethod
    def sample(cls, seed: int, *, flat: bool = False) -> Batch:
        rng = np.random.default_rng(seed)
        return cls(rng.uniform(.014, .016), 0. if flat else rng.uniform(.00025, .0008),
                   rng.uniform(-np.pi, np.pi), rng.uniform(.85, 1.15))

    def profile(self) -> np.ndarray:
        # Equal-area quadrature: shifting the mound redistributes the same dose.
        relief = np.r_[.4, np.cos(ANGLES-self.azimuth)]*self.slope
        return self.loose + (relief-relief.mean())


class Powder:
    def __init__(self, batch: Batch) -> None:
        self.batch = batch
        self.initial = batch.profile()
        self.stroke = self.initial-.0106
        if (not np.isfinite(self.initial).all() or self.initial.max() > CROWN or self.stroke.min() < .001
                or not .6 <= batch.hardness <= 1.5):
            raise ValueError('Invalid coffee batch')
        self.depth = np.zeros(7)

    def install(self, spec: mj.MjSpec) -> None:
        # Change only the upper bore in this task version. The visual wall, not
        # just the contact ring, must clear the tool. Keep the pierced floor.
        mesh = spec.mesh('pf_basket_wall')
        points = np.array(mesh.uservert).reshape(-1, 3)
        r = np.linalg.norm(points[:, :2], axis=1)
        top = points[:, 2] > .008
        # The source profile has a tapered interior. Straighten the upper section.
        inside = top & (r < .0295)
        outside = top & (r >= .0295) & (r < .0305)
        points[inside, :2] *= (BORE/r[inside])[:, None]
        points[outside, :2] *= (.03085/r[outside])[:, None]
        mesh.uservert = points.ravel()
        for i in range(24):
            rim = spec.geom('rim' if not i else f'rim_{i}')
            rim.pos[:2] *= (.035+BORE)/.064
            rim.size[0] = (.035-BORE)/2
            rim.size[1] = .00465
        for i in range(7):
            geom = spec.geom(f'bed_{i}')
            geom.pos[2] = CROWN-RADIUS
            geom.size[0] = RADIUS
        spec.geom('grounds').size[0] = .0296

    def apply(self, model: mj.MjModel, fill: float) -> None:
        if not 0 <= fill <= 1:
            raise ValueError('Bad fill')
        begin = model.geom('bed_0').id
        sl = slice(begin, begin+7)
        full = fill == 1.
        model.geom_contype[sl] = 4 if full else 0
        model.geom_size[sl, 0] = RADIUS-CROWN+self.initial-self.depth
        # The continuous visual substrate is below the granular top layer.
        face = model.geom('grounds')
        face.rgba[3] = min(1., fill*8)
        height = max(.0001, (.023 + (self.initial-self.depth).min())*fill)
        face.size[1] = height*.5
        face.pos[2] = -.023+height*.5

    def advance(self, forces: np.ndarray) -> np.ndarray:
        # Independent local, irreversible settlement at 1 kHz. Hardening is
        # nonlinear. Neither the commanded displacement nor time causes yield.
        if forces.max() > 0:
            relative = self.depth/self.stroke
            yield_n = (3. + 13.*self.batch.hardness*relative**2)/7.
            self.depth = np.minimum(self.stroke, self.depth + 1.26e-5*np.maximum(forces-yield_n, 0.))
        return self.depth
