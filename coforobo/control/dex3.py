"""Dex3-1 tactile surrogate. Hand-local pressure cells, not object-specific sensors.

Each cell reports normal force in N, not kPa or raw ADC counts. Group order is
thumb, middle, index, palm. See README for the distinction between the official
array sizes, observed right-hand SDK slots and our approximate contact patches.
"""


from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Protocol

import mujoco as mj
import numpy as np

PAD = (0, 2, 9, 11)
TIP = (3, 6, 8)
SLOTS = (PAD, TIP)*3 + (PAD,)*3
CHANNELS = tuple((group, cell) for group, cells in enumerate(SLOTS) for cell in cells)
SIDES = ('left', 'right')
THRESHOLD_N = .010*9.80665
MAX_N = 2.5*9.80665


class PressureGroup(Protocol):
    lost: bool
    pressure: Sequence[float]


class HandState(Protocol):
    press_sensor_state: Sequence[PressureGroup]


def sdk_raw(state: HandState, *, slots: Sequence[Sequence[int]] = SLOTS) -> np.ndarray:
    """Read an SDK2 HandState without importing DDS. No conversion to N.

    Defaults are observed on a right hand only. Callers must validate the
    mapping, baseline and force calibration for their own device before use.
    """
    groups = state.press_sensor_state
    if len(groups) != 9 or len(slots) != 9:
        raise ValueError('Expected nine Dex3 pressure groups')
    values = []
    for group, indices, default in zip(groups, slots, SLOTS, strict=True):
        if group.lost or len(group.pressure) != 12:
            raise ValueError('Missing pressure data')
        if (len(indices) != len(default) or len(set(indices)) != len(indices)
                or any(i not in range(12) for i in indices)):
            raise ValueError('Invalid pressure slot mapping')
        values.extend(group.pressure[i] for i in indices)
    cells = np.array(values, dtype=float)
    if cells.shape != (33,) or not np.isfinite(cells).all():
        raise ValueError('Invalid pressure samples')
    return cells


@dataclass(frozen=True)
class Patch:
    side: int
    start: int
    centers: np.ndarray
    normals: np.ndarray
    radius: float

    def deposit(self, output: np.ndarray, point: np.ndarray, outward: np.ndarray, force: np.ndarray) -> None:
        # A distributed contact can press adjacent taxels. Preserve force
        # over the covered surface and never assign a back-of-hand contact.
        diff = self.centers - point
        d2 = np.sum(diff*diff, axis=1)
        cosine = self.normals @ outward
        covered = (d2 < self.radius**2) & (cosine > .15)
        if covered.any():
            weights = np.exp(-d2 / (2*.007**2)) * np.maximum(0., cosine) * covered
            output[self.side, self.start:self.start+len(d2)] += force * weights / weights.sum()


def layout(side: int) -> Iterator[tuple[str, Patch]]:
    """Link-local centers for this H2's hands: specified in mm, returned in m."""
    s = (-1., 1.)[side]
    for finger, name in enumerate(('thumb', 'middle', 'index')):
        thumb = finger == 0
        # Two-by-two pad, followed by three sites on a curved distal pad.
        along = np.array([0., s, 0.]) if thumb else np.array([1., 0., 0.])
        face = np.array([1., 0., 0.]) if thumb else np.array([0., s, 0.])
        width = np.array([0., 0., 1. if thumb else -1.])
        pad = [along*x + face*(9. if thumb else 14.) + width*z
               for x in (23., 35.) for z in (-5., 5.)]
        tip = [along*47 + face*3., along*23 + face*8.5 + width*6, along*23 + face*8.5 - width*6]
        stem = f'{SIDES[side]}_hand_{name}_'
        yield stem+str(int(thumb))+'_link', Patch(side, finger*7, np.array(pad)*.001,
                                                  np.tile(face, (4, 1)), .013)
        yield stem+str(int(thumb)+1)+'_link', Patch(side, finger*7+4, np.array(tip)*.001,
                                                    np.stack([along, face, face]), .019)
    # The palm mesh starts 41.5 mm forward of the hand mount origin.
    palm = [[x, s*17, z] for center in (-26., 0., 26.) for x in (96., 108.)
            for z in (center-6, center+6)]
    yield SIDES[side]+'_hand_mount', Patch(side, 21, np.array(palm)*.001,
                                          np.tile([0., s, 0.], (12, 1)), .014)


class Dex3Skin:
    def __init__(self, model: mj.MjModel, prefix: str='') -> None:
        self.model = model
        self.patches = {int(model.body(prefix+name).id): patch for side in range(2) for name, patch in layout(side)}
        self.by_geom = {i: (int(body), self.patches[int(body)]) for i, body in enumerate(model.geom_bodyid)
                        if int(body) in self.patches}

    def project(self, output: np.ndarray, geoms: Sequence[int] | np.ndarray, pos: np.ndarray, normal: np.ndarray, force: np.ndarray, xpos: np.ndarray, xmat: np.ndarray) -> None:
        if not np.isfinite(force):
            raise ValueError('Non-finite contact load')
        if force <= 0.:
            return
        for index, geom in enumerate(geoms):
            entry = self.by_geom.get(geom)
            if entry is None:
                continue
            body, patch = entry
            local = xmat[body].reshape(3, 3).T
            patch.deposit(output, local @ (pos-xpos[body]), local @ (normal if index == 0 else -normal), force)

    @staticmethod
    def readout(output: np.ndarray) -> np.ndarray:
        output[output < THRESHOLD_N] = 0.
        return np.minimum(output, MAX_N)

    def sample(self, data: mj.MjData) -> np.ndarray:
        """After mj_step2. Do not select contacts by what a finger touched."""
        output = np.zeros((2, 33))
        wrench = np.empty(6)
        for i in range(data.ncon):
            c = data.contact[i]
            if not any(g in self.by_geom for g in c.geom):
                continue
            mj.mj_contactForce(self.model, data, i, wrench)
            self.project(output, c.geom, c.pos, c.frame[:3], wrench[0], data.xpos, data.xmat)
        return self.readout(output)


class WarpSkin(Dex3Skin):
    """CPU only, one world. For elliptic cones the first EFC entry is normal force."""
    def __init__(self, sim: object) -> None:
        super().__init__(sim.mj_model, 'robot/')  # ty: ignore[missing-attribute]
        if (self.model.opt.cone != mj.mjtCone.mjCONE_ELLIPTIC or sim.wp_device.is_cuda  # ty: ignore[missing-attribute]
                or sim.wp_data.nworld != 1):  # ty: ignore[missing-attribute]
            raise ValueError('Warp tactile adapter expects one CPU world with elliptic cones')
        self.data = sim.wp_data  # ty: ignore[missing-attribute]

    def read(self) -> np.ndarray:
        d = self.data
        output = np.zeros((2, 33))
        n = int(d.nacon.numpy()[0])
        c = d.contact
        geoms, addresses = c.geom.numpy(), c.efc_address.numpy()
        if n < 0 or n > len(geoms):
            raise RuntimeError('Invalid contact buffer')
        pos, frame = c.pos.numpy(), c.frame.numpy()
        forces = d.efc.force.numpy()[0]
        xpos, xmat = d.xpos.numpy()[0], d.xmat.numpy()[0]
        for i in range(n):
            addr = addresses[i, 0]
            if addr >= 0:
                self.project(output, geoms[i], pos[i], frame[i, 0], forces[addr], xpos, xmat)
        return self.readout(output)
