"""Conservative loose-volume transport. SI units; seven contact quadrature nodes, not DEM."""


from __future__ import annotations

from collections.abc import Sequence

import mujoco as mj
import numpy as np

from coforobo.env.powder import BORE, LIP, XY, Batch, Powder

N = 32
FLOOR = -.02535
DX = 2*BORE/N
AXIS = DX*(np.arange(N)-(N-1)/2)
GRID = np.stack(np.meshgrid(AXIS, AXIS), -1)
MASK = np.linalg.norm(GRID, axis=-1) < BORE
POINTS = GRID[MASK]
INDEX = np.full((N, N), -1)
INDEX[MASK] = np.arange(len(POINTS))
EDGES = np.concatenate([np.stack([a[:, :-1], a[:, 1:]], -1).reshape(-1, 2) for a in (INDEX, INDEX.T)])
A, B = EDGES[EDGES.min(1) >= 0].T
RIM = np.bincount(np.r_[A, B]) < 4
# Smooth partition of unity. Distribute pressure from one rigid foot over local columns.
MIX = np.exp(-np.sum((POINTS[:, None]-XY)**2, axis=-1)/.010**2)
MIX /= MIX.sum(1, keepdims=True)
WEIGHTS = MIX.T / MIX.sum(0)[:, None]
ZONE = MIX.argmax(axis=1)


class Bed(Powder):
    lip = LIP

    def __init__(self, batch: Batch, *, peaks: bool = True) -> None:
        super().__init__(batch)
        self.peaks = peaks
        self.h = np.zeros(len(POINTS))  # loose-equivalent column thickness; unchanged by plastic strain
        self.capacity = (batch.loose-FLOOR)*len(POINTS)
        self.fill = self.lost = 0.
        self.bound = False
        self.depth = np.zeros(7)
        self.indentation = np.full(7, np.inf)
        self.initial = np.full(7, FLOOR)
        self.stroke = np.ones(7)
        self.vel = np.zeros(3)
        self.flow = 0.
        self.bias = batch.slope*np.array([np.cos(batch.azimuth), np.sin(batch.azimuth)])

    def install(self, spec: mj.MjSpec) -> None:
        super().install(spec)
        # Compile an envelope that also contains the tallest uncompressed sampling node.
        for i in range(7):
            spec.geom(f'bed_{i}').size[0] = .020 if self.peaks else .016
        spec.geom('grounds').size[0] = .0266

    def apply(self, model: mj.MjModel, fill: float) -> None:
        b = model.geom('bed_0').id
        sl = slice(b, b+7)
        z = self.initial-self.depth
        if z.max() > (.028 if self.peaks else .024):
            raise ValueError('Mound outside compiled contact envelope')
        model.geom_contype[sl] = np.where(z > .008, 4, 0)
        model.geom_size[sl, 0] = np.maximum(.00001, z-.008)
        face = model.geom('grounds')
        face.rgba[3] = float(self.fill > 0)
        face.size[1] = max(.00001, .5*(self.surface().min()-FLOOR)) if self.fill else .00001
        face.pos[2] = FLOOR+face.size[1]
        # Physical station lamp; rendered from both eyes. No signal in the sensor packet.
        model.geom('run_lamp').rgba[:3] = [1., .73, .04] if 0 < fill < 1 else [.08, .10, .09]

    def surface(self) -> np.ndarray:
        if not self.depth.any():
            return FLOOR+self.h
        # Progress at the seven force nodes drives irreversible cell settlement.
        progress = self.depth/self.stroke
        cell_fraction = progress[ZONE] if self.peaks else MIX @ progress
        return FLOOR+self.h - cell_fraction*np.maximum(0., FLOOR+self.h-.0106)

    def transport(self, dose: float, offset: Sequence[float] | np.ndarray,
                  apparent: Sequence[float] | np.ndarray, agitation: float) -> None:
        """One 10 ms finite-volume update. Offset and gravity are in the basket frame."""
        if self.bound or not self.fill <= dose <= 1:
            raise ValueError('Invalid deposition')
        if dose > self.fill:
            # A broad plume peaked along the actual chute axis, with a batch-specific bias.
            centre = np.asarray(offset)+self.bias
            profile = np.exp(-np.sum((POINTS-centre)**2, axis=1)/(2*.026**2))
            self.h += (dose-self.fill)*self.capacity*profile/profile.sum()
            self.fill = dose
        # Gravity in the comoving frame: potential per unit g. Above repose gradient,
        # finite volume flux moves loose grounds, never generates new material.
        tilt = np.asarray(apparent[:2])/max(2., -apparent[2])
        drive = POINTS @ tilt
        mobility = np.clip((agitation-.25)/1.8, 0., 1.)
        slope = .34-.30*mobility
        for _ in range(4):
            phi = self.h-drive
            delta = phi[A]-phi[B]
            flux = .19*np.sign(delta)*np.maximum(0., np.abs(delta)-DX*slope)
            flux = np.clip(flux, -.24*self.h[B], .24*self.h[A])
            self.h += np.bincount(B, flux, len(self.h))-np.bincount(A, flux, len(self.h))
            self.flow += float(np.abs(flux).sum()/self.capacity)
            spill = .22*np.maximum(0., self.h[RIM]+FLOOR-self.lip-DX*.5*slope)
            self.h[RIM] -= spill
            self.lost += float(spill.sum()/self.capacity)
        self.update_heights()
        if not np.isfinite(self.h).all() or float(np.min(self.h)) < 0 or abs(self.h.sum()/self.capacity+self.lost-dose) > 1e-10:
            raise ValueError('Material conservation failure')

    def update_heights(self) -> None:
        if self.peaks:
            # The first grain under the face, not the zone average, sets onset.
            # Every column in that zone shares its plastic strain, so the top of
            # the visible material stays at initial-depth throughout compression.
            self.initial = np.full(7, FLOOR)
            np.maximum.at(self.initial, ZONE, self.h+FLOOR)
        else:
            self.initial = WEIGHTS @ self.h + FLOOR
        self.stroke = np.maximum(.0001, self.initial-.0106)

    def integrate(self, tick: int, dose: float, xyz: np.ndarray, rotation: np.ndarray, chute: np.ndarray) -> None:
        if tick % 10 or self.bound:
            return
        if hasattr(self, 'last'):
            velocity = (xyz-self.last)*100
            acc = (velocity-self.vel)*100
            self.vel = velocity
            if dose:
                gravity = rotation.T @ ([0., 0., -9.81]-acc)
                self.transport(dose, (rotation.T @ (chute-xyz))[:2], gravity, np.linalg.norm(acc[:2]))
        self.last = xyz.copy()

    def advance(self, forces: np.ndarray) -> np.ndarray:
        if forces.max() > 0:
            if self.fill < 1 or self.initial.min() <= .0106:
                raise ValueError('Press before sufficient deposition')
            self.bound = True
        return super().advance(forces)
