"""Conservative loose-volume transport. SI units; seven contact quadrature nodes, not DEM."""


from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import mujoco as mj
import numpy as np

from coforobo.env.powder import BORE, LIP, XY, Batch, Powder
from coforobo.physics import backend

if TYPE_CHECKING:
    from coforobo.env.granules import Granules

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
    grains: Granules | None = None
    dose_kg: float = .018

    def mass_budget(self) -> dict[str, float]:
        """Kilograms at the latest material step. Referee only, never a robot sensor."""
        air = 0. if self.grains is None else float(self.grains.weight.sum())
        return dict(dispensed=self.dose_kg*self.fill, basket=self.dose_kg*float(self.h.sum())/self.capacity,
                    airborne=self.dose_kg*air, spilled=self.dose_kg*self.lost)

    def particles(self) -> np.ndarray | None:
        """None selects the original renderer for archived column-only episodes."""
        return self.grains.visible() if self.grains is not None else None

    def __init__(self, batch: Batch, *, peaks: bool = True) -> None:
        super().__init__(batch)
        self.engine = backend()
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
        self.particle_frames: list[np.ndarray] = []
        self.bias = batch.slope*np.array([np.cos(batch.azimuth), np.sin(batch.azimuth)])

    def particle_log(self) -> dict[str, np.ndarray]:
        """Ragged particle exposures stored beside the 100 ms height snapshots."""
        if not self.particle_frames:
            return {}
        return dict(particle_offsets=np.cumsum([0, *map(len, self.particle_frames)]),
                    particles=np.concatenate(self.particle_frames))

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
        """Direct deposition for column-only unit tests/archives. Live scenes use integrate()."""
        if self.bound or not self.fill <= dose <= 1:
            raise ValueError('Invalid deposition')
        if dose > self.fill:
            self.deposit(dose-self.fill, np.asarray(offset))
            self.fill = dose
        self.relax(np.asarray(apparent), agitation)
        self.update_heights()
        self.check_balance(0.)

    def deposit(self, fraction: float, offset: np.ndarray) -> None:
        # Only captured material is spread; the kernel never pulls misses inside.
        centre = offset+self.bias
        profile = np.exp(-np.sum((POINTS-centre)**2, axis=1)/(2*.026**2))
        self.h += fraction*self.capacity*profile/profile.sum()

    def relax(self, apparent: np.ndarray, agitation: float, *,
              angular: np.ndarray | None = None, passes: int = 4) -> np.ndarray:
        """Conservative flux between columns. Return the loose volume leaving each rim cell."""
        normal = max(2., -apparent[2])
        slope = (.34-.30*np.clip((agitation-.25)/1.8, 0., 1.) if angular is None else
                 .46-.42*np.clip((agitation-.28)/.8, 0., 1.))
        if self.engine == 'mjlab':
            from coforobo.env.warp_material import workspace
            spill,flow = workspace().relax(self.h[None],apparent[None],slope,self.lip,
                                           None if angular is None else angular[None],passes)
            self.flow += float(flow[0]/self.capacity)
            if angular is None:
                self.lost += float(spill.sum()/self.capacity)
            return spill[0]
        drive = POINTS @ (apparent[:2]/normal)
        extra: float | np.ndarray = 0.
        if angular is not None:
            # Euler acceleration is non-conservative: evaluate it on edges,
            # not as a scalar potential at cell centres.
            extra = np.sum((angular[A]+angular[B])*(POINTS[B]-POINTS[A]), axis=1)/(2*normal)
        escaped = np.zeros(RIM.sum())
        for _ in range(passes):
            phi = self.h-drive
            delta = phi[A]-phi[B]+extra
            flux = .19*np.sign(delta)*np.maximum(0., np.abs(delta)-DX*slope)
            flux = np.clip(flux, -.24*self.h[B], .24*self.h[A])
            self.h += np.bincount(B, flux, len(self.h))-np.bincount(A, flux, len(self.h))
            self.flow += float(np.abs(flux).sum()/self.capacity)
            spill = .22*np.maximum(0., self.h[RIM]+FLOOR-self.lip-DX*.5*slope)
            self.h[RIM] -= spill
            escaped += spill
            if angular is None:
                self.lost += float(spill.sum()/self.capacity)
        return escaped

    def check_balance(self, airborne: float) -> None:
        total = self.h.sum()/self.capacity+self.lost+airborne
        if not np.isfinite(total) or float(np.min(self.h)) < 0 or abs(total-self.fill) > 1e-10:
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
        if tick % 10:
            return
        if self.grains is not None:
            self.grains.step(self, dose, xyz, rotation, chute)
            return
        if self.bound:
            return
        if hasattr(self, 'last'):
            velocity = (xyz-self.last)*100
            acc = (velocity-self.vel)*100
            self.vel = velocity
            if dose:
                gravity = rotation.T @ ([0., 0., -9.81]-acc)
                self.transport(dose, (rotation.T @ (chute-xyz))[:2], gravity, float(np.linalg.norm(acc[:2])))
        self.last = xyz.copy()

    def advance(self, forces: np.ndarray) -> np.ndarray:
        if forces.max() > 0:
            if self.fill < 1 or self.initial.min() <= .0106:
                raise ValueError('Press before sufficient deposition')
            self.bound = True
        return super().advance(forces)
