"""Free flight outside the coffee height field. SI units; weights are fractions of one dose.

A packet is a sample of a flux, not a rigid bean. The screen/bed absorbs captured
packets; spilled packets fall ballistically and settle on a coarse height map.
"""
from __future__ import annotations

import numpy as np

from coforobo.env.bed import POINTS, RIM, Bed

DT = .01
GRAVITY = np.array([0., 0., -9.81])
PITCH = .004
PACKETS = 1750  # five per 10 ms at 18 g / 3.5 s
RIM_XY = POINTS[RIM]
NEIGHBORS = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))


class Granules:
    def __init__(self, radius: float, volume: float, *, avalanche: bool = True) -> None:
        self.avalanche = avalanche
        self.radius = radius
        self.volume = volume
        self.xyz = np.empty((0, 3))
        self.velocity = np.empty((0, 3))
        self.weight = np.empty(0)
        self.incoming = np.empty(0, bool)
        self.piles: dict[tuple[int, int], float] = {}
        self.settled: list[tuple[float, float, float, float]] = []
        self.rng = np.random.default_rng(108)
        self.last: np.ndarray | None = None
        self.rotation = np.eye(3)
        self.omega = np.zeros(3)
        self.exit_speed = 0.
        self.rim_hits = 0
        self.tray = np.zeros(3)
        self.mat = np.array([.39, 0., 1.039])
        self.counter_z = 1.035
        self.nozzle = np.array([.001, 0., .019])  # relative to dose_target

    def visible(self) -> np.ndarray:
        """World-space x, y, z, radius. Empty differs from legacy synthetic flow."""
        radii = np.cbrt(self.weight*self.volume*.75/np.pi)
        air = np.column_stack((self.xyz, radii))
        if self.settled:
            return np.vstack((air, self.settled))
        return air

    def _emit(self, p: np.ndarray, v: np.ndarray, fraction: float, incoming: bool) -> None:
        self.xyz = np.vstack((self.xyz, p))
        self.velocity = np.vstack((self.velocity, v))
        self.weight = np.append(self.weight, np.full(len(p), fraction/len(p)))
        self.incoming = np.append(self.incoming, np.full(len(p), incoming))

    def _pour(self, amount: float, outlet: np.ndarray) -> None:
        n = max(1, round(PACKETS*amount))
        # Stagger emission within a step. Use a private deterministic stream,
        # independent of rendering, robot observation noise and training RNG.
        delay = (np.arange(n)/n)[:, None]*DT
        v = self.rng.normal(0., .055, (n, 3))
        v[:, 2] -= .68
        p = outlet-v*delay+.5*GRAVITY*delay**2
        p[:, :2] += self.rng.uniform(-.0025, .0025, (n, 2))
        self._emit(p, v-GRAVITY*delay, amount, True)

    def _floor(self, x: float, y: float) -> float:
        if abs(x-self.tray[0]) < .048 and abs(y-self.tray[1]) < .096:
            return float(self.tray[2])
        if abs(x-self.mat[0]) < .17 and abs(y-self.mat[1]) < .127:
            return float(self.mat[2])
        if .19 <= x <= .89 and abs(y) <= .62:
            return self.counter_z
        return 0.

    def _settle(self, index: int) -> None:
        # Downhill relaxation on the collection surface, without particle pairs.
        i, j = np.rint(self.xyz[index, :2]/PITCH).astype(int)
        for _ in range(24):
            candidates = [(self._floor((i+a)*PITCH, (j+b)*PITCH)+self.piles.get((i+a, j+b), 0.),
                           i+a, j+b) for a, b in NEIGHBORS]
            z, u, v = min(candidates)
            if candidates[0][0]-z <= .55*PITCH:
                break
            i, j = u, v
        base = self._floor(i*PITCH, j*PITCH)
        height = self.piles.get((i, j), 0.)
        volume = self.weight[index]*self.volume
        self.piles[i, j] = height+volume/PITCH**2
        radius = float(np.cbrt(.75*volume/np.pi))
        self.settled.append((i*PITCH, j*PITCH, base+height+radius, radius))

    def _fly(self, bed: Bed, centre: np.ndarray, rotation: np.ndarray) -> None:
        if bed.engine=='mjlab':
            from coforobo.env.warp_material import flight
            remove = flight(self,bed,centre,rotation,DT,GRAVITY)
        else:
            remove = self._reference_flight(bed,centre,rotation)
        self._collect(bed,remove)

    def _reference_flight(self, bed: Bed, centre: np.ndarray, rotation: np.ndarray) -> np.ndarray:
        previous = self.xyz.copy()
        self.xyz += self.velocity*DT+.5*GRAVITY*DT**2
        self.velocity += GRAVITY*DT
        remove = np.zeros(len(self.xyz), bool)
        if self.incoming.any():
            # Swept intersection in the moving basket frame. Use the actual
            # opening, not a normalized plume over the basket even on a miss.
            assert self.last is not None
            old = (previous-self.last) @ self.rotation
            local = (self.xyz-centre) @ rotation
            # Sweep to the aperture even if the mound grew past a particle
            # since the last sample. Only the inside can hit the higher mound.
            dz = old[:, 2]-local[:, 2]
            level = max(bed.lip, float(bed.initial.max()))
            ids = np.flatnonzero(self.incoming & (old[:, 2] >= bed.lip) & (local[:, 2] <= level) & (dz > 0))
            if len(ids):
                f = ((old[ids, 2]-level)/dz[ids]).clip(0, 1)
                xy = old[ids, :2]+f[:, None]*(local[ids, :2]-old[ids, :2])
                caught = np.linalg.norm(xy, axis=1) < self.radius
                if caught.any() and not bed.bound:
                    w = self.weight[ids[caught]]
                    bed.deposit(float(w.sum()), np.average(xy[caught], axis=0, weights=w))
                    remove[ids[caught]] = True
                lip = ids[~caught & (local[ids, 2] <= bed.lip)]
                f = (old[lip, 2]-bed.lip)/dz[lip]
                xy = old[lip, :2]+f[:, None]*(local[lip, :2]-old[lip, :2])
                r = np.linalg.norm(xy, axis=1)
                rim = (r >= self.radius) & (r <= .035)
                if rim.any():
                    # Inelastic deflection off the metal lip to the outside.
                    self.rim_hits += int(rim.sum())
                    direction = xy[rim]/r[rim, None] @ rotation[:, :2].T
                    self.xyz[lip[rim]] = centre+.035*direction+bed.lip*rotation[:, 2]
                    self.velocity[lip[rim]] = .24*direction+.12*rotation[:, 2]
                self.incoming[lip] = False
        return remove

    def _collect(self, bed: Bed, remove: np.ndarray) -> None:
        # Only particles near a collection surface need a terrain query.
        near = np.flatnonzero((self.xyz[:, 2] < self.tray[2]+.06) & ~remove)
        for i in near:
            x, y, z = self.xyz[i]
            key = (round(x/PITCH), round(y/PITCH))
            if z <= self._floor(x, y)+self.piles.get(key, 0.):
                self._settle(int(i))
                bed.lost += float(self.weight[i])
                remove[i] = True
        keep = ~remove
        self.xyz, self.velocity = self.xyz[keep], self.velocity[keep]
        self.weight, self.incoming = self.weight[keep], self.incoming[keep]

    def _spill(self, bed: Bed, volume: np.ndarray, xy: np.ndarray, centre: np.ndarray,
               rotation: np.ndarray, omega: np.ndarray, inverted: bool) -> None:
        total = float(volume.sum())
        if total <= 0:
            return
        fraction = total/bed.capacity
        n = max(1, round(PACKETS*fraction))
        # Stratified sampling conserves even sub-packet amounts of overflow.
        indices = np.searchsorted(np.cumsum(volume), (np.arange(n)+self.rng.random())*total/n)
        points = xy[indices].copy()
        if not inverted:
            points *= .036/np.linalg.norm(points, axis=1)[:, None]
        arm = points @ rotation[:, :2].T+bed.lip*rotation[:, 2]
        v = bed.vel+np.cross(omega, arm)+self.rng.normal(0., .042, arm.shape)
        v += self.exit_speed*rotation[:, 2] if inverted else 4.*arm
        self._emit(centre+arm, v, fraction, False)

    def step(self, bed: Bed, dose: float, centre: np.ndarray, rotation: np.ndarray, chute: np.ndarray) -> None:
        if not bed.fill <= dose <= 1:
            raise ValueError('Non-monotone or excessive grinder dose')
        if bed.bound and not len(self.weight) and dose == bed.fill:
            return
        if self.last is None:
            self.last, self.rotation = centre.copy(), rotation.copy()
        velocity = (centre-self.last)/DT
        acceleration = (velocity-bed.vel)/DT
        bed.vel = velocity
        skew = rotation @ self.rotation.T
        omega = (skew-skew.T)[[2, 0, 1], [1, 2, 0]]/(2*DT)
        alpha = (omega-self.omega)/DT
        if dose > bed.fill:
            self.tray = chute-[0., 0., .155-.0235]
            self._pour(dose-bed.fill, chute+self.nozzle)
            bed.fill = dose
        if len(self.weight):
            self._fly(bed, centre, rotation)
        if not bed.bound and bed.h.any():
            gravity = rotation.T @ (GRAVITY-acceleration)
            # Acceleration in the basket frame: Euler and centrifugal terms.
            w, dw = rotation.T @ omega, rotation.T @ alpha
            angular = POINTS @ (np.eye(2)*(w@w)-np.outer(w[:2], w[:2]))
            angular += dw[2]*np.column_stack((POINTS[:, 1], -POINTS[:, 0]))
            agitation = np.linalg.norm(acceleration[:2]) + np.max(np.abs(angular))
            # A local flux pass can reach only the next column. At steep tilts
            # four passes per tick leave the uphill half stuck until inversion.
            # Increase transport along the bed as gravity loads the side wall;
            # the same friction threshold still arrests a stable slope.
            passes = 4
            if self.avalanche:
                lateral = np.linalg.norm(rotation[2, :2])
                passes += round(48*np.clip((lateral-.1)/.5, 0., 1.))
            escaped = bed.relax(gravity, float(agitation), angular=angular, passes=passes)
            self._spill(bed, escaped, RIM_XY, centre, rotation, omega, False)
            # No support when effective gravity points out of the open face.
            # Drain a ballistic slice instead of leaving a horizontal field
            # glued to an upside-down screen. A pressed puck stays bound.
            if gravity[2] > 0:
                dz = self.exit_speed*DT+.5*gravity[2]*DT**2
                self.exit_speed += gravity[2]*DT
                released = np.minimum(bed.h, dz)
                bed.h -= released
                self._spill(bed, released, POINTS, centre, rotation, omega, True)
            else:
                self.exit_speed = 0.
            bed.update_heights()
        self.last, self.rotation, self.omega = centre.copy(), rotation.copy(), omega
        bed.check_balance(float(self.weight.sum()))
