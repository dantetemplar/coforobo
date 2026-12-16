"""One visible scene for Pi, H2 and external cameras. No annotations in camera inputs."""


from __future__ import annotations

import mujoco as mj
import numpy as np
from coforobo_h2.stereo import COLS, ROWS, StereoPair, capture

from coforobo.env.bed import DX, FLOOR, POINTS
from coforobo.env.granules import PITCH
from coforobo.scene.tools.portafilter import SCREEN_EDGE, SHOULDER

# Fit the outermost box *corner*, not just its centre, inside each bore.
# Leave 0.1 mm for the facets of the revolved wall and screen.
_BOX_HALF = DX*.48/.954
_GRID_RADIUS = np.linalg.norm(np.abs(POINTS)+_BOX_HALF, axis=1).max()
_BOTTOM_RADIUS = (SCREEN_EDGE[0]-.1)*.001
_UPPER_RADIUS = (SHOULDER[0]-.1)*.001
_SHOULDER_Z = SHOULDER[1]*.001


def falling_grounds(data: mj.MjData, height: np.ndarray, tick: int) -> np.ndarray:
    """Display particles in world coordinates, shared by 3D views and the replay cutaway."""
    basket = data.body('basket')
    spout = data.geom('spout').xpos-[0., 0., .005]
    local = basket.xmat.reshape(3, 3).T @ (spout-basket.xpos)
    z = height[np.argmin(np.sum((POINTS-local[:2])**2, axis=1))]
    i = np.arange(32)
    f = (i/32+tick*.0037) % 1
    return spout+np.column_stack((.002*np.cos(i*2.7), .002*np.sin(i*2.7), -f*(local[2]-z)))


def particle_frames(world: np.lib.npyio.NpzFile) -> list[np.ndarray] | None:
    """Read recorded world-space packets; only old datasets use synthetic flow."""
    if 'particle_offsets' not in world:
        return None
    cuts, grains = world['particle_offsets'], world['particles']
    if cuts[0] != 0 or cuts[-1] != len(grains) or np.any(np.diff(cuts) < 0) or grains.shape[1:] != (4,):
        raise ValueError('Invalid coffee particle snapshots')
    return np.split(grains, cuts[1:-1])


# A solver packet represents about 10 mg of grounds, not a single grain.
# Use a fixed texture bank: rendering another eye or replaying a frame must
# not consume simulation randomness or shuffle settled grounds.
FLECKS = 24


def _textures() -> np.ndarray:
    rng = np.random.default_rng(413)
    offsets = rng.uniform(-1., 1., (256, FLECKS, 3))
    offsets -= offsets.mean(axis=1, keepdims=True)
    return offsets


_TEXTURES = _textures()


def ground_flecks(packets: np.ndarray, capacity: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split xyzr packets into small box grains, retaining every packet's volume."""
    count = min(FLECKS, capacity//max(1, len(packets)))
    if count < 1:
        raise ValueError('Insufficient render capacity for coffee')
    xyz, radius = packets[:, :3], packets[:, 3:4]
    # Index by position, not packet order: the airborne prefix changes length.
    pattern = (np.rint(xyz*1000).astype(np.int64) @ [73, 151, 199]) % len(_TEXTURES)
    offsets = _TEXTURES[pattern, :count]
    if count < FLECKS:
        offsets -= offsets.mean(axis=1, keepdims=True)
    positions = xyz[:, None]+offsets*(radius*[1.9, 1.9, 2.8])[:, None]
    half = radius*(np.pi/(6*count))**(1/3)
    shades = pattern[:, None]+np.arange(count)*41
    return positions.reshape(-1, 3), np.repeat(half, count), shades.ravel()


def split_packets(packets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Granules.visible stores free flight first, then the snapped pile centres."""
    xy = packets[:, :2]
    # Recreate the solver's float64 grid before any snapshot downcast.
    snapped = (np.rint(xy.astype(float, copy=False)/PITCH)*PITCH).astype(xy.dtype, copy=False)
    airborne = np.flatnonzero((xy != snapped).any(axis=1))
    cut = int(airborne[-1])+1 if len(airborne) else 0
    return packets[:cut], packets[cut:]


def pile_boxes(packets: np.ndarray, capacity: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rebuild the solver's height map from settled xyzr, including old replays."""
    if not len(packets):
        return np.empty((0, 3)), np.empty((0, 3)), np.empty(0, dtype=int)
    xy, index = np.unique(packets[:, :2], axis=0, return_inverse=True)
    index = index.ravel()
    if len(xy) > capacity:
        raise ValueError('Insufficient render capacity for coffee')
    radius = packets[:, 3]
    base = np.full(len(xy), np.inf)
    np.minimum.at(base, index, packets[:, 2]-radius)
    depth = np.bincount(index, weights=(4*np.pi/3/PITCH**2)*radius**3)
    # Fine, fixed texture on the collection grid. The relief sums to zero
    # within each cell, so adding a layer never changes its total volume.
    side = min(3, int(np.sqrt(capacity//len(xy))))
    n = side**2
    pitch = PITCH/side
    axis = (np.arange(side)-(side-1)/2)*pitch
    offsets = np.stack(np.meshgrid(axis, axis), -1).reshape(n, 2)
    pattern = (np.rint(xy/PITCH).astype(np.int64) @ [73, 151]) % len(_TEXTURES)
    noise = _TEXTURES[pattern, :n]
    noise -= noise.mean(axis=1, keepdims=True)
    half = (depth[:, None]+noise[:, :, 2]*np.minimum(.0009, .45*depth[:, None])).ravel()/2
    size = np.full((len(half), 3), pitch/2)
    size[:, 2] = half
    pos = np.empty_like(size)
    pos[:, :2] = (xy[:, None]+offsets+noise[:, :, :2]*(pitch*.22)).reshape(-1, 2)
    pos[:, 2] = np.repeat(base, n)+half
    shades = (pattern[:, None]+np.arange(n)*41).ravel()
    return pos, size, shades


class SurfaceView:
    def __init__(self, renderer: mj.Renderer) -> None:
        self.renderer = renderer
        self.scene = renderer.scene
        self.fill = 0.
        self.shallow = False
        self.particles: np.ndarray | None = None
        self.height = np.full(len(POINTS), FLOOR)
        self.tick = 0
        rng = np.random.default_rng(128)
        self.colors = np.column_stack((rng.uniform(.74, 1.24, (len(POINTS), 1))*[.29, .135, .055],
                                       np.ones(len(POINTS)))).astype('f')

    def set(self, model: mj.MjModel, height: np.ndarray, fill: float, tick: int,
            particles: np.ndarray | None = None) -> None:
        self.height = height
        self.particles = particles
        self.tick, self.fill = tick, fill
        rim = model.geom('rim')
        self.shallow = rim.pos[2]+rim.size[2] < 0.
        model.geom('run_lamp').rgba[:3] = [1., .73, .04] if 0 < fill < 1 else [.08, .10, .09]
        # The column field itself covers the floor. Avoid a second, flat visible disk.
        model.geom('grounds').rgba[3] = 0.

    def update_scene(self, data: mj.MjData, *, camera: str | mj.MjvCamera) -> None:
        self.renderer.update_scene(data, camera=camera)
        if self.fill <= 0:
            return
        scene = self.scene
        basket = data.body('basket')
        r = basket.xmat.reshape(3, 3)
        if self.shallow:
            # Never widen a column that still reaches the narrow screen.
            # Only the portion above the shoulder can use the full bore.
            if self.height.min() > _SHOULDER_Z:
                if scene.ngeom >= scene.maxgeom:
                    raise ValueError('Insufficient render capacity')
                substrate = scene.geoms[scene.ngeom]
                mj.mjv_initGeom(substrate, mj.mjtGeom.mjGEOM_CYLINDER,
                                np.array([_BOTTOM_RADIUS, (_SHOULDER_Z-FLOOR)/2, 0.]),
                                basket.xpos+r[:, 2]*((_SHOULDER_Z+FLOOR)/2), basket.xmat, self.colors[0])
                scene.ngeom += 1
            else:
                self._columns(basket.xpos, r, FLOOR, np.minimum(self.height, _SHOULDER_Z), _BOTTOM_RADIUS)
            if self.height.max() > _SHOULDER_Z:
                self._columns(basket.xpos, r, _SHOULDER_Z, self.height, _UPPER_RADIUS)
        else:
            self._columns(basket.xpos, r, FLOOR, self.height, .954*_GRID_RADIUS)
        if self.particles is not None:
            packets = self.particles
        elif self.fill < 1:
            # Legacy recordings predate the free-flight solver.
            xyz = falling_grounds(data, self.height, self.tick)
            packets = np.column_stack((xyz, np.full(len(xyz), .0012)))
        else:
            return
        if not len(packets):
            return
        air, settled = split_packets(packets)
        if len(settled):
            capacity = scene.maxgeom-scene.ngeom-len(air)
            self._boxes(*pile_boxes(settled, capacity))
        if len(air):
            positions, half_sizes, shades = ground_flecks(air, scene.maxgeom-scene.ngeom)
            self._boxes(positions, np.repeat(half_sizes[:, None], 3, axis=1), shades)

    def _columns(self, origin: np.ndarray, rotation: np.ndarray, floor: float, top: np.ndarray,
                 radius: float) -> None:
        scene = self.scene
        half = np.maximum(0., top-floor)*.5
        if scene.ngeom+np.count_nonzero(half) > scene.maxgeom:
            raise ValueError('Insufficient render capacity')
        scale = radius/_GRID_RADIUS
        positions = origin+np.column_stack((POINTS*scale, floor+half)) @ rotation.T
        size = np.array([_BOX_HALF*scale, _BOX_HALF*scale, 0.])
        geoms, n = scene.geoms, scene.ngeom
        mat = rotation.ravel()
        for p, h, rgba in zip(positions, half, self.colors, strict=True):
            if h > 0:
                size[2] = h
                g = geoms[n]
                mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_BOX, size, p, mat, rgba)
                g.specular, g.castshadow = .04, 0
                n += 1
        scene.ngeom = n

    def _boxes(self, positions: np.ndarray, sizes: np.ndarray, shades: np.ndarray) -> None:
        scene = self.scene
        identity = np.eye(3).ravel()
        geoms = scene.geoms
        n = scene.ngeom
        colors = self.colors[shades % len(self.colors)]
        for p, box, rgba in zip(positions, sizes, colors, strict=True):
            g = geoms[n]
            mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_BOX, box, p, identity, rgba)
            g.specular, g.castshadow = .04, 0
            n += 1
        scene.ngeom = n

    def render(self) -> np.ndarray:
        return self.renderer.render()

    def close(self) -> None:
        self.renderer.close()


class Eyes:
    """Scratch MjData, never a forward pass on the live solver."""
    def __init__(self, model: mj.MjModel) -> None:
        self.model = model
        self.data = mj.MjData(model)
        self.view = SurfaceView(mj.Renderer(model, height=ROWS, width=COLS))

    def frame(self, qpos: np.ndarray, height: np.ndarray, dose: float, tick: int,
              particles: np.ndarray | None = None) -> StereoPair:
        self.view.set(self.model, height, dose, tick, particles)
        self.data.qpos[:] = qpos
        mj.mj_forward(self.model, self.data)
        return capture(self.view, self.data)

    def close(self) -> None:
        self.view.close()
