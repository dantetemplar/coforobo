"""One visible scene for Pi, H2 and external cameras. No annotations in camera inputs."""


from __future__ import annotations

import mujoco as mj
import numpy as np
from coforobo_h2.stereo import COLS, EYES, ROWS, StereoPair, capture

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


class CoffeeSurface:
    """One geometry source for both Warp BVH and reference mjvScene rendering."""
    def __init__(self) -> None:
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

    def shapes(self, data, capacity):
        """Yield batches of (type, position, half-size, orientation, rgba)."""
        if self.fill <= 0:
            return
        basket = data.body('basket')
        r = basket.xmat.reshape(3,3)
        layers = []
        if self.shallow:
            if self.height.min() > _SHOULDER_Z:
                pos = basket.xpos+r[:,2]*((_SHOULDER_Z+FLOOR)/2)
                size = np.array([_BOTTOM_RADIUS,(_SHOULDER_Z-FLOOR)/2,0.])
                capacity -= 1
                if capacity < 0:
                    raise ValueError('Insufficient render capacity')
                yield mj.mjtGeom.mjGEOM_CYLINDER,pos[None],size[None],r,self.colors[:1]
            else:
                layers.append((FLOOR,np.minimum(self.height,_SHOULDER_Z),_BOTTOM_RADIUS))
            if self.height.max() > _SHOULDER_Z:
                layers.append((_SHOULDER_Z,self.height,_UPPER_RADIUS))
        else:
            layers.append((FLOOR,self.height,.954*_GRID_RADIUS))
        for floor,top,radius in layers:
            half = np.maximum(0.,top-floor)*.5
            mask = half>0
            capacity -= int(mask.sum())
            if capacity < 0:
                raise ValueError('Insufficient render capacity')
            scale = radius/_GRID_RADIUS
            pos = basket.xpos+np.column_stack((POINTS*scale,floor+half)) @ r.T
            sizes = np.full((len(half),3),_BOX_HALF*scale)
            sizes[:,2] = half
            yield mj.mjtGeom.mjGEOM_BOX,pos[mask],sizes[mask],r,self.colors[mask]
        if self.particles is not None:
            packets = self.particles
        elif self.fill < 1:
            xyz = falling_grounds(data,self.height,self.tick)
            packets = np.column_stack((xyz,np.full(len(xyz),.0012)))
        else:
            return
        if not len(packets):
            return
        air,settled = split_packets(packets)
        if len(settled):
            pos,sizes,shades = pile_boxes(settled,capacity-len(air))
            capacity -= len(pos)
            yield mj.mjtGeom.mjGEOM_BOX,pos,sizes,np.eye(3),self.colors[shades % len(self.colors)]
        if len(air):
            pos,half,shades = ground_flecks(air,capacity)
            yield mj.mjtGeom.mjGEOM_BOX,pos,np.repeat(half[:,None],3,1),np.eye(3),self.colors[shades % len(self.colors)]


class SurfaceView(CoffeeSurface):
    def __init__(self, renderer: mj.Renderer) -> None:
        super().__init__()
        self.renderer = renderer
        self.scene = renderer.scene

    def update_scene(self, data: mj.MjData, *, camera: str | mj.MjvCamera) -> None:
        self.renderer.update_scene(data,camera=camera)
        scene = self.scene
        for kind,positions,sizes,rotation,colors in self.shapes(data,scene.maxgeom-scene.ngeom):
            for p,size,rgba in zip(positions,sizes,colors,strict=True):
                g = scene.geoms[scene.ngeom]
                mj.mjv_initGeom(g,kind,size,p,rotation.ravel(),rgba)
                g.specular,g.castshadow = .04,0
                scene.ngeom += 1

    def render(self) -> np.ndarray:
        return self.renderer.render()

    def close(self) -> None:
        self.renderer.close()


def render_backend():
    import os

    from coforobo.physics import backend
    name = os.environ.get('COFOROBO_RENDER','warp' if backend()=='mjlab' else 'egl')
    if name not in ('warp','egl'):
        raise ValueError('Expected COFOROBO_RENDER=warp|egl')
    return name


def head_renderer(model):
    if render_backend()=='egl':
        return SurfaceView(mj.Renderer(model,height=ROWS,width=COLS))
    from types import SimpleNamespace

    from coforobo.perception.warp_stereo import WarpStereo
    ids = [model.camera(name).id for name in EYES]
    geometry = SimpleNamespace(rh=ROWS,rw=COLS,fovy=model.cam_fovy[ids])
    return WarpStereo(model,ids,model.cam_quat[ids],geometry)


class Eyes:
    """Scratch MjData, never a forward pass on the live solver."""
    def __init__(self, model: mj.MjModel) -> None:
        self.model = model
        self.data = mj.MjData(model)
        self.view = head_renderer(model)

    def frame(self, qpos: np.ndarray, height: np.ndarray, dose: float, tick: int,
              particles: np.ndarray | None = None) -> StereoPair:
        self.view.set(self.model, height, dose, tick, particles)
        self.data.qpos[:] = qpos
        mj.mj_forward(self.model, self.data)
        if isinstance(self.view,SurfaceView):
            return capture(self.view,self.data)
        rgb = self.view.capture(qpos,height,dose,tick,particles)
        cameras = [self.data.camera(name) for name in EYES]
        origins = np.stack([cam.xpos for cam in cameras])
        rotations = np.stack([cam.xmat.reshape(3,3) for cam in cameras])*[1,-1,-1]
        return StereoPair(rgb.cpu().numpy(),origins,rotations)

    def simulator_depth_mm(self) -> np.ndarray:
        """Privileged left-eye Z from the preceding frame; not part of StereoPair."""
        from coforobo.perception.ground_truth import depth_mm
        if isinstance(self.view,SurfaceView):
            self.view.update_scene(self.data,camera=EYES[0])
            self.view.renderer.enable_depth_rendering()
            try:
                z = self.view.render()
            finally:
                self.view.renderer.disable_depth_rendering()
        else:
            z = self.view.last_depth()
        return depth_mm(z,self.model.stat.extent*self.model.vis.map.zfar)

    def close(self) -> None:
        self.view.close()
