"""Textured coffee surface for replay cameras. Granules are visual, not individual rigid bodies."""
import mujoco as mj
import numpy as np

from experiments.common.powder import XY


class GrainView:
    def __init__(self, renderer, powder):
        self.renderer, self.powder = renderer, powder
        rng = np.random.default_rng(413)
        # A persistent irregular lattice avoids shimmering in the replay.
        u, v = np.mgrid[-22:23, -22:23].reshape(2, -1)
        xy = .00165*np.column_stack((u+.5*(v % 2), v*.866))
        xy += rng.uniform(-.00016, .00016, xy.shape)
        self.xy = xy[np.linalg.norm(xy, axis=1) < .0284]
        d = np.linalg.norm(self.xy[:, None]-XY[None], axis=-1)
        w = np.exp(-(d/.013)**2)
        self.mix = w/w.sum(1, keepdims=True)
        self.noise = rng.uniform(-.0001, .0001, len(self.xy))
        colors = rng.uniform(.72, 1.27, (len(self.xy), 1))*[.265, .111, .049]
        self.colors = np.column_stack((colors, np.ones(len(colors)))).astype(np.float32)
        self.fill = 0.

    def update_scene(self, data, *, camera):
        self.renderer.update_scene(data, camera=camera)
        if self.fill <= 0:
            return
        scene = self.renderer.scene
        if len(self.xy)+1+scene.ngeom > scene.maxgeom:
            raise ValueError('Insufficient render capacity for coffee surface')
        basket = data.body('basket')
        heights = self.mix @ (self.powder.initial-self.powder.depth)
        top = -.023 + self.fill*(.023+heights.min())
        if top > .004:
            # The real wall tapers near the perforated base. Only widen the upper layer.
            geom = scene.geoms[scene.ngeom]
            middle = basket.xpos + basket.xmat.reshape(3, 3)[:, 2]*((top+.004)/2)
            mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_CYLINDER, np.array([.02965, (top-.004)/2, 0.]),
                            middle, basket.xmat, np.array([.235, .105, .043, 1.], dtype=np.float32))
            geom.category = mj.mjtCatBit.mjCAT_DECOR
            scene.ngeom += 1
        z = -.023 + self.fill*(.023+heights) + self.noise-.00024
        scale = np.clip(.92+.08*(top+.023)/.033, .92, 1.)
        pos = np.column_stack((self.xy*scale, z)) @ basket.xmat.reshape(3, 3).T + basket.xpos
        size = np.array([.0013, .0013, .00034])
        for p, rgba in zip(pos, self.colors, strict=True):
            geom = scene.geoms[scene.ngeom]
            mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_ELLIPSOID, size, p, basket.xmat, rgba)
            geom.specular, geom.castshadow = .04, 0
            geom.category = mj.mjtCatBit.mjCAT_DECOR
            scene.ngeom += 1

    def render(self):
        return self.renderer.render()
