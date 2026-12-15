"""One visible scene for Pi, H2 and external cameras. No annotations in camera inputs."""


from __future__ import annotations

import mujoco as mj
import numpy as np
from coforobo_h2.stereo import COLS, ROWS, StereoPair, capture

from coforobo.env.bed import DX, FLOOR, POINTS


class SurfaceView:
    def __init__(self, renderer: mj.Renderer) -> None:
        self.renderer = renderer
        self.scene = renderer.scene
        self.fill = 0.
        self.height = np.full(len(POINTS), FLOOR)
        self.tick = 0
        rng = np.random.default_rng(128)
        self.colors = np.column_stack((rng.uniform(.74, 1.24, (len(POINTS), 1))*[.29, .135, .055],
                                       np.ones(len(POINTS)))).astype('f')

    def set(self, model: mj.MjModel, height: np.ndarray, fill: float, tick: int) -> None:
        self.height = height
        self.tick, self.fill = tick, fill
        rim = model.geom('rim')
        self.shallow = rim.pos[2]+rim.size[2] < 0.
        model.geom('run_lamp').rgba[:3] = [1., .73, .04] if 0 < fill < 1 else [.08, .10, .09]
        # The column field itself covers the floor. Avoid a second, flat visible disk.
        model.geom('grounds').rgba[3] = 0.

    def update_scene(self, data: mj.MjData, *, camera: str) -> None:
        self.renderer.update_scene(data, camera=camera)
        if self.fill <= 0:
            return
        scene = self.scene
        if len(POINTS)+32+scene.ngeom >= scene.maxgeom:
            raise ValueError('Insufficient render capacity')
        basket = data.body('basket')
        r = basket.xmat.reshape(3, 3)
        floor = FLOOR
        taper = .954
        if getattr(self, 'shallow', False):
            # Keep the lower material inside the rounded wall, not outside
            # the perforated screen. This changes neither top heights nor contact.
            if self.height.min() > -.0218:
                floor = -.0218
                substrate = scene.geoms[scene.ngeom]
                mj.mjv_initGeom(substrate, mj.mjtGeom.mjGEOM_CYLINDER,
                                np.array([.0267, (floor-FLOOR)/2, 0.]),
                                basket.xpos+r[:, 2]*((floor+FLOOR)/2), basket.xmat, self.colors[0])
                scene.ngeom += 1
            else:
                taper = .86
        half = np.maximum(0., (self.height-floor)*.5)
        positions = basket.xpos+np.column_stack((POINTS*taper, floor+half)) @ r.T
        size = np.array([DX*.48, DX*.48, 0.])*min(1., taper/.954)
        for p, h, rgba in zip(positions, half, self.colors, strict=True):
            if h > 0:
                size[2] = h
                g = scene.geoms[scene.ngeom]
                mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_BOX, size, p, basket.xmat, rgba)
                g.specular, g.castshadow = .04, 0
                scene.ngeom += 1
        if self.fill < 1:
            # Visible falling grounds between the spout and the local mound.
            spout = data.geom('spout').xpos-[0., 0., .005]
            local = r.T @ (spout-basket.xpos)
            z = self.height[np.argmin(np.sum((POINTS-local[:2])**2, axis=1))]
            for i in range(32):
                f = (i/32+self.tick*.0037) % 1
                p = spout+[.002*np.cos(i*2.7), .002*np.sin(i*2.7), -f*(local[2]-z)]
                g = scene.geoms[scene.ngeom]
                mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_ELLIPSOID, np.array([.001, .001, .0016]), p,
                                np.eye(3).ravel(), self.colors[i])
                scene.ngeom += 1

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

    def frame(self, qpos: np.ndarray, height: np.ndarray, dose: float, tick: int) -> StereoPair:
        self.view.set(self.model, height, dose, tick)
        self.data.qpos[:] = qpos
        mj.mj_forward(self.model, self.data)
        return capture(self.view, self.data)

    def close(self) -> None:
        self.view.close()
