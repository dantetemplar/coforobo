"""Calibrated RGB-D renderers for recorded poses, empty basket only."""
from __future__ import annotations

import mujoco as mj
import numpy as np

from coforobo.perception.stereo_rgbd import EYES, FOCAL


def configure(model, g):
    # Rectified left camera; do not apply the intermediate fisheye render rotation.
    camera = model.camera(EYES[0])
    rotation = np.empty(9)
    mj.mju_quat2Mat(rotation, camera.quat)
    flip = np.diag([1., -1., -1.])
    mj.mju_mat2Quat(camera.quat, (rotation.reshape(3,3) @ flip @ g.R @ flip).ravel())
    model.cam_fovy[camera.id] = np.degrees(2*np.arctan(g.height/(2*FOCAL)))
    # Match SurfaceView.set for empty-basket prefixes. Warp does not consume mjvScene.
    model.geom('run_lamp').rgba[:3] = [.08, .10, .09]
    model.geom('grounds').group = 5
    return camera.id


def intrinsics(g, width, height):
    # Warp's principal point is a signed displacement from sensor centre, not
    # an absolute pixel coordinate. Let Warp construct its own tiled ray table.
    return (FOCAL*width/g.width, FOCAL*height/g.height,
            ((g.width-1)/2-g.cx)*width/g.width, (g.cy-(g.height-1)/2)*height/g.height)


class EGLCamera:
    def __init__(self, model, g, width, height):
        self.model = model
        self.data = mj.MjData(model)
        self.camid = configure(model,g)
        self.g = g
        self.renderer = mj.Renderer(model, height=height, width=width)
        self.aspect = width/height

    def frame(self, q):
        self.data.qpos[:] = q
        mj.mj_forward(self.model,self.data)
        r = self.renderer
        r.update_scene(self.data, camera=self.camid)
        # MuJoCo uses the viewport aspect for horizontal extent. Set the vertical
        # extent from the horizontal FOV, then compensate for the aspect below.
        for c in r.scene.camera:
            unit = c.frustum_near/FOCAL
            c.frustum_center = ((self.g.width-1)/2-self.g.cx)*unit
            c.frustum_top = self.g.width*unit/(2*self.aspect)
            c.frustum_bottom = -c.frustum_top
        rgb = r.render()
        r.enable_depth_rendering()
        try:
            z = r.render()
        finally:
            r.disable_depth_rendering()
        return rgb,z

    def close(self):
        self.renderer.close()


class WarpCamera:
    def __init__(self, model, g, width, height, batch):
        from copy import copy

        import mujoco_warp as mw
        import warp as wp

        from coforobo.physics import backend, simulation

        model = copy(model)
        self.mw, self.wp = mw, wp
        self.shape = (batch, height, width)
        camid = configure(model,g)
        model.cam_sensorsize[camid] = (width, height)
        model.cam_intrinsic[camid] = intrinsics(g, width, height)
        # 3.11 starts rays at the camera origin, inside the H2 head shell,
        # and includes transparent collision-only shapes in the render BVH.
        # Restrict only the offline render copy, never the plant's model.
        if mw.__version__.startswith('3.11.'):
            hidden = (model.geom_bodyid==model.cam_bodyid[camid]) | (model.geom_rgba[:,3]==0)
            model.geom_group[hidden] = 5
        self.sim = None
        if backend() == 'mjlab':
            self.sim = simulation(model, batch)
            self.m, self.d = self.sim.wp_model, self.sim.wp_data
        else:
            self.m = mw.put_model(model)
            self.d = mw.make_data(model, nworld=batch, nconmax=1, njmax=1)
        # A boolean camera mask works with both Warp 3.11 and 4.1.
        with wp.ScopedDevice(self.d.qpos.device):
            self.rc = mw.create_render_context(model, nworld=batch, cam_res=(width,height),
                                               cam_active=[i == camid for i in range(model.ncam)],
                                               render_rgb=True, render_depth=True,
                                               render_seg=False, use_shadows=False)

    def render(self):
        with self.wp.ScopedDevice(self.d.qpos.device):
            self.mw.kinematics(self.m,self.d)
            self.mw.com_pos(self.m,self.d)
            self.mw.camlight(self.m,self.d)
            self.mw.refit_bvh(self.m,self.d,self.rc)
            self.mw.render(self.m,self.d,self.rc)

    def tensors(self):
        # Output metric optical Z, not get_depth()'s clipped display buffer.
        # Depth aliases the Warp buffer until the next render.
        import torch
        packed = self.wp.to_torch(self.rc.rgb_data).view(torch.int32).reshape(self.shape)
        rgb = torch.stack([((packed >> i) & 255).byte() for i in (16,8,0)], dim=-1)
        z = self.wp.to_torch(self.rc.depth_data).reshape(self.shape)
        return rgb, z

    def read(self):
        rgb, z = self.tensors()
        return rgb.cpu().numpy(), z.cpu().numpy()
