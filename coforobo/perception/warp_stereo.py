"""Ray-cast H2 exposures including moving coffee, on a private render-only BVH."""
from copy import copy
from importlib import import_module
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import torch

from coforobo.physics import simulation
from coforobo.rendering import CoffeeSurface


class WarpStereo(CoffeeSurface):
    """The extra boxes belong only to the renderer, never to the contact model."""
    def __init__(self, model, ids, quats, geometry):
        super().__init__()
        self.wp = import_module('warp')
        self.mw = import_module('mujoco_warp')
        self.model = m = copy(model)
        if m.nflex:
            raise ValueError('H2 dynamic render overlay does not support flex bodies')
        m.cam_quat[ids] = quats
        m.cam_fovy[ids] = geometry.fovy
        self.has_coffee = mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,'run_lamp')>=0
        if self.has_coffee:
            m.geom('grounds').group = 5
        self.ids = ids
        self.sim = simulation(m,1,render_only=True)
        self.device = self.sim.wp_device
        self.order = [sorted(ids).index(i) for i in ids]
        self.shape = (len(ids),geometry.rh,geometry.rw)
        self.data = mj.MjData(m)
        self.capacity = 0
        with self.wp.ScopedDevice(self.device):
            self.rc = self.mw.create_render_context(m,nworld=1,cam_res=(geometry.rw,geometry.rh),
                        cam_active=[i in ids for i in range(m.ncam)],render_rgb=True,render_depth=True,
                        render_seg=True,use_shadows=False,backend='warp')
            self.empty_rc = self.rc
            self.rc = copy(self.empty_rc)
            self.rc.group_root = self.wp.zeros_like(self.empty_rc.group_root)
            self.visible = self.rc.enabled_geom_ids.numpy().copy()
            self.m = copy(self.sim.wp_model)
            self.d = copy(self.sim.wp_data)

    def _allocate(self, count):
        # Reserve one permanent cylinder for the lower shoulder; the remaining
        # slots hold boxes. An unused slot is outside the camera clip volume.
        wp,model,rc = self.wp,self.model,self.rc
        n = model.ngeom
        self.capacity = k = max(1024,1 << (count-1).bit_length())
        self.pos = np.zeros((n+k,3),np.float32)
        self.quat = np.zeros((n+k,4),np.float32)
        self.quat[:,0] = 1.
        self.size = np.vstack((model.geom_size,np.full((k,3),.00001))).astype('f')
        self.geom_colors = np.vstack((model.geom_rgba,np.zeros((k,4)))).astype('f')
        types = np.r_[model.geom_type,int(mj.mjtGeom.mjGEOM_CYLINDER),np.full(k-1,int(mj.mjtGeom.mjGEOM_BOX))]
        assets = np.r_[model.geom_dataid,np.full(k,-1)]
        self.m.geom_type = wp.array(types,dtype=int)
        self.m.geom_dataid = wp.array(assets[None],dtype=int)
        self.m.geom_matid = wp.array(np.r_[model.geom_matid,np.full(k,-1)][None],dtype=int)
        self.m.geom_size = wp.empty((1,n+k),dtype=wp.vec3)
        self.m.geom_rgba = wp.empty((1,n+k),dtype=wp.vec4)
        self.d.geom_xpos = wp.empty((1,n+k),dtype=wp.vec3)
        self.d.geom_xquat = wp.empty((1,n+k),dtype=wp.quat)
        rc.geom_ray_types = tuple(sorted(set(rc.geom_ray_types) | set(map(int,types[n:]))))
        rc.enabled_geom_ids = wp.array(np.r_[self.visible,np.arange(n,n+k)],dtype=int)
        rc.bvh_ngeom = len(self.visible)+k
        rc.lower = wp.zeros(rc.bvh_ngeom,dtype=wp.vec3)
        rc.upper = wp.zeros_like(rc.lower)
        rc.group = wp.zeros(rc.bvh_ngeom,dtype=int)
        self.layout = SimpleNamespace(geom_type=types,geom_dataid=assets,geom_size=self.size,
                       flex_vertadr=model.flex_vertadr,flex_vertnum=model.flex_vertnum,
                       flex_edge=model.flex_edge,flex_radius=model.flex_radius)

    def _overlay(self):
        model,wp = self.model,self.wp
        n = model.ngeom
        shapes = list(self.shapes(self.data,10000-len(self.visible)))
        count = 1+sum(len(pos) for kind,pos,*_ in shapes if kind==mj.mjtGeom.mjGEOM_BOX)
        rebuild = count>self.capacity
        if rebuild:
            self._allocate(count)
        self.pos[n:] = [0.,0.,-100.]
        self.geom_colors[n:] = 0.
        self.geom_colors[:n] = model.geom_rgba
        start = n+1
        for kind,pos,size,rotation,rgba in shapes:
            q = np.empty(4)
            mj.mju_mat2Quat(q,rotation.ravel())
            if kind==mj.mjtGeom.mjGEOM_CYLINDER:
                span = slice(n,n+1)
            else:
                span = slice(start,start+len(pos))
                start += len(pos)
            self.pos[span],self.size[span],self.quat[span],self.geom_colors[span] = pos,size,q,rgba
        self.m.geom_size.assign(self.size[None])
        self.m.geom_rgba.assign(self.geom_colors[None])
        self.d.geom_xpos.assign(self.pos[None])
        self.d.geom_xquat.assign(self.quat[None])
        wp.copy(self.d.geom_xpos,self.sim.wp_data.geom_xpos,count=n)
        wp.copy(self.d.geom_xquat,self.sim.wp_data.geom_xquat,count=n)
        if rebuild:
            # MJWarp 4.1's public refit API does not resize a scene BVH.
            bvh = import_module('mujoco_warp._src.bvh')
            d = SimpleNamespace(geom_xpos=self.d.geom_xpos.numpy()[0],geom_xquat=self.d.geom_xquat.numpy()[0],
                                flexvert_xpos=self.data.flexvert_xpos)
            # This private builder reads only the arrays above, not MjModel pointers.
            bvh.build_scene_bvh(self.layout,d,self.rc,1)  # ty: ignore[invalid-argument-type]

    def capture(self,qpos,height,dose,tick,particles,kind=None,*,lamp=None):
        wp,mw = self.wp,self.mw
        if self.has_coffee:
            self.set(self.model,height,dose,tick,particles)
            if lamp is not None:
                self.model.geom('run_lamp').rgba[:] = lamp
        elif dose:
            raise ValueError('This camera has no coffee surface')
        with wp.ScopedDevice(self.device):
            m,d = self.sim.wp_model,self.sim.wp_data
            d.qpos.assign(np.asarray(qpos,dtype='f')[None])
            mw.kinematics(m,d)
            mw.com_pos(m,d)
            mw.camlight(m,d)
            if dose:
                self.data.qpos[:] = qpos
                mj.mj_kinematics(self.model,self.data)
                if particles is None and dose<1:
                    # Legacy synthetic plume needs the world-space spout.
                    self.data.geom('spout').xpos[:] = d.geom_xpos.numpy()[0,self.model.geom('spout').id]
                self._overlay()
                m,d,rc = self.m,self.d,self.rc
            else:
                m.geom_rgba.assign(self.model.geom_rgba.astype('f')[None])
                rc = self.empty_rc
            mw.refit_bvh(m,d,rc)
            mw.render(m,d,rc)
            if kind=='depth':
                return [self.rc.depth_data.numpy().reshape(self.shape)[self.order[0]].copy()]
            if kind=='segmentation':
                seg = self.rc.seg_data.numpy().reshape(*self.shape,2)[self.order[0]].copy()
                seg[seg[:,:,0]>=self.model.ngeom] = -1
                return [seg]
            if self.device.is_cuda:
                wp.synchronize_stream()
            packed = wp.to_torch(self.rc.rgb_data).view(torch.int32).reshape(self.shape)
            rgb = torch.stack([((packed>>i)&255).byte() for i in (16,8,0)],dim=-1)
            return rgb[self.order[:1] if kind else self.order]

    def last_depth(self):
        """Left optical Z from the same exposure as capture(), before sensor noise."""
        with self.wp.ScopedDevice(self.device):
            return self.rc.depth_data.numpy().reshape(self.shape)[self.order[0]].copy()

    def update_scene(self,data,*,camera):
        # RendererLike compatibility for H2 pinhole capture and lamp probes.
        self._eye = self.ids.index(data.model.camera(camera).id)
        self._pose = data.qpos
        self._lamp = data.model.geom('run_lamp').rgba if self.has_coffee else None

    def render(self):
        rgb = self.capture(self._pose,self.height,self.fill,self.tick,self.particles,lamp=self._lamp)
        return rgb[self._eye].cpu().numpy()

    def close(self):
        for name in ('rc','empty_rc','m','d','sim'):
            self.__dict__.pop(name,None)
