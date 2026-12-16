"""Minimal pinned mirror for the BareCell teacher, not a general MjData export.

The teacher reads only the latched sensor bus between step1 and step2. The
judge still consumes every reported contact and the actual solved EFC forces.
"""
from __future__ import annotations

from importlib import import_module

import mujoco as mj
import numpy as np


class TeacherIO:
    def __init__(self,sim,skin):
        wp = self.wp = import_module('warp')
        mw = import_module('mujoco_warp')
        mjw = import_module('mujoco_warp._src.io')
        self.rotations = mjw._quat_to_mat
        m,d = sim.mj_model,sim.wp_data
        if m.na or m.neq or m.nflex or m.nmocap or m.opt.cone!=mj.mjtCone.mjCONE_ELLIPTIC:
            raise ValueError('Teacher mirror requires a rigid elliptic station without activation or mocap')
        contact = import_module('mujoco_warp._src.types').ContactType
        self.exported = int(contact.CONSTRAINT | contact.PASSIVE)
        self.naconmax,self.njmax = d.naconmax,d.njmax
        self.storage = []
        self.passive = int(contact.PASSIVE)
        self.exclude_passive = mjw.CONTACT_EXCLUDE_PASSIVE
        def pinned(src):
            mirror = wp.empty_like(src,device='cpu',pinned=True)
            self.storage.append(mirror)
            return mirror
        def stage(keys):
            return {k:pinned(getattr(d,k)) for k in keys.split()}
        self.inputs = stage('qpos qvel qacc_warmstart time ctrl qfrc_applied xfrc_applied')
        self.feedback = stage('ctrl qfrc_applied xfrc_applied')
        self.before = stage('sensordata nacon nefc overflow')
        self.after = stage('sensordata nacon nefc overflow time qpos qvel qacc_warmstart qacc ctrl qfrc_applied '
                           'xfrc_applied xpos xquat site_xpos geom_xpos geom_xquat')
        self.contacts = {k:pinned(getattr(d.contact,k)) for k in 'type worldid geom dim dist pos frame adhesion friction efc_address'.split()}
        self.force = pinned(d.efc.force)
        self.touch = pinned(skin.projection.output)
        with import_module('mjlab.sim.sim')._suspend_gc(),wp.ScopedDevice(sim.wp_device):
            with wp.ScopedCapture() as first:
                for key,buf in self.inputs.items():
                    wp.copy(getattr(d,key),buf)
                mw.step1(sim.wp_model,d)
                for key,buf in self.before.items():
                    wp.copy(buf,getattr(d,key))
            with wp.ScopedCapture() as second:
                for key,buf in self.feedback.items():
                    wp.copy(getattr(d,key),buf)
                mw.step2(sim.wp_model,d)
                wp.copy(self.touch,skin.projection.project())
                for key,buf in self.after.items():
                    wp.copy(buf,getattr(d,key))
                for key,buf in self.contacts.items():
                    wp.copy(buf,getattr(d.contact,key))
                wp.copy(self.force,d.efc.force)
        self.first,self.second = first.graph,second.graph
        self.touch = self.touch.numpy().reshape(-1,2,33)
        self.force = self.force.numpy()
        for fields in (self.inputs,self.feedback,self.before,self.after,self.contacts):
            for k,buf in fields.items():
                fields[k] = buf.numpy()

    def _launch(self,graph,inputs,outputs,hosts):
        for key,buf in inputs.items():
            for i,host in enumerate(hosts):
                buf[i] = getattr(host,key)
        self.wp.capture_launch(graph)
        self.wp.synchronize_stream()
        if (outputs['nacon'][0]>self.naconmax or np.any(outputs['nefc']>self.njmax)
                or np.any(outputs['overflow'])):
            raise RuntimeError('Warp contact or constraint capacity exceeded')

    def begin(self,hosts):
        self._launch(self.first,self.inputs,self.before,hosts)
        for d,values in zip(hosts,self.before['sensordata'],strict=True):
            d.sensordata[:] = values

    def finish(self,models,hosts):
        self._launch(self.second,self.feedback,self.after,hosts)
        a,c = self.after,self.contacts
        n = int(a['nacon'][0])
        mask = (c['type'][:n]&self.exported)!=0
        for key in ('qpos','qvel','sensordata','qacc','qacc_warmstart'):
            if not np.isfinite(a[key]).all():
                raise FloatingPointError(f'Invalid Warp {key}')
        body_rot = self.rotations(a['xquat']).reshape(len(hosts),-1,9)
        for i,(m,d) in enumerate(zip(models,hosts,strict=True)):
            for key in ('qpos','qvel','qacc','qacc_warmstart','sensordata','ctrl','qfrc_applied','xfrc_applied',
                        'xpos','xquat','site_xpos','geom_xpos','geom_xquat'):
                getattr(d,key)[:] = a[key][i]
            d.time = a['time'][i]
            d.xmat[:] = body_rot[i]
            idx = np.flatnonzero(mask&(c['worldid'][:n]==i))
            ncon,nefc = len(idx),int(a['nefc'][i])
            if ncon!=d.ncon or nefc!=d.nefc:
                mj._functions._realloc_con_efc(d,ncon=ncon,nefc=nefc,nJ=nefc*m.nv)
            d.ncon,d.nefc = ncon,nefc
            points = d.contact
            for key in ('geom','dim','dist','pos','adhesion','friction'):
                getattr(points,key)[:] = c[key][idx]
            points.exclude[:] = np.where(c['type'][idx]&self.passive,self.exclude_passive,0)
            points.geom1[:] = points.geom[:,0]
            points.geom2[:] = points.geom[:,1]
            points.frame[:] = c['frame'][idx].reshape(-1,9)
            # MJWarp rows can be noncontiguous. Compact them exactly in contact
            # order for mj_contactForce; do not export an unused dense Jacobian.
            addr = c['efc_address'][idx]
            sizes = np.where(addr[:,0]>=0,points.dim,0)
            active = sizes>0
            points.efc_address[:] = np.where(active,np.cumsum(sizes)-sizes,-1)
            take = addr[np.arange(addr.shape[1])<sizes[:,None]]
            if len(take)>nefc or np.any((take<0)|(take>=nefc)):
                raise RuntimeError('Invalid contact force row')
            force = self.force[i,:nefc]
            if not np.isfinite(force).all():
                raise FloatingPointError('Nonfinite constraint forces')
            d.efc_force[:len(take)] = force[take]
        return self.touch
