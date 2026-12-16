"""Cooperative lockstep for synchronous BareCell teachers on one Warp device.

Each teacher owns its MjModel, MjData, judge, feedback, material and trace. Only
step1/step2 and tactile projection are batched. No other thread touches CUDA.
"""
from __future__ import annotations

from collections import defaultdict

import mujoco as mj
import numpy as np
from greenlet import getcurrent, greenlet

from coforobo.control.dex3 import WarpSkin
from coforobo.physics import SplitStep, backend, check_capacity, simulation

# Domain.draw and drives.apply vary these solver fields between compiled scenes.
_STATIC = ('actuator_gainprm','actuator_biasprm','geom_friction','geom_solref','body_pos',
           'body_invweight0','dof_invweight0','qpos0','qpos_spring')
_DYNAMIC = ('geom_size','geom_pos','body_mass','body_ipos','body_inertia')
# Rendering-only differences and MuJoCo host caches. MJWarp 4.1 only reads the
# unbatched dof_length for sleep, which is prohibited here.
_HOST_ONLY = ('geom_rgba','mat_rgba','light_diffuse','light_poscom0','dof_length','dof_M0','bvh_aabb')


def _check_models(models):
    first = models[0]
    if first.opt.enableflags & mj.mjtEnableBit.mjENBL_SLEEP:
        raise ValueError('Batched station requires sleep disabled')
    for model in models[1:]:
        if first.names!=model.names or str(first.opt)!=str(model.opt):
            raise ValueError('Incompatible station topology or solver options')
        for key in dir(first):
            if key in _STATIC+_DYNAMIC+_HOST_ONLY:
                continue
            value = getattr(first,key)
            if isinstance(value,np.ndarray) and not np.array_equal(value,getattr(model,key)):
                raise ValueError(f'Unsupported variation in station field: {key}')


def _upload(target,hosts,key):
    if not target.size:
        return
    values = np.asarray([getattr(host,key) for host in hosts],dtype='f')
    if target.device.is_cpu:
        target.numpy()[:] = values
    else:
        target.assign(values)


class _Group(SplitStep):
    def __init__(self, models, *, teacher_io=False):
        super().__init__('mjlab')
        self.models = models
        _check_models(models)
        self._prepare(models[0])
        self.skin = WarpSkin(self.sim,prefix='')
        self.teacher_io = None
        if teacher_io:
            from coforobo.teacher.warp_io import TeacherIO
            if not self._graphs:
                raise ValueError('Teacher mirror requires CUDA graphs')
            self.teacher_io = TeacherIO(self.sim,self.skin)
        self.previous = {key:np.stack([getattr(m,key) for m in models]) for key in _DYNAMIC}

    def _create_simulation(self,m):
        sim = simulation(m,len(self.models),deterministic=self.deterministic)
        if len(self.models)>1:
            sim.expand_model_fields(_STATIC+_DYNAMIC)
            for key in _STATIC+_DYNAMIC:
                _upload(getattr(sim.wp_model,key),self.models,key)
            # As in MJWarp put_data: immobile geoms are never recomputed by
            # step1. Tiling world zero would put every mat at the same pose.
            initial = [mj.MjData(model) for model in self.models]
            for model,d in zip(self.models,initial,strict=True):
                mj.mj_kinematics(model,d)
            for key in ('geom_xpos','geom_xquat'):
                _upload(getattr(sim.wp_data,key),initial,key)
        return sim

    def _launch(self,name):
        assert self.sim is not None
        if self._graphs:
            self.wp.capture_launch(self._graphs[name])
        else:
            getattr(self.mw,name)(self.sim.wp_model,self.sim.wp_data)

    def advance(self,lanes):
        sim = self.sim
        assert sim is not None
        data = sim.wp_data
        hosts = [lane.data for lane in lanes]
        with self.wp.ScopedDevice(sim.wp_device):
            for key,previous in self.previous.items():
                if any(not np.array_equal(getattr(m,key),previous[i]) for i,m in enumerate(self.models)):
                    _upload(getattr(sim.wp_model,key),self.models,key)
                    for i,m in enumerate(self.models):
                        previous[i] = getattr(m,key)
            if self.teacher_io is not None:
                self.teacher_io.begin(hosts)
            else:
                for key in ('qpos','qvel','qacc_warmstart','act','time','ctrl','qfrc_applied','xfrc_applied'):
                    _upload(getattr(data,key),hosts,key)
                self._launch('step1')
                check_capacity(data)
                self._read_begin(data,hosts)
        # Let the original controller compute feedback, including applied forces.
        for lane in lanes:
            if lane.resume()!='finish':
                raise RuntimeError('Controller exited between step1 and step2')
        with self.wp.ScopedDevice(sim.wp_device):
            if self.teacher_io is not None:
                touch = self.teacher_io.finish(self.models,hosts)
            else:
                for key in ('ctrl','qfrc_applied','xfrc_applied'):
                    _upload(getattr(data,key),hosts,key)
                self._launch('step2')
                export = self._mirror.fetch() if self._mirror is not None else self._export
                check_capacity(export)
                touch = self.skin.projection.project().numpy().reshape(len(lanes),2,33)
                for i,host in enumerate(hosts):
                    self._read_finish(self.mw,export,self.models[i],host,i)
            for i,lane in enumerate(lanes):
                lane.touch = touch[i].copy()
                lane.widths[len(lanes)] += 1


class Lane(SplitStep):
    """Suspend one synchronous controller only at the two solver boundaries."""
    def __init__(self,worker,task):
        super().__init__('mjlab')
        self.widths = defaultdict(int)
        self.owner = getcurrent()
        self.worker = greenlet(lambda: worker(task,self))
        self.result = None
        self.touch = None

    def __deepcopy__(self,memo):
        # A teacher resumes its own branches sequentially from host checkpoints.
        return self

    def provenance(self):
        return dict(super().provenance(),worlds_by_tick=dict(self.widths))

    def begin(self,m,d):
        self.model,self.data = m,d
        self.touch = None
        self.owner.switch('begin')

    def finish(self,m,d):
        if self.model is not m or self.data is not d:
            raise RuntimeError('Mismatched batched data')
        self.owner.switch('finish')

    def tactile(self,skin,data):
        if self.touch is None or self.data is not data:
            raise RuntimeError('No tactile latch for this world')
        return self.touch

    def resume(self):
        value = self.worker.switch()
        if self.worker.dead:
            self.result = value
            return 'done'
        return value


def run_lockstep(worker,tasks,*,teacher_io=False):
    """Drive independent teachers to termination, regrouping on collision changes."""
    if backend()!='mjlab' or not tasks:
        raise ValueError('Expected non-empty mjlab batch')
    lanes = [Lane(worker,t) for t in tasks]
    cache = {}
    while True:
        groups = defaultdict(list)
        for lane in lanes:
            if lane.worker.dead or lane.resume()=='done':
                continue
            m = lane.model
            # MJWarp prefilters pairs at upload. Never combine different sets of
            # active coffee patches or let an old graph reference changed pairs.
            groups[m.geom_contype.tobytes(),m.geom_conaffinity.tobytes()].append(lane)
        if not groups:
            break
        next_cache = {}
        for topology,group in groups.items():
            models = [lane.model for lane in group]
            key = topology,tuple(map(id,models))
            solver = cache.get(key) or _Group(models,teacher_io=teacher_io)
            solver.advance(group)
            next_cache[key] = solver
        cache = next_cache
    return [(lane.result,dict(lane.widths)) for lane in lanes]
