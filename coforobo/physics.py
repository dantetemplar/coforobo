"""Simulation boundary shared by the station, teachers, replay and grip trials.

Native is the historical reference. The mjlab runtime owns the Warp model/data;
MjData on the host is a mirror for existing controllers, contact judges and logs.
"""
from __future__ import annotations

import os
from contextlib import nullcontext
from copy import copy
from importlib import import_module

import mujoco as mj
import numpy as np


def backend() -> str:
    name = os.environ.get('COFOROBO_SIM', 'native')
    if name not in ('native', 'mjlab'):
        raise ValueError(f'Unsupported COFOROBO_SIM={name!r}; use mjlab or native')
    return name


def simulation(model: mj.MjModel, worlds: int, device: str | None = None):
    """Use the compiled station's options, not mjlab's 2 ms pyramidal defaults."""
    if worlds < 1:
        raise ValueError('Expected at least one world')
    lab = import_module('mjlab.sim')
    torch = import_module('torch')
    if device is None:
        device = os.environ.get('COFOROBO_DEVICE') or ('cuda:0' if torch.cuda.is_available() else 'cpu')
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('mjlab CUDA needs CUDA-enabled PyTorch; use the cu128 extra')
    if mj.__version__.startswith('3.11.') and getattr(model, 'flg_adhesion', False):
        raise ValueError('Warp 3.11 cannot represent adhesive contacts')
    o = model.opt
    opts = lab.MujocoCfg(
        timestep=o.timestep, gravity=tuple(o.gravity), impratio=o.impratio,
        integrator=mj.mjtIntegrator(o.integrator).name.split('_')[-1].lower(),
        cone=mj.mjtCone(o.cone).name.split('_')[-1].lower(),
        solver=mj.mjtSolver(o.solver).name.split('_')[-1].lower(),
        jacobian=mj.mjtJacobian(o.jacobian).name.split('_')[-1].lower(),
        iterations=o.iterations, tolerance=o.tolerance, ls_iterations=o.ls_iterations,
        ls_tolerance=o.ls_tolerance, ccd_iterations=o.ccd_iterations)
    if opts.integrator not in ('euler','implicitfast'):
        raise ValueError(f'Unsupported mjlab split integrator: {opts.integrator}')
    cfg_type = lab.SimulationCfg
    if os.environ.get('COFOROBO_WARP_DETERMINISTIC') == '1':
        class DeterministicCfg(lab.SimulationCfg):
            def apply_wp_opt(self, wp_opt):
                super().apply_wp_opt(wp_opt)
                if not hasattr(wp_opt, 'deterministic'):
                    raise RuntimeError('Deterministic replay requires MuJoCo Warp 4.1')
                # Must be set before mjlab captures the step and reset graphs.
                wp_opt.deterministic = True
        cfg_type = DeterministicCfg
    cfg = cfg_type(mujoco=opts, nconmax=256, njmax=1024)
    return lab.Simulation(num_envs=worlds, cfg=cfg, model=copy(model), device=device)


def check_capacity(data) -> None:
    # get_data_into truncates overflow. Never let a truncated contact list pass the audit.
    if (data.nacon.numpy()[0] > data.naconmax or np.any(data.nefc.numpy() > data.njmax)
            or np.any(data.overflow.numpy())):
        raise RuntimeError('Warp contact or constraint capacity exceeded')


class Worlds:
    """Batched independent mjlab worlds for recorded controls and grasp trials.

    This is the fast path: no per-tick MjData conversion. Only stationary model
    parameters are supported; use SplitStep for changing material properties.
    """
    def __init__(self, model: mj.MjModel, count: int, device: str | None = None):
        if model.na or model.nhistory or model.nplugin:
            raise ValueError('Replay requires stateless actuators without history or plugins')
        self.sim = simulation(model,count,device)
        self.wp = import_module('warp')
        d = self.sim.wp_data
        convert = self.wp.to_torch
        self.qpos, self.qvel = convert(d.qpos), convert(d.qvel)
        self.ctrl, self.xfrc_applied = convert(d.ctrl), convert(d.xfrc_applied)
        self.time, self.sensordata = convert(d.time), convert(d.sensordata)
        self.nefc, self.nacon = convert(d.nefc), convert(d.nacon)
        self.overflow = convert(d.overflow)

    def rollout(self, state: np.ndarray, commands: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
        """FULLPHYSICS states; commands are CTRL optionally followed by XFRC_APPLIED."""
        torch = import_module('torch')
        m = self.sim.mj_model
        n = self.sim.num_envs
        if (state.shape != (n,1+m.nq+m.nv) or commands.ndim!=3 or commands.shape[0]!=n
                or commands.shape[1]<1 or commands.shape[2] not in (m.nu,m.nu+6*m.nbody)):
            raise ValueError('Invalid batched replay shape')
        if not np.isfinite(state).all() or not np.isfinite(commands).all():
            raise ValueError('Nonfinite reset or command')
        device = self.qpos.device
        with self.wp.ScopedDevice(self.sim.wp_device):
            if self.sim.wp_device.is_cuda:
                self.wp.synchronize_device()
            self.sim.reset()
            if self.sim.wp_device.is_cuda:
                self.wp.synchronize_device()
            initial, controls = [torch.as_tensor(x,device=device,dtype=torch.float32) for x in (state,commands)]
            self.time.copy_(initial[:,0])
            self.qpos.copy_(initial[:,1:1+m.nq])
            self.qvel.copy_(initial[:,1+m.nq:])
            out = initial.new_empty(n,len(controls[0]),initial.shape[-1])
            sensors = initial.new_empty(n,len(controls[0]),m.nsensordata)
            overflow = torch.zeros((),device=device,dtype=torch.bool)
            d = self.sim.wp_data
            stream = (self.wp.ScopedStream(self.wp.stream_from_torch(torch.cuda.current_stream(device)))
                      if device.type=='cuda' else nullcontext())
            with stream:
                for i,control in enumerate(controls.unbind(1)):
                    self.ctrl.copy_(control[:,:m.nu])
                    if control.shape[1]>m.nu:
                        self.xfrc_applied.copy_(control[:,m.nu:].reshape(n,m.nbody,6))
                    self.sim.step()
                    overflow.logical_or_((self.nacon[0]>d.naconmax) | (self.nefc>d.njmax).any()
                                         | self.overflow.any())
                    out[:,i,0] = self.time
                    out[:,i,1:1+m.nq] = self.qpos
                    out[:,i,1+m.nq:] = self.qvel
                    sensors[:,i] = self.sensordata
            if overflow.item():
                raise RuntimeError('Warp replay contact or constraint capacity exceeded')
            if not torch.isfinite(out).all() or not torch.isfinite(sensors).all():
                raise FloatingPointError('Nonfinite batched simulation')
            return out.cpu().numpy(),sensors.cpu().numpy()


class SplitStep:
    """One host-controlled world. The controller runs between Warp step1 and step2."""
    def __init__(self, name: str | None = None):
        self.name = name if name is not None else backend()
        if self.name not in ('native', 'mjlab'):
            raise ValueError(self.name)
        self.sim = None
        self._active = None
        self._fields: dict[str, np.ndarray] = {}

    def __deepcopy__(self, memo):
        # Teacher branches copy host state, never CUDA graphs or their pointers.
        return SplitStep(self.name)

    def _prepare(self, m):
        # Warp prefilters collision pairs on upload. Rebuild on coffee pressure
        # node activation/deactivation; updating only geom_contype would be wrong.
        if (self.sim is None or self._model is not m or
                not np.array_equal(m.geom_contype, self._types) or
                not np.array_equal(m.geom_conaffinity, self._affinity)):
            self.wp = import_module('warp')
            self.mw = import_module('mujoco_warp')
            self.sim = simulation(m, 1)
            self._export = self.sim.wp_data
            if self.mw.__version__.startswith('4.1.'):
                # 4.1's get_data_into assumes compact island indices even when
                # the solver has padded the rows. The controller does not use
                # solver islands. Omit their bookkeeping only on the host mirror,
                # never change solver buffers, contacts, forces or constraints.
                self._export = copy(self.sim.wp_data)
                self._export.nisland = self.wp.zeros_like(self.sim.wp_data.nisland)
                self._export.nidof = self.wp.zeros_like(self.sim.wp_data.nidof)
            self._model = m
            self._types = m.geom_contype.copy()
            self._affinity = m.geom_conaffinity.copy()
            self._fields = {key: getattr(m,key).copy() for key in (
                'geom_size','geom_pos','body_mass','body_ipos','body_inertia')}
        return self.sim

    @staticmethod
    def _upload(target, value):
        if not target.size:
            return
        if target.device.is_cpu:
            target.numpy()[0] = value
        else:
            target.assign(np.asarray(value, dtype=np.float32)[None])

    def begin(self, m: mj.MjModel, d: mj.MjData) -> None:
        if self.name == 'native':
            mj.mj_step1(m, d)
            return
        sim = self._prepare(m)
        data = sim.wp_data
        with self.wp.ScopedDevice(sim.wp_device):
            for key, previous in self._fields.items():
                value = getattr(m,key)
                if not np.array_equal(value, previous):
                    self._upload(getattr(sim.wp_model,key), value)
                    previous[:] = value
            for key in ('qpos','qvel','qacc_warmstart','act','time','ctrl','qfrc_applied','xfrc_applied'):
                self._upload(getattr(data,key), getattr(d,key))
            self.mw.step1(sim.wp_model,data)
            check_capacity(data)
            # Position/velocity sensors and bias must be current before PD control.
            for key in ('sensordata','qfrc_bias','xpos','xmat','xquat','xanchor','xaxis','subtree_com',
                        'geom_xpos','geom_xmat','site_xpos','site_xmat','cdof','cvel'):
                host = getattr(d,key)
                if not host.size:
                    continue
                if key.endswith('xmat') and not hasattr(data,key):
                    # Warp 4.1 stores orientations as wxyz quaternions only.
                    quats = key.removesuffix('xmat')+'xquat'
                    values = getattr(d,quats)
                    values[:] = getattr(data,quats).numpy()[0]
                    for mat,quat in zip(host,values,strict=True):
                        mj.mju_quat2Mat(mat,quat)
                else:
                    host[:] = getattr(data,key).numpy()[0].reshape(host.shape)
        self._active = d

    def finish(self, m: mj.MjModel, d: mj.MjData) -> None:
        if self.name == 'native':
            mj.mj_step2(m,d)
            return
        sim = self.sim
        if sim is None or self._active is not d or self._model is not m:
            raise RuntimeError('Warp step2 requires matching step1')
        self._active = None
        with self.wp.ScopedDevice(sim.wp_device):
            for key in ('ctrl','qfrc_applied','xfrc_applied'):
                self._upload(getattr(sim.wp_data,key), getattr(d,key))
            self.mw.step2(sim.wp_model,sim.wp_data)
            check_capacity(sim.wp_data)
            self.mw.get_data_into(d,m,self._export)
            # MJWarp 3.11 leaves these fields uninitialized after reallocating
            # contacts. mj_contactForce subtracts adhesion even for dry contacts.
            if d.ncon:
                if self.mw.__version__.startswith('3.11.'):
                    d.contact.adhesion[:] = 0.
                    d.contact.exclude[:] = (d.contact.efc_address < 0)
                d.contact.geom1[:] = d.contact.geom[:, 0]
                d.contact.geom2[:] = d.contact.geom[:, 1]
        if not all(np.isfinite(a).all() for a in (d.qpos,d.qvel,d.qacc,d.sensordata,d.efc_force)):
            raise FloatingPointError('Nonfinite Warp state, sensors or contact forces')
