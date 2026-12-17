"""Simulation boundary shared by the station, teachers, replay and grip trials.

Native is the historical reference. The mjlab runtime owns the Warp model/data;
MjData on the host is a mirror for existing controllers, contact judges and logs.
"""
from __future__ import annotations

import os
from contextlib import nullcontext
from copy import copy
from importlib import import_module
from typing import Literal, cast

import mujoco as mj
import numpy as np


def backend() -> str:
    name = os.environ.get('COFOROBO_SIM', 'mjlab')
    if name not in ('native', 'mjlab'):
        raise ValueError(f'Unsupported COFOROBO_SIM={name!r}; use mjlab or native')
    return name


def device_name() -> str:
    device = os.environ.get('COFOROBO_DEVICE', 'cuda:0')
    if device != 'cpu' and not (device.startswith('cuda:') and device[5:].isdigit()):
        raise ValueError('COFOROBO_DEVICE must be cpu or cuda:N')
    return device


def policy_device() -> str:
    return device_name() if backend() == 'mjlab' else 'cpu'


def simulation_pool(workers: int):
    """One simulation owner per GPU. CPU reference jobs can use a process per worker."""
    from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
    from multiprocessing import get_context
    if workers < 1:
        raise ValueError('Expected positive worker count')
    if policy_device().startswith('cuda'):
        # Never fork a CUDA context. Independent host-driven branches are
        # serialized here; homogeneous batches use Worlds instead.
        return ThreadPoolExecutor(max_workers=1,thread_name_prefix='mjlab')
    return ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn'))


def simulation(model: mj.MjModel, worlds: int, device: str | None = None, *, deterministic: bool | None = None,
               render_only: bool = False, archive_probe_42: bool = False):
    """Use the compiled station's options, not mjlab's 2 ms pyramidal defaults."""
    if worlds < 1:
        raise ValueError('Expected at least one world')
    device = device if device is not None else device_name()
    try:
        torch = import_module('torch')
        lab = import_module('mjlab.sim')
        mw = import_module('mujoco_warp')
    except ModuleNotFoundError as exc:
        raise RuntimeError('Run make mjlab-install and use .venv/bin/python') from exc
    required = '4.2.0' if archive_probe_42 else '4.1.0'
    if mj.__version__ != required or mw.__version__ != required:
        raise RuntimeError(f'Expected matching MuJoCo and mujoco-warp {required}')
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; make mjlab-install or explicitly set COFOROBO_DEVICE=cpu')
    o = model.opt
    opts = lab.MujocoCfg(
        timestep=o.timestep, gravity=tuple(o.gravity), impratio=o.impratio,
        integrator=cast(Literal['euler','implicitfast'], mj.mjtIntegrator(o.integrator).name.split('_')[-1].lower()),
        cone=cast(Literal['pyramidal','elliptic'], mj.mjtCone(o.cone).name.split('_')[-1].lower()),
        solver=cast(Literal['newton','cg','pgs'], mj.mjtSolver(o.solver).name.split('_')[-1].lower()),
        jacobian=cast(Literal['auto','dense','sparse'], mj.mjtJacobian(o.jacobian).name.split('_')[-1].lower()),
        iterations=o.iterations, tolerance=o.tolerance, ls_iterations=o.ls_iterations,
        ls_tolerance=o.ls_tolerance, ccd_iterations=o.ccd_iterations)
    if opts.integrator not in ('euler','implicitfast'):
        raise ValueError(f'Unsupported mjlab split integrator: {opts.integrator}')
    cfg_type = lab.SimulationCfg
    if deterministic is None:
        deterministic = os.environ.get('COFOROBO_WARP_DETERMINISTIC') == '1'
    if deterministic:
        class DeterministicCfg(lab.SimulationCfg):
            def apply_wp_opt(self, wp_opt):
                super().apply_wp_opt(wp_opt)
                if not hasattr(wp_opt, 'deterministic'):
                    raise RuntimeError('Deterministic replay requires MuJoCo Warp 4.1')
                # Must be set before mjlab captures the step and reset graphs.
                wp_opt.deterministic = True
        cfg_type = DeterministicCfg
    sim_type = lab.Simulation
    if render_only:
        class RenderSimulation(lab.Simulation):
            # Rendering only calls kinematics/camlight. Do not spend minutes
            # compiling the collision solver. Initial model upload still needs
            # capacity for contacts already present in the reset pose.
            def _should_use_cuda_graph(self):
                return False

            def step(self):
                raise RuntimeError('Cannot integrate a render-only model')
        sim_type = RenderSimulation
    cfg = cfg_type(mujoco=opts, nconmax=256, njmax=1024)
    return sim_type(num_envs=worlds, cfg=cfg, model=copy(model), device=device)


def check_capacity(data) -> None:
    # get_data_into truncates overflow. Never let a truncated contact list pass the audit.
    if (data.nacon.numpy()[0] > data.naconmax or np.any(data.nefc.numpy() > data.njmax)
            or np.any(data.overflow.numpy())):
        raise RuntimeError('Warp contact or constraint capacity exceeded')


def _split_graphs(sim, wp, mw):
    if not sim.use_cuda_graph:
        return {}
    graphs = {}
    with import_module('mjlab.sim.sim')._suspend_gc(), wp.ScopedDevice(sim.wp_device):
        for part in ('step1','step2'):
            with wp.ScopedCapture() as capture:
                getattr(mw,part)(sim.wp_model,sim.wp_data)
            graphs[part] = capture.graph
    return graphs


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
        tensors = [torch.as_tensor(x, device=self.qpos.device, dtype=torch.float32) for x in (state,commands)]
        out, sensors = self.rollout_tensors(*tensors)
        return out.cpu().numpy(),sensors.cpu().numpy()

    def rollout_tensors(self, state, commands):
        """Device-to-device replay. Return independent state and sensor histories, not aliases."""
        return self._run(state,commands,None,0)

    def rollout_policy(self,state,policy,ticks: int):
        """Fixed material H2 rollout. The policy sees only batched robot sensors.

        Inputs are q, dq, tau, imu and touch in SDK order. Returns position
        targets in actuator order at 1 kHz. No simulated object pose or forces.
        """
        if ticks < 1 or not callable(policy):
            raise ValueError('Expected positive tick count and callable policy')
        if not hasattr(self,'_feedback'):
            from coforobo.control.warp_feedback import DeviceFeedback
            self._feedback = DeviceFeedback(self)
        with import_module('torch').inference_mode():
            return self._run(state,None,policy,ticks)

    def _run(self,state,commands,policy,ticks):
        torch = import_module('torch')
        for value in ((state,commands) if commands is not None else (state,)):
            if value.device != self.qpos.device or value.dtype != torch.float32 or value.requires_grad:
                raise ValueError('Expected detached float32 tensors on the simulation device')
        m = self.sim.mj_model
        n = self.sim.num_envs
        if state.shape != (n,1+m.nq+m.nv):
            raise ValueError('Invalid batched reset shape')
        if commands is not None:
            if (commands.ndim!=3 or commands.shape[0]!=n or commands.shape[1]<1
                    or commands.shape[2] not in (m.nu,m.nu+6*m.nbody)):
                raise ValueError('Invalid batched replay shape')
            ticks = commands.shape[1]
        if not torch.isfinite(state).all() or (commands is not None and not torch.isfinite(commands).all()):
            raise ValueError('Nonfinite reset or command')
        device = self.qpos.device
        with self.wp.ScopedDevice(self.sim.wp_device):
            if self.sim.wp_device.is_cuda:
                self.wp.synchronize_device()
            self.sim.reset()
            if self.sim.wp_device.is_cuda:
                self.wp.synchronize_device()
            initial, controls = state, commands
            self.time.copy_(initial[:,0])
            self.qpos.copy_(initial[:,1:1+m.nq])
            self.qvel.copy_(initial[:,1+m.nq:])
            out = initial.new_empty(n,ticks,initial.shape[-1])
            sensors = initial.new_empty(n,ticks,m.nsensordata)
            overflow = torch.zeros((),device=device,dtype=torch.bool)
            d = self.sim.wp_data
            stream = (self.wp.ScopedStream(self.wp.stream_from_torch(torch.cuda.current_stream(device)))
                      if device.type=='cuda' else nullcontext())
            with stream:
                if controls is None:
                    self._feedback.reset()
                for i in range(ticks):
                    if controls is None:
                        self._feedback.step(policy,overflow)
                    else:
                        control = controls[:,i]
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
                raise RuntimeError('Warp replay contact/constraint overflow or nonfinite policy command')
            if not torch.isfinite(out).all() or not torch.isfinite(sensors).all():
                raise FloatingPointError('Nonfinite batched simulation')
            return out,sensors


class _PinnedExport:
    """Capture the host mirror transfers once instead of syncing per .numpy() call.

    This is a shallow copy of the *export* view. Unstaged arrays continue to
    use MJWarp's normal exporter. The graph never writes to the solver data.
    """
    def __init__(self, wp, data):
        self.wp = wp
        self.data = copy(data)
        self.data.contact = copy(data.contact)
        self.data.efc = copy(data.efc)
        self.transfers = []
        for group, fields in (
            (self.data, 'nacon nefc overflow ne nf nl nisland nidof solver_niter time energy qpos qvel '
             'act qacc_warmstart ctrl qfrc_applied xfrc_applied eq_active mocap_pos mocap_quat qacc '
             'act_dot xpos xquat xipos xiquat xanchor xaxis geom_xpos geom_xquat site_xpos site_xquat '
             'cam_xpos cam_xmat light_xpos light_xdir subtree_com cdof cinert actuator_length '
             'moment_rownnz moment_rowadr moment_colind actuator_moment crb qLDiagInv actuator_velocity '
             'cvel cdof_dot qfrc_bias qfrc_spring qfrc_damper qfrc_gravcomp qfrc_fluid qfrc_adhesion '
             'qfrc_passive subtree_linvel subtree_angmom actuator_force qfrc_actuator qfrc_smooth '
             'qacc_smooth qfrc_constraint qfrc_inverse M qLD cacc cfrc_int cfrc_ext sensordata '
             'tree_asleep tree_awake body_awake'),
            (self.data.contact, 'worldid type dim efc_address dist pos frame includemargin friction solref '
             'solreffriction solimp adhesion surfacevel geom flex elem vert'),
            (self.data.efc, 'J J_rownnz J_rowadr J_colind type id pos margin D vel aref frictionloss state force'),
        ):
            for name in fields.split():
                src = getattr(group,name,None)
                if not isinstance(src,wp.array) or not src.size or not src.is_contiguous:
                    continue
                dest = wp.empty_like(src,device='cpu',pinned=True)
                setattr(group,name,dest)
                self.transfers.append((dest,src))
        with wp.ScopedCapture() as capture:
            for dest,src in self.transfers:
                wp.copy(dest,src)
        self.graph = capture.graph

    def fetch(self):
        self.wp.capture_launch(self.graph)
        self.wp.synchronize_stream()
        return self.data


class SplitStep:
    """One host-controlled world. The controller runs between Warp step1 and step2."""
    def __init__(self, name: str | None = None, *, deterministic: bool | None = None):
        self.deterministic = (os.environ.get('COFOROBO_WARP_DETERMINISTIC')=='1'
                              if deterministic is None else deterministic)
        self.name = name if name is not None else backend()
        if self.name not in ('native', 'mjlab'):
            raise ValueError(self.name)
        self.sim = None
        self._active = None
        self._fields: dict[str, np.ndarray] = {}

    def provenance(self) -> dict:
        """Record the actual solver, not just the host MuJoCo bindings."""
        from importlib.metadata import version
        if self.name == 'native':
            return dict(engine='native',device='cpu',mujoco=mj.__version__)
        import hashlib
        from pathlib import Path

        kernel = import_module('mujoco_warp._src.collision_gjk')
        digest = hashlib.sha256(Path(kernel.__file__).read_bytes()).hexdigest()
        # Preserve the exact replay identity of historical stock 4.1 recordings.
        stock = 'c4d3227521bd3478949d72bd075dad1b8f58a1d048d3699324a866984c18fa58'
        extra = {} if digest==stock else {'collision_gjk_sha256':digest}
        convex = import_module('mujoco_warp._src.collision_convex')
        convex_hash = hashlib.sha256(Path(convex.__file__).read_bytes()).hexdigest()
        if convex_hash!='b6709650a1149d9884d27caea38c9acbc0578b8279b6bb4e940acbd5eb5ea9a8':
            extra['collision_convex_sha256'] = convex_hash
            from coforobo.packed_ccd import PACKED
            if convex_hash==PACKED['collision_convex']:
                core = import_module('mujoco_warp._src.collision_core')
                extra['collision_core_sha256'] = hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest()
                if extra['collision_core_sha256']!=PACKED['collision_core']:
                    raise RuntimeError('Incomplete packed CCD overlay')
        return dict(engine='mjlab',device=str(self.sim.wp_device) if self.sim else device_name(),**extra,
                    mujoco=mj.__version__,mjlab=version('mjlab'),warp=version('warp-lang'),
                    mujoco_warp=version('mujoco-warp'),
                    deterministic=self.deterministic)

    def __deepcopy__(self, memo):
        # Teacher branches copy host state, never CUDA graphs or their pointers.
        return SplitStep(self.name,deterministic=self.deterministic)

    def _create_simulation(self, m):
        return simulation(m,1,deterministic=self.deterministic)

    def _prepare(self, m):
        # Warp prefilters collision pairs on upload. Rebuild on coffee pressure
        # node activation/deactivation; updating only geom_contype would be wrong.
        if (self.sim is None or self._model is not m or
                not np.array_equal(m.geom_contype, self._types) or
                not np.array_equal(m.geom_conaffinity, self._affinity)):
            self.sim = self._create_simulation(m)
            self.wp = import_module('warp')
            self.mw = import_module('mujoco_warp')
            self._skin = None
            self._graphs = _split_graphs(self.sim,self.wp,self.mw)
            self._export = self.sim.wp_data
            if self.mw.__version__ in ('4.1.0','4.2.0'):
                # 4.1's get_data_into assumes compact island indices even when
                # the solver has padded the rows. The controller does not use
                # solver islands. Omit their bookkeeping only on the host mirror,
                # never change solver buffers, contacts, forces or constraints.
                self._export = copy(self.sim.wp_data)
                self._export.nisland = self.wp.zeros_like(self.sim.wp_data.nisland)
                self._export.nidof = self.wp.zeros_like(self.sim.wp_data.nidof)
            self._mirror = None
            if self._graphs and os.environ.get('COFOROBO_PINNED_EXPORT','1')=='1':
                with import_module('mjlab.sim.sim')._suspend_gc(), self.wp.ScopedDevice(self.sim.wp_device):
                    self._mirror = _PinnedExport(self.wp,self._export)
            self._model = m
            self._types = m.geom_contype.copy()
            self._affinity = m.geom_conaffinity.copy()
            self._fields = {key: getattr(m,key).copy() for key in (
                'geom_size','geom_pos','body_mass','body_ipos','body_inertia')}
        return self.sim

    def tactile(self, skin, data: mj.MjData) -> np.ndarray:
        if self.sim is None:
            return skin.sample(data)
        if self._skin is None:
            from coforobo.control.dex3 import WarpSkin
            self._skin = WarpSkin(self.sim, prefix='')
        return self._skin.read()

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
            if self._graphs:
                self.wp.capture_launch(self._graphs['step1'])
            else:
                self.mw.step1(sim.wp_model,data)
            check_capacity(data)
            self._read_begin(data,[d])
        self._active = d

    @staticmethod
    def _read_begin(data, hosts):
        # Read each Warp buffer only once, including in multi-world control.
        for key in ('sensordata','qfrc_bias','xpos','xmat','xquat','xanchor','xaxis','subtree_com',
                    'geom_xpos','geom_xmat','site_xpos','site_xmat','cdof','cvel'):
            if not getattr(hosts[0],key).size:
                continue
            convert = key.endswith('xmat') and not hasattr(data,key)
            source = key.removesuffix('xmat')+'xquat' if convert else key
            batch = getattr(data,source).numpy()
            for i,d in enumerate(hosts):
                values = getattr(d,source)
                values[:] = batch[i].reshape(values.shape)
                if convert:
                    for mat,quat in zip(getattr(d,key),values,strict=True):
                        mj.mju_quat2Mat(mat,quat)

    @staticmethod
    def _read_finish(mw,export,m,d,index):
        mw.get_data_into(d,m,export,world_id=index)
        if d.ncon:
            d.contact.geom1[:] = d.contact.geom[:,0]
            d.contact.geom2[:] = d.contact.geom[:,1]
        if not all(np.isfinite(a).all() for a in (d.qpos,d.qvel,d.qacc,d.sensordata,d.efc_force)):
            raise FloatingPointError('Nonfinite Warp state, sensors or contact forces')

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
            if self._graphs:
                self.wp.capture_launch(self._graphs['step2'])
            else:
                self.mw.step2(sim.wp_model,sim.wp_data)
            export = self._mirror.fetch() if self._mirror is not None else self._export
            check_capacity(export)
            self._read_finish(self.mw,export,m,d,0)
