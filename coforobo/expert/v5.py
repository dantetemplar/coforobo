"""Independent AMO-36 teacher. First curriculum skill only: fixed-base H2 reach.

No learned or hard-coded locomotion substitute. Channels 28:36 are masked until
an H2 lower-body controller is available. This is not a full-cycle judge.
"""
from __future__ import annotations

import hashlib
import os
from importlib.metadata import version
from pathlib import Path

import torch
from torch import nn

from coforobo.expert.v5_scene import COFFEE_DIM, SCENE_DIM, StationGeometry, coffee_state
from coforobo.packed_ccd import PACKED
from coforobo.physics import Worlds, backend, device_name

FIXES = {
    'collision_gjk': '3159fd972d8ee9edbcb365da3d153ca39a00ae6e95815fce49e216fbf957c2e4',
    'collision_convex': '69bb4732c02185d35de5deae7080ccf0ba0c615619f6279912ca5ef195e55412',
    'collision_flex': 'f0539378641be8e9ff5ea0f771119ca84e084b2d23499a24a95cfdfd77d41d8c',
}
OBS = 45+45+66+45+14+SCENE_DIM+COFFEE_DIM
SCALE = .10  # radians per node at unit policy output, before servo limits
if os.environ.get('COFOROBO_CCD_PACKED')=='1':
    FIXES.update(PACKED)


def verify_runtime():
    from mujoco_warp._src import collision_convex, collision_core, collision_flex, collision_gjk
    stack = {'mjlab':'1.6.1', 'mujoco':'4.1.0', 'mujoco-warp':'4.1.0', 'warp-lang':'1.20.1'}
    if backend() != 'mjlab' or device_name() != 'cuda:0' or not torch.cuda.is_available():
        raise RuntimeError('Teacher v5 requires explicit mjlab cuda:0')
    for name,expected in stack.items():
        if version(name) != expected:
            raise RuntimeError(f'Unexpected {name} version; expected {expected}')
    for mod in (collision_gjk,collision_convex,collision_flex,collision_core):
        if mod is collision_core and 'collision_core' not in FIXES:
            continue
        path = Path(mod.__file__)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=FIXES[path.stem]:
            raise RuntimeError(f'Expected guarded EPA + CCD normals + flat face: {path}')
    return dict(stack=stack,sha256=FIXES,gpu=torch.cuda.get_device_name(0))


def ticks(i: int) -> int:
    return (33,34,33)[i%3]


def indices(model):
    from coforobo_h2.proprio import ARMS, HANDS, SIDES
    names = HANDS + tuple(f'{side}_{j}_joint' for side in SIDES for j in ARMS)
    return [model.actuator(name).id for name in names]


def observation(q,dq,touch,previous,pose,scene,coffee):
    pose = pose.reshape(-1,2,7)
    quat = pose[:,:,3:]
    canonical = torch.cat((pose[:,:,:3],torch.where(quat[:,:,:1]<0,-quat,quat)),2)
    return torch.cat((q,dq*.1,touch.flatten(1)*.1,previous,canonical.flatten(1),scene,coffee),1)


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(OBS,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU())
        self.actor = nn.Linear(256,36)
        self.critic = nn.Linear(256,1)
        self.log_std = nn.Parameter(torch.full((28,),-2.7))
        nn.init.zeros_(self.actor.bias)
        nn.init.normal_(self.actor.weight,std=.001)

    def forward(self,x):
        h = self.encoder(x)
        return self.actor(h),self.critic(h).squeeze(-1)


class Reach:
    """One CUDA owner. All per-world state remains on GPU between policy decisions."""
    def __init__(self,n: int,seed: int):
        from coforobo_h2 import drives
        from coforobo_h2.proprio import actuator_map

        from coforobo.control.dex3 import WarpSkin
        from coforobo.env.bare import BareStation, check_model
        from coforobo.policy.pickup_bc import park
        self.runtime = verify_runtime()
        m,bed = BareStation.draw(seed).build(fixed=True)
        check_model(m)
        drives.apply(m)
        bed.apply(m,0.)
        if m.opt.timestep!=.001 or m.nu!=45 or m.joint('portafilter').qposadr.item()!=m.nq-14:
            raise ValueError('Unexpected station layout')
        self.w = w = Worlds(m,n,'cuda:0')
        sim = w.sim
        if not sim.use_cuda_graph:
            raise RuntimeError('mjlab CUDA graphs required')
        # The fused split-step graph replaces mjlab's unused monolithic graph.
        sim.step_graph = None
        self.skin = WarpSkin(sim,prefix='')
        self.handle = m.geom('handle').id
        self.palm = m.body('left_hand_mount').id
        self.xyz = w.wp.to_torch(sim.wp_data.xpos)
        self.geom = w.wp.to_torch(sim.wp_data.geom_xpos)
        self.bias = w.wp.to_torch(sim.wp_data.qfrc_bias)
        self.n = n
        self.dev = w.qpos.device
        self.station = StationGeometry(m,self.dev)
        # Reach ends before dosing. Reuse the physical reset state; later skills
        # must refresh these channels from each world's evolving material.
        self.coffee = w.qpos.new_tensor(coffee_state(bed)).expand(n,-1)
        def ids(x):
            return torch.as_tensor(x,dtype=torch.long,device=self.dev)
        self.amo = ids(indices(m))
        self.sdk = ids(actuator_map(m)).argsort()
        joints = m.actuator_trnid[:,0]
        self.pos = ids(m.jnt_qposadr[joints])
        self.vel = ids(m.jnt_dofadr[joints])
        q = park(m)
        q[m.joint('head_pitch_joint').qposadr.item()] = .82
        self.initial = w.qpos.new_tensor(m.qpos0)
        self.initial[self.pos] = w.qpos.new_tensor(q)[self.pos]
        self.kp = w.qpos.new_tensor(m.actuator_gainprm[:,0])
        self.kv = w.qpos.new_tensor(-m.actuator_biasprm[:,2])
        self.lo,self.hi = w.qpos.new_tensor(m.actuator_ctrlrange.T).unbind()
        self.prev = torch.empty_like(w.ctrl)
        self.inc = torch.empty_like(w.ctrl)
        self.invalid = torch.zeros((),device=self.dev,dtype=torch.bool)
        self.touch = w.qpos.new_zeros(n,66)
        # Capture compensation, solver and capacity checks together. Static tensor
        # addresses survive resets. No host reads or history allocations per tick.
        self.reset(0.)
        import mujoco_warp as mw
        self.mw = mw
        self.inc.zero_()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=torch.cuda.current_stream()):
            with w.wp.ScopedCapture(external=True):
                self._tick()

    def _tick(self):
        w = self.w
        d = w.sim.wp_data
        self.mw.step1(w.sim.wp_model,d)
        self.prev.add_(self.inc)
        ctrl = self.prev + (self.bias[:,self.vel]+1000*self.kv*self.inc)/self.kp
        w.ctrl.copy_(ctrl.clamp(self.lo,self.hi))
        self.mw.step2(w.sim.wp_model,d)
        self.invalid.logical_or_((w.nacon[0]>d.naconmax)|(w.nefc>d.njmax).any()|w.overflow.any()
                                 |~torch.isfinite(w.qpos).all()|~torch.isfinite(w.qvel).all())

    def reset(self,amplitude):
        w = self.w
        w.sim.reset()
        w.qpos.copy_(self.initial)
        w.qvel.zero_()
        # Translate the resting tool on the mat, never move it after reset.
        w.qpos[:,-14:-12].add_(w.qpos.new_empty(self.n,2).uniform_(-.015,.015)*amplitude)
        w.qpos[:,self.pos] = (w.qpos[:,self.pos]+torch.randn_like(w.ctrl)*(.006*amplitude)).clamp(self.lo,self.hi)
        self.prev.copy_(w.qpos[:,self.pos])
        w.ctrl.copy_(self.prev)
        self.touch.zero_()
        self.invalid.zero_()
        w.sim.forward()
        self.start = w.qpos[:,-14:-11].clone()
        self.distance = self.gap()
        return self.observe()

    def observe(self):
        pose = self.w.qpos[:,-14:]
        scene = self.station.features(pose,self.w.qpos[:,self.station.travel])
        return observation(self.w.qpos[:,self.pos][:,self.sdk],self.w.qvel[:,self.vel][:,self.sdk],
                           self.touch,self.prev,pose,scene,self.coffee)

    def gap(self):
        return (self.xyz[:,self.palm]-self.geom[:,self.handle]).norm(dim=1)

    def step(self,action,count):
        goal = self.prev.clone()
        goal[:,self.amo] += action[:,:28].clamp(-1,1)*SCALE
        self.inc.copy_(((goal.clamp(self.lo,self.hi)-self.prev)/count).clamp(-.0039,.0039))
        for _ in range(count):
            self.graph.replay()
        self.touch.copy_(self.skin.tensor().flatten(1))
        gap = self.gap()
        moved = (self.w.qpos[:,-14:-11]-self.start).norm(dim=1)
        reward = 50*(self.distance-gap)-2*moved-.01*action[:,:28].square().mean(1)
        self.distance = gap
        return self.observe(),reward

    def check(self):
        if self.invalid.item():
            raise RuntimeError('Warp capacity exceeded or nonfinite state; refusing checkpoint')
