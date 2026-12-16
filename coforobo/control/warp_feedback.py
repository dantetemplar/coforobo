"""H2 sensor latch and policy timing for device-resident stationary-material worlds."""
from importlib import import_module

import torch

from coforobo.control.dex3 import WarpSkin
from coforobo.control.proprio import SensorBus
from coforobo.physics import _split_graphs


class DeviceFeedback:
    def __init__(self, worlds):
        self.worlds = worlds
        self.mw = import_module('mujoco_warp')
        m = worlds.sim.mj_model
        self.bus = SensorBus(m)
        self.skin = WarpSkin(worlds.sim,prefix='')
        self.graphs = _split_graphs(worlds.sim,worlds.wp,self.mw)
        self.ids = [torch.as_tensor(x,device=worlds.qpos.device,dtype=torch.long)
                    for x in (self.bus.q,self.bus.dq,self.bus.tau,self.bus.inertial)]
        self.lo,self.hi = worlds.qpos.new_tensor(m.actuator_ctrlrange.T).unbind()

    def reset(self):
        self.tau,self.acc,self.touch = [self.worlds.qpos.new_tensor(x).expand(self.worlds.sim.num_envs,*x.shape)
                                       for x in (self.bus.last_tau,self.bus.last_acc,self.bus.last_touch)]

    def part(self,name):
        sim = self.worlds.sim
        if self.graphs:
            self.worlds.wp.capture_launch(self.graphs[name])
        else:
            getattr(self.mw,name)(sim.wp_model,sim.wp_data)

    def step(self,policy,invalid):
        self.part('step1')
        q,dq,tau,imu = self.ids
        s = self.worlds.sensordata
        attitude = torch.cat((s[:,imu[:,:7]],self.acc),dim=-1)
        ctrl = policy(s[:,q],s[:,dq],self.tau,attitude,self.touch)
        target = self.worlds.ctrl
        if ctrl.shape!=target.shape or ctrl.device!=target.device or ctrl.dtype!=target.dtype:
            raise ValueError('Expected one float32 actuator vector per world on the simulation device')
        invalid.logical_or_(~torch.isfinite(ctrl).all())
        target.copy_(ctrl.clamp(self.lo,self.hi))
        self.part('step2')
        self.tau,self.acc,self.touch = s[:,tau],s[:,imu[:,7:]],self.skin.tensor()
