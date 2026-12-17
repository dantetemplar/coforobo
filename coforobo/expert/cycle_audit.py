"""Independent, single-world check from park using the unmodified BareCell judge."""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import torch
from coforobo_h2 import drives
from coforobo_h2.proprio import actuator_map

from coforobo.audit.bare_score import evaluate
from coforobo.control.dex3 import Dex3Skin
from coforobo.control.proprio import SensorBus
from coforobo.env.bare import BareCell, BareStation
from coforobo.expert.cycle_env import features, standing
from coforobo.expert.v5 import indices, ticks
from coforobo.expert.v5_scene import StationGeometry, coffee_state
from coforobo.policy.pickup_bc import park
from coforobo.scene.grind import CycleError


class CheckCell(BareCell):
    kp0: np.ndarray
    kd0: np.ndarray
    def _init_feedback(self,model):
        self.controller = SimpleNamespace(tau_ff=np.zeros(model.nu))
        self.bus,self.skin = SensorBus(model),Dex3Skin(model)

    def command(self,desired,speed):
        d = self.data
        ctrl = desired.copy()
        ctrl[17:] += (d.qfrc_bias[self.vel[17:]]+self.kv[17:]*speed[17:])/self.kp[17:]
        ctrl[[5,11]] += .9*d.qpos[5]+.06*d.qvel[4]
        ctrl = ctrl.clip(*self.model.actuator_ctrlrange.T)
        q,dq = d.qpos[self.pos],d.qvel[self.vel]
        v = speed.copy()
        v[:17] = 0
        pd = (self.kp*(ctrl-q)-self.kv*dq).clip(*self.model.actuator_forcerange.T)
        delta = (self.kp0-self.kp)*(desired-q)+(self.kd0-self.kv)*(v-dq)
        self.controller.tau_ff[:] = (pd+delta).clip(*self.model.actuator_forcerange.T)-pd
        return ctrl


@torch.no_grad()
def exercise(policy,seed,deadline,decisions):
    """Return the unmodified physical trace for a caller-specified horizon."""
    cfg = BareStation.draw(seed)
    m,bed = cfg.build()
    kp,kd = m.actuator_gainprm[:,0].copy(),-m.actuator_biasprm[:,2].copy()
    drives.apply(m)
    init = park(m)
    init[m.joint('head_pitch_joint').qposadr.item()] = .82
    c = CheckCell(cfg,m,bed,init)
    c.kp0,c.kd0 = kp,kd
    dev = next(policy.parameters()).device
    station = StationGeometry(m,dev)
    amo = indices(m)
    home = torch.tensor(init[c.pos][:17],device=dev,dtype=torch.float32)
    sdk = torch.as_tensor(actuator_map(m),device=dev).argsort()
    loads = np.zeros(20)
    goal = init.copy()
    velocity = np.zeros(45)
    def tensor(x):
        return torch.as_tensor(x,device=dev,dtype=torch.float32).reshape(1,-1)
    failure = None
    try:
        for i in range(decisions):
            if time.monotonic()>=deadline:
                failure = 'evaluation truncated by soft budget'
                break
            q,v = tensor(c.data.qpos),tensor(c.data.qvel)
            obs = features(q,v,tensor(c.prev),tensor(c.bus.last_touch),tensor(loads),tensor(coffee_state(bed)),
                           station,c.pos,c.vel,sdk)
            a = policy(obs)[0].clamp(-1,1)
            target = c.prev.copy()
            target[amo] += a[0,:28].cpu().numpy()*.1
            stance = standing(q,v,a[:,28:],home)[0].cpu().numpy()
            target[:17] += (stance-target[:17]).clip(-.006,.006)
            inc = ((target.clip(*m.actuator_ctrlrange.T)-c.prev)/ticks(i)).clip(-.0039,.0039)
            for _ in range(ticks(i)):
                velocity += .15*(inc-velocity)
                goal[c.pos] = c.prev+velocity
                error = c.step(goal)
                if error or c.coffee_fault:
                    raise CycleError(str(error or c.coffee_fault))
            loads = np.concatenate([np.atleast_1d(c.trace[k][-1]) for k in ('grip_n','fork_pads_n','pad_n',
                                    'base_n','handle_mat_n','park_n','right_n','palm_n','patch_n')])
    except CycleError as exc:
        failure = str(exc)
    return c,failure


def audit(policy,seed,deadline):
    c,failure = exercise(policy,seed,deadline,1800)
    bed = c.powder
    report = evaluate(c,failure)
    return dict(seed=seed,physical=bool(report['physical']),reason=report.get('failure'),
                ticks=len(c.trace['ctrl']),picked=bool(c.picked),returned=bool(c.returned),
                coffee=bed.mass_budget())
