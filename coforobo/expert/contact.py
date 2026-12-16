"""Task-space residual on a frozen hybrid prior. No changes to the physical referee."""
from __future__ import annotations

import hashlib
from copy import copy
from pathlib import Path

import mujoco as mj
import numpy as np

from coforobo.expert.contact_state import restore
from coforobo.expert.env import ARM, EnvConfig
from coforobo.expert.policy import ExpertPolicy
from coforobo.expert.worker import PrefixCell, WindowEnv

N_ACTIONS = 7  # left/right wrist xyz, seating load


def smooth(x: float) -> float:
    x = min(1.,max(0.,x))
    return x*x*x*(10.+x*(-15.+6.*x))


def support_cost(base,grip,handle):
    """Use worst support, not just the final sample of each control step."""
    floor = float(min(base))
    gap = np.min(grip)<=.5 or max(handle)>0.
    return max(0.,1.6-floor)**2 + float(floor<=.5 or gap)


class ContactCell(PrefixCell):
    extra_force = 0.

    def command(self,desired,speed):
        ctrl = super().command(desired,speed)
        if self.replay is None and self.extra_force and self.returned and self.data.qpos[-12]<self.level_z+.001:
            # Force through the free basket centre via the left wrist, never
            # an external load on the tool. Station.step still applies all limits.
            mj.mj_jac(self.model,self.data,self.jac,None,self.data.qpos[-14:-11],self.left)
            ids = slice(17,24)
            ctrl[ids] -= self.extra_force*self.jac[2,self.vel[ids]]/self.kp[ids]
        return ctrl


class ContactEnv(WindowEnv):
    cell_type = ContactCell
    cell: ContactCell

    def __init__(self, path, config: EnvConfig, *, prior: str | Path | None, boost: float):
        super().__init__(path,config)
        self.prior = ExpertPolicy(prior) if prior else None
        self.prior_sha256 = hashlib.sha256(Path(prior).read_bytes()).hexdigest() if prior else None
        if self.prior and EnvConfig(**self.prior.meta['env']) != config:
            raise ValueError('Prior uses different servo settings')
        if not 0 <= boost <= 4.:
            raise ValueError('Unbounded load')
        self.boost = boost
        height = self.reference.qpos[:,-5]
        self.turn = int(np.flatnonzero(height-height[0]>.09)[0])

    def reset(self,*args,**kwargs):
        self.fork = -10000
        self.previous = np.zeros(N_ACTIONS)
        self.u = self.previous.copy()
        self.boundary = np.zeros(45)
        self.min_support = np.inf
        self.observed_turn = None
        self.support_ring = []
        return super().reset(*args,**kwargs)

    def window(self, *, phase, **kwargs):
        if phase=='loaded':
            return restore(self,**kwargs)
        info = super().window(phase=phase,**kwargs)
        if phase=='student':
            self.fork = self.tick
            err = self.data.qpos[self.cell.pos]-self.reference.qpos[self.tick,self.cell.pos]
            self.boundary[ARM] = err[ARM]
        return info

    def observe(self):
        x,p = super().observe()
        state = [self.cell.preload, np.clip((self.tick-self.turn)/1000.,-2.,2.),
                 np.clip((self.tick-self.fork)/240.,0.,1.)]
        return np.concatenate([x,self.u,state]).astype('f'),p

    def _prior_action(self):
        return self.prior.act(*super().observe()) if self.prior else np.zeros(29)

    def _goal(self,c,tick,offset):
        goal = super()._goal(c,tick,offset)
        # self.tick advances at 1 kHz, so interpolate relative to the decision.
        alpha = (tick-self.decision+1)/self.cfg.control_steps
        u = self.previous+alpha*(self.u-self.previous)
        d = tick-self.turn
        ramp = smooth((d+1150)/650.)*smooth((1250-d)/950.)
        c.extra_force = ramp*(self.boost+1.5*u[6])
        dt = tick-self.fork
        if 0 <= dt < 240:
            c.offset += (1.-smooth(dt/240.))*self.boundary
            weight = smooth(dt/60.)*smooth((240-dt)/110.)
            for i,body in enumerate((c.left,c.mount)):
                ids = slice(17+i*14,24+i*14)
                jac = np.empty((3,self.model.nv))
                mj.mj_jacBody(self.model,c.data,jac,None,body)
                j = jac[:,c.vel[ids]]
                dx = weight*.025*u[3*i:3*i+3]
                if i==0 and tick < self.reference.lift_ms-500:
                    dx[2] += weight*.018
                c.offset[ids] += np.clip(j.T@np.linalg.solve(j@j.T+.004*np.eye(3),dx),-.08,.08)
        return goal

    def _begin(self,action):
        a = np.asarray(action,dtype=float)
        if a.shape!=(N_ACTIONS,) or not np.isfinite(a).all() or abs(a).max()>1.:
            raise ValueError('Expected seven bounded task residuals')
        self.decision = self.tick
        self.previous,self.u = self.u,a.copy()

    def preview(self,action):
        env = copy(self)
        env._begin(action)
        return super(ContactEnv,env).preview(env._prior_action())

    def step(self,action):
        self._begin(action)
        obs,priv,reward,done,info = super().step(self._prior_action())
        c = self.cell
        if not self.failure:
            w = c.trace
            n = info['substeps']
            if c.returned and abs(self.tick-self.turn)<1600:
                loads,grips,handles = w['base_n'][-n:],w['grip_n'][-n:],w['handle_mat_n'][-n:]
                for i,(q,load,grip,handle) in enumerate(zip(w['qpos'][-n:],loads,grips,handles,strict=True)):
                    if self.observed_turn is None and q[-5]-self.initial[-5]>.09:
                        self.observed_turn = self.decision+i
                    self.support_ring.append((load,grip,handle))
                    if self.observed_turn is not None and self.decision+i==self.observed_turn+100:
                        window = self.support_ring[-500:]
                        if len(window)==500:
                            base,g,h = zip(*window,strict=True)
                            self.min_support = float(min(base))
                            reward -= 4.*support_cost(base,g,h)
                reward -= .4*support_cost(loads,grips,handles)
            if self.tick-self.fork<800:
                reward -= .5*min(4.,info['err2'])
            reward -= .002*float(self.u@self.u)
        return obs,priv,reward,done,info


class ContactPolicy(ExpertPolicy):
    """The seven residuals are NOT joint PD targets or a 29D legacy action."""

    def check(self,env: ContactEnv):
        if (self.meta.get('controller')!='contact-v3' or self.cfg.act_dim!=N_ACTIONS
                or self.meta['prior_sha256']!=env.prior_sha256 or self.meta['boost']!=env.boost
                or EnvConfig(**self.meta['env'])!=env.cfg):
            raise ValueError('Mismatched contact policy and plant')

    def label(self,env):
        self.check(env)
        action = self.act(*env.observe())
        return action,env.preview(action)
