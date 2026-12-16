"""BC/DAgger labels at the actual student servos. No reference enters replay()."""
from __future__ import annotations

from collections import deque

import numpy as np
import torch
from coforobo_h2 import drives
from coforobo_h2.proprio import SensorBus

from coforobo.audit.bare_score import evaluate
from coforobo.control.dex3 import Dex3Skin
from coforobo.env.bare import BareStation
from coforobo.expert.contact import ContactCell, ContactEnv, ContactPolicy
from coforobo.expert.env import EnvConfig
from coforobo.policy.pickup_bc import park
from coforobo.scene.grind import CycleError
from experiments.student.contact_fit import BOOST
from experiments.student.physical import DriveCell, history, window


def encode_drive(ctrl,prev,kp,kv,bias,dt,limits):
    """Invert the student's 1 kHz compensation; retain saturation error as a second target."""
    ratio=kv/(dt*kp)
    goal=(ctrl-bias/kp+ratio*prev)/(1.+ratio)
    goal=(prev+np.clip(goal-prev,-.0039,.0039)).clip(*limits).astype('f').astype(float)
    base=goal+(bias+kv*((goal-prev)/dt))/kp
    trim=(ctrl-base).astype('f')
    return goal,trim,base+trim


class RecordingCell(ContactCell):
    def _init_feedback(self,model):
        super()._init_feedback(model)
        self.bus=SensorBus(model)
        self.skin=Dex3Skin(model)
        self.packets=deque(maxlen=128)
        self.rng=np.random.default_rng([self.domain.seed,312])
        self.goals=[]
        self.trims=[]
        self.features=[]
        self.prev_student=None
        self.rollin=False

    def _latch_feedback(self):
        if not self.rollin:
            self.bus.latch(self.data.sensordata,self.skin.sample(self.data))

    def command(self,desired,speed):
        ctrl=super().command(desired,speed)
        if self.replay is not None:
            return ctrl
        prev=self.prev if self.prev_student is None else self.prev_student
        if not self.rollin:
            if self.tick%100==self.domain.rgb_lag_ms:
                x=history(self,self.rng)
                x[-45:]=torch.from_numpy(prev.astype('f'))
                self.features.append(x)
            self.packets.append(self.bus.read(self.data.sensordata))
        limits=self.model.actuator_ctrlrange.T
        goal,trim,applied=encode_drive(ctrl.clip(*limits),prev,self.kp,self.kv,self.data.qfrc_bias[self.vel],self.dt,limits)
        self.goals.append(goal)
        self.trims.append(trim)
        self.prev_student=goal
        # Execute the encoded labels, including float32 quantization, before auditing.
        return applied


class RecordingEnv(ContactEnv):
    cell_type=RecordingCell
    use_prefix = False

    def reset(self,*args,**kwargs):
        result=super().reset(*args,**kwargs)
        assert isinstance(self.cell,RecordingCell)
        self.cell.rollin=self.use_prefix
        return result


def record(ref,checkpoint,prior,prefix=None,index=0,bc=None):
    torch.set_num_threads(1)
    env=RecordingEnv(ref,EnvConfig(action_scale=.0005),prior=prior,boost=BOOST)
    net=ContactPolicy(checkpoint) if checkpoint else None
    if net:
        net.check(env)
    env.use_prefix=prefix is not None
    if prefix is not None:
        env.window(phase='student',prefix=str(prefix),index=index,horizon_steps=env.reference.length)
    else:
        env.reset()
    start=env.tick
    while not env.done:
        env.step(net.act(*env.observe()) if net else np.zeros(7))
    audit=env.report or {}
    result=dict(start=start,stop=env.tick,audit=audit,failure=env.failure or audit.get('failure'),
                accepted=bool(audit.get('physical') and env.tick==env.reference.length and env.tick-start>=300))
    if not result['accepted']:
        return result,None
    c=env.cell
    assert isinstance(c,RecordingCell)
    goals=np.asarray(c.goals,dtype='f')
    trims=np.asarray(c.trims,dtype='f')
    result.update(trim_abs_max=float(np.abs(trims).max()),trim_rms=float(np.mean(trims**2)**.5))
    if prefix is not None:
        if bc is None:
            raise ValueError('Missing observation history')
        vision,sensors=window(bc['vision'],bc['sensors'],index)
        if int(bc['ticks'][index])!=start:
            raise ValueError('Wrong BC history')
        return result,dict(vision=vision,sensors=sensors,desired=torch.from_numpy(goals[:300].copy()),
                           trim=torch.from_numpy(trims[:300].copy()))
    ticks=np.arange(c.domain.rgb_lag_ms,env.tick,100)
    if len(c.features)!=len(ticks):
        raise ValueError('Telemetry missing at camera delivery')
    frames=ticks-c.domain.rgb_lag_ms
    return result,dict(ticks=ticks,desired=goals,trim=trims,sensors=torch.stack(c.features).numpy(),
                       render_q=np.asarray(c.trace['qpos'])[frames],render_fields=np.asarray(c.fields)[:len(ticks)],
                       render_fill=np.r_[0.,c.trace['dose']][frames],end_q=env.data.qpos.copy())


def command_stream(goals,trims,initial,lag,stride):
    """Knot targets only; before camera delivery hold the robot's own reset command."""
    if lag<0 or stride<=0 or lag>=len(goals):
        raise ValueError('Bad decision grid')
    prev=initial.copy()
    trim=np.zeros_like(prev)
    for _ in range(lag):
        yield prev,trim
    for k in range(lag,len(goals),stride):
        end=min(len(goals),k+stride)
        a,b=prev,trim
        for i in range(1,end-k+1):
            frac=i/(end-k)
            target=a+frac*(goals[end-1]-a)
            prev=prev+np.clip(target-prev,-.0039,.0039)
            trim=b+frac*(trims[end-1]-b)
            yield prev,trim


def replay(domain,goals,trims,stride=1,delayed=False):
    """Physical upper bound using only predicted action channels, never teacher states."""
    cfg=BareStation.from_record(domain)
    m,bed=cfg.build(fixed=True)
    drives.apply(m)
    initial=park(m)
    initial[m.joint('head_pitch_joint').qposadr.item()]=.82
    c=DriveCell(cfg,m,bed,initial)
    q=initial.copy()
    failure=None
    if delayed:
        stream=command_stream(goals,trims,initial[c.pos],cfg.rgb_lag_ms,stride)
    elif stride==1:
        stream=zip(goals,trims,strict=True)
    else:
        def interpolated():
            for t in range(len(goals)):
                k=t//stride*stride
                end=min(len(goals),k+stride)
                frac=(t-k+1)/(end-k)
                a=goals[k-1] if k else initial[c.pos]
                b=trims[k-1] if k else np.zeros(45)
                yield a+frac*(goals[end-1]-a),b+frac*(trims[end-1]-b)
        stream=interpolated()
    for target,trim in stream:
        q[c.pos]=target
        c.trim=trim
        try:
            failure=c.step(q)
        except (CycleError,ValueError,FloatingPointError) as exc:
            failure=str(exc)
        if failure:
            break
    return evaluate(c,str(failure) if failure else None),c.data.qpos.copy()
