"""Visual motor-field rollouts and train-only fork snapshots for the tamping reflex."""
from __future__ import annotations

import json
from collections import deque

import cv2
import mujoco as mj
import numpy as np
from coforobo_h2 import drives
from coforobo_h2.proprio import Packet

from coforobo.control.relative_servo import Gains, RelativeServo
from coforobo.env.bare import BareStation
from coforobo.perception.stereo_rgbd import Eyes
from coforobo.policy.motor_field import MotorField
from coforobo.policy.pickup_bc import park
from coforobo.scene.grind import CycleError
from experiments.student.physical import DriveCell, history

SPEC=mj.mjtState.mjSTATE_INTEGRATION


class ServoCell(DriveCell):
    alignment_servo: RelativeServo | None=None

    def command(self,desired,speed):
        ctrl=super().command(desired,speed)
        if self.alignment_servo is not None:
            ctrl[31:38]+=self.alignment_servo.torque(self.packets[-1])/self.kp[31:38]
            ctrl[29]-=self.alignment_servo.squeeze
        return ctrl


def plant(domain):
    cfg=BareStation.from_record(domain)
    m,bed=cfg.build(fixed=True)
    drives.apply(m)
    q=park(m)
    q[m.joint('head_pitch_joint').qposadr.item()]=.82
    c=ServoCell(cfg,m,bed,q)
    c.trim=np.zeros(45)
    return c,q


def observe(c):
    cfg=c.domain
    eyes=Eyes(c.model)
    try:
        frame=eyes.pair(c.data.qpos,c.powder.surface(),0.,0,cfg.noise,np.random.default_rng([cfg.seed,4242,0]))
        return np.stack([cv2.cvtColor(x[:,eyes.g.margin:],cv2.COLOR_RGB2GRAY) for x in frame])
    finally:
        eyes.close()


def chunk(c,actor,rng):
    obs=history(c,rng).numpy()
    goals=actor.act(c.prev,obs[-266:-221])
    return interpolate(c,goals)


def interpolate(c,goals):
    prev=c.prev
    values=[]
    for dest in goals:
        start=prev
        for i in range(1,11):
            prev=prev+np.clip(start+(dest-start)*(.1*i)-prev,-.0039,.0039)
            values.append(prev.clip(*c.model.actuator_ctrlrange.T))
    return values


def calibration(c):
    d=c.data
    row=[]
    for side,tool in [('left','basket'),('right','tamper')]:
        wrist=d.body(side+'_hand_mount')
        body=d.body(tool)
        rot=wrist.xmat.reshape(3,3).T
        row.extend([rot@(body.xpos-wrist.xpos)*1000,rot@body.xmat.reshape(3,3)[:,2]])
    p=c.packets[-1]
    return np.concatenate([*row,p.q,p.dq,p.tau,p.touch.ravel()])


def snapshot(c,actor,rng,gray,more):
    state=np.empty(mj.mj_stateSize(c.model,SPEC))
    mj.mj_getState(c.model,c.data,state,SPEC)
    bed=c.powder
    assert not bed.bound
    if bed.grains is not None:
        g=bed.grains
        if len(g.weight):
            raise ValueError('Cannot fork while coffee is airborne')
        more.update(grain_rot=g.rotation.copy(),grain_omega=g.omega.copy(),grain_rng=json.dumps(g.rng.bit_generator.state),
                    grain_settled=np.array(g.settled),grain_piles=np.array([[i,j,z] for (i,j),z in g.piles.items()]))
    props={key:getattr(c,key) for key in ('picked','returned','dose','stable','fill_steps','pressed_steps')}
    packets={key:np.stack([getattr(p,key) for p in c.packets]) for key in Packet.__annotations__}
    return dict(last_tau=c.bus.last_tau.copy(),last_acc=c.bus.last_acc.copy(),last_touch=c.bus.last_touch.copy(),
                seed=c.domain.seed,state=state,prev=c.prev.copy(),gray=gray,memory=np.array(actor.memory[-31:]),
                noise=json.dumps(rng.bit_generator.state),tick=len(c.commands),return_tick=c.return_tick or -1,
                h=bed.h.copy(),lost=bed.lost,last=(bed.last if bed.grains is None else bed.grains.last).copy(),
                vel=bed.vel.copy(),
                **props,**packets,**more)


def restore(c,actor,rng,a):
    if c.domain.seed!=int(a['seed']) or (c.powder.grains is not None)!=('grain_rot' in a):
        raise ValueError('Wrong training fork')
    if 'code' in a:
        actor.condition(a['code'])
    else:
        actor.observe(a['gray'])
    actor.memory=list(a['memory'])
    rng.bit_generator.state=json.loads(str(a['noise']))
    c.prev=a['prev'].copy()
    for key in ('picked','returned','dose','stable','fill_steps','pressed_steps'):
        setattr(c,key,a[key].item())
    c.return_tick=int(a['return_tick']) if int(a['return_tick'])>=0 else None
    c.packets=deque((Packet(**{k:a[k][i] for k in Packet.__annotations__}) for i in range(len(a['q']))),maxlen=128)
    for k in ('tau','acc','touch'):
        setattr(c.bus,'last_'+k,a['last_'+k])
    bed=c.powder
    bed.h[:],bed.vel,bed.last,bed.lost,bed.fill=a['h'],a['vel'].copy(),a['last'].copy(),float(a['lost']),c.dose
    if bed.grains is not None:
        g=bed.grains
        g.last=bed.last.copy()
        g.rotation=a['grain_rot'].copy()
        g.omega=a['grain_omega'].copy()
        g.rng.bit_generator.state=json.loads(str(a['grain_rng']))
        if 'grain_settled' in a:
            g.settled=list(map(tuple,a['grain_settled']))
            g.piles={(int(i),int(j)):z for i,j,z in a['grain_piles']}
    bed.update_heights()
    bed.apply(c.model,c.dose)
    c.payload()
    mj.mj_setState(c.model,c.data,a['state'],SPEC)
    c.trace['ctrl'].extend([None]*(int(a['tick'])%100))


def bank(domain,path,folder,delta=None):
    c,q=plant(domain)
    cfg=c.domain
    actor=MotorField(path)
    if delta is not None:
        from experiments.student.press_motor import apply
        apply(actor.weights,delta)
    gray=observe(c)
    actor.observe(gray)
    rng=np.random.default_rng([cfg.seed,312])
    pending=deque([c.prev.copy() for _ in range(cfg.rgb_lag_ms)])
    samples=[]
    snaps={}
    decision=-1
    failure=None
    for t in range(44600+cfg.rgb_lag_ms):
        if not pending:
            decision=len(actor.memory)
            if decision in (88,445):
                if decision==445 and (c.coffee_fault or c.powder.lost or not c.returned):
                    failure=c.coffee_fault or 'Invalid loaded return'
                    break
                extra=dict(calib=np.array(samples),code=actor.visual_code)
                snaps[decision]=snapshot(c,actor,rng,gray,extra)
            pending.extend(chunk(c,actor,rng))
        q[c.pos]=pending.popleft()
        try:
            failure=c.step(q)
        except (ValueError,CycleError,FloatingPointError) as exc:
            failure=str(exc)
        if failure:
            break
        if 43000<=t and t%10==0:
            samples.append(calibration(c))
        if not pending and decision in snaps:
            snaps[decision]['next_q']=c.data.qpos.copy()
            snaps[decision]['next_v']=c.data.qvel.copy()
    for decision,a in snaps.items():
        if 'next_q' not in a:
            continue
        np.savez_compressed(folder/f'{decision}.npz',**a)
    return dict(tick=t+1,failure=failure,starts=[k for k,v in snaps.items() if 'next_q' in v])


def probe(domain,path,source,calib,config,stop,*,cache=None):
    c,q=plant(domain)
    actor=MotorField(path)
    if 'delta' in calib:
        from experiments.student.press_motor import apply
        apply(actor.weights,calib['delta'],float(calib.get('settle',0.)))
    rng=np.random.default_rng()
    if source is not None:
        with np.load(source) as f:
            a=dict(f)
        restore(c,actor,rng,a)
        start=int(a['tick'])
    else:
        start=0
        a={}
        rng=np.random.default_rng([c.domain.seed,312])
        gray=observe(c)
        actor.observe(gray)
    servo=c.alignment_servo=RelativeServo(calib,Gains(**config)) if stop>40000 else None
    delta=dv=0.
    moves=deque() if start else deque([c.prev.copy() for _ in range(c.domain.rgb_lag_ms)])
    trace=[]
    samples=[]
    failure=None
    snap=None
    for t in range(start,stop):
        if not moves:
            if cache is not None and start==0 and len(actor.memory)==445 and c.returned and not c.coffee_fault:
                snap=snapshot(c,actor,rng,gray,dict(code=actor.visual_code))
            moves.extend(chunk(c,actor,rng))
        q[c.pos]=moves.popleft()
        try:
            failure=c.step(q)
        except (ValueError,CycleError,FloatingPointError) as exc:
            failure=str(exc)
        if failure:
            break
        if cache is not None and snap is not None and t==int(snap['tick'])+99:
            np.savez_compressed(cache,**snap,next_q=c.data.qpos,next_v=c.data.qvel)
            snap=None
        if t==start+99 and start>40000:
            delta=float(abs(c.data.qpos-a['next_q']).max())
            dv=float(abs(c.data.qvel-a['next_v']).max())
            if delta or dv:
                # Hosts may differ numerically. Exclude, never label or count as a pass.
                return (dict(stop=t+1,failure='fork mismatch',delta=delta,dv=dv,peak=0.,offset=None),
                        np.empty(0),np.empty(0))
        if servo is not None and t>=44100 and t%10==0:
            samples.append(calibration(c))
            d=c.data
            normal=d.body('basket').xmat.reshape(3,3)[:,2]
            delta3=1000*(d.body('tamper').xpos-d.body('basket').xpos)
            truth=delta3-normal*(normal@delta3)
            trace.append(np.r_[t,servo.error,servo.force,c.trace['tool_forces'][-1][2],servo.active,
                               truth,servo.height,servo.phase,servo.bias,c.trace['base_n'][-1]])
    if servo is None:
        fork=np.asarray(c.trace['fork_n'])
        grip=np.asarray(c.trace['grip_n'])
        return dict(stop=t+1,failure=failure,peak=float(fork.max()),offset=None,
                    dose=float(c.dose),end=float(fork[-1]),grip=float(grip.min()),returned=c.returned,
                    stable=int(c.stable),base=float(c.trace['base_n'][-1]),fault=c.coffee_fault,
                    digits=grip[-1].tolist(),lost=float(c.powder.lost)),np.empty(0),np.empty(0)
    return dict(**diagnose(c,t+1,failure),delta=delta,dv=dv,coffee_fault=c.coffee_fault,
                returned=bool(c.returned),lost=c.powder.lost),np.array(trace),np.array(samples)


def full(domain,path,calib,config,*,capture=None):
    """Always start in the park posture; no state restorations or oracle calls."""
    from coforobo.audit.bare_score import evaluate
    c,q=plant(domain)
    cfg=c.domain
    actor=MotorField(path)
    if 'delta' in calib:
        from experiments.student.press_motor import apply
        apply(actor.weights,calib['delta'],float(calib.get('settle',0.)))
    servo=c.alignment_servo=RelativeServo(calib,Gains(**config))
    gray=observe(c)
    rng=np.random.default_rng([cfg.seed,312])
    moves=deque([c.prev.copy() for _ in range(cfg.rgb_lag_ms)])
    visits=[]
    reflex=0
    failure=None
    for t in range(61000):
        if capture is not None and t%40==0:
            capture(c,t)
        if not moves:
            if not actor.ready:
                actor.observe(gray)
            moves.extend(chunk(c,actor,rng))
            visits.append(actor.nearest)
        q[c.pos]=moves.popleft()
        try:
            failure=c.step(q)
        except (ValueError,CycleError,FloatingPointError) as exc:
            failure=str(exc)
        if failure:
            break
        reflex+=int(servo.active)
    audit=evaluate(c,str(failure) if failure else None)
    passed=bool(audit['physical'] and len(c.commands)==61000)
    if passed:
        replay(domain,c,calib,config)
    w=c.trace
    carry=np.flatnonzero(np.asarray(w['qpos'])[:,-5]-w['qpos'][0][-5]>.09)
    support=None
    if len(carry) and len(w['base_n'])>carry[0]+100:
        k=carry[0]
        support=float(min(w['base_n'][k-399:k+101]))
    result=diagnose(c,t+1,audit.get('failure'))
    result.update(passed=passed,replayed=passed,audit=audit,visits=visits,reflex=reflex,
                  carry_min=support,picked=bool(c.picked),return_tick=c.return_tick,dose=float(c.dose),
                  basket_g=1000*c.powder.mass_budget()['basket'],lost=c.powder.lost,coffee=cfg.coffee,
                  tamper_lift_mm=1000*float(max(x[-5] for x in w['qpos'])-w['qpos'][0][-5]))
    return result


def replay(domain,original,calib,config,*,settings=None):
    from coforobo.audit.bare_score import evaluate
    c,q=plant(domain)
    c.alignment_servo=RelativeServo(calib,Gains(**config))
    for tick,cmd in enumerate(original.commands):
        if settings is not None and tick in settings:
            c.alignment_servo.g=settings[tick]
        q[c.pos]=cmd
        if error:=c.step(q):
            raise ValueError(f'Cannot replay: {error}')
    for key in ('qpos','qvel','ctrl','grip_n','fork_n','tool_forces','dose','depth'):
        np.testing.assert_array_equal(np.asarray(original.trace[key]),np.asarray(c.trace[key]))
    np.testing.assert_array_equal(c.powder.surface(),original.powder.surface())
    if not evaluate(c,None)['physical']:
        raise ValueError('Replay failed the physical audit')


def diagnose(c,tick,failure):
    w=c.trace
    q=np.asarray(w['qpos'])[:,-14:]
    from scipy.spatial.transform import Rotation
    left=Rotation.from_quat(q[:,[4,5,6,3]])
    right=Rotation.from_quat(q[:,[11,12,13,10]])
    rel=left.inv().apply(q[:,7:10]-q[:,:3])*1000
    attitude=left.inv()*right
    assert isinstance(attitude,Rotation)
    tilt=np.rad2deg(np.arccos(attitude.as_matrix()[:,2,2].clip(-1.,1.)))
    force=np.asarray(w['tool_forces'])[:,2,2]
    active=force>.5
    peak=int(np.argmax(force))
    xy=np.linalg.norm(rel[:,:2],axis=1)
    return dict(stop=tick,failure=failure,peak=float(force.max()),pressed=int(active.sum()),
                right_end=float(max(np.asarray(w['right_n'][-500:]).sum(1)+np.asarray(w['palm_n'][-500:]))),
                left_grip=float(np.min(w['grip_n'])),end_digits=w['grip_n'][-1].tolist(),
                offset=float(xy[active].max()) if active.any() else None,
                tilt=float(tilt[active].max()) if active.any() else None,
                last=rel[-1].tolist(),track=rel[-2000::200].round(3).tolist(),
                support=float(min(w['base_n'])),active_support=float(np.min(np.array(w['base_n'])[active])) if active.any() else None,
                settled=float(np.ptp(rel[max(0,peak-119):peak+1,2])),
                spread=float(np.ptp(c.powder.surface())*1000),
                park=float(min(w['park_n'][-500:])))
