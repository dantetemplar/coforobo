"""Independent pickup-only physical check. No label reads during execution."""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np
from coforobo_h2 import drives
from scipy.spatial.transform import Rotation

from coforobo.env.bare import BareStation
from coforobo.perception.stereo_rgbd import Eyes
from coforobo.policy.motor_field import MotorField
from coforobo.policy.pickup_bc import park
from coforobo.scene.grind import CycleError
from experiments.student.physical import DriveCell, history


def audit(cell,failure,limit):
    w=cell.trace
    q=np.asarray(w['qpos'])[:,-14:]
    h=q[:,2]-q[0,2]
    grip=np.min(w['grip_n'][:len(q)],axis=1)>.5
    tilt=np.rad2deg(np.arccos(Rotation.from_quat(q[:,[4,5,6,3]]).as_matrix()[:,2,2].clip(-1.,1.)))
    mat,fork,handle=(np.asarray(w[k][:len(q)]) for k in ('mat_n','fork_n','handle_mat_n'))
    clear=(mat<.1)&(fork<.25)&(handle==0.)
    good=(h>.110)&(tilt<=3.)&grip&clear
    lifted=np.flatnonzero(h>.003)
    continuous=bool(len(lifted) and grip[lifted[0]:].all())
    passed=bool(not failure and len(q)==limit and not grip[0] and continuous and cell.picked and good[-250:].all())
    more={}
    if limit==12500:
        # Diagnostic only, including aborted runs. Never an acceptance gate.
        start=max(0,len(q)-900)
        digits=np.asarray(w['grip_n'])[:len(q)]
        touch=np.flatnonzero(fork>.25)
        more=dict(digits_min=digits[start:].min(0).tolist(),digits_end=digits[-1].tolist(),
                  fork_peak=float(fork.max()),fork_tick=int(touch[0]) if len(touch) else None,
                  fork_end=float(fork[-1]),height_end=float(h[-1]*1000),
                  relative_mm=((q[-1,:3]-cell.data.site('dose_target').xpos)*1000).tolist())
        passed=False
    if limit==20000:
        # Apply the same geometry, force, continuity and dose checks as the
        # bare referee, stopping before distribution/landing and tamping.
        pad,travel,dose=(np.asarray(w[k][:len(q)]) for k in ('pad_n','travel','dose'))
        chute=np.array([.416,.265,1.190])
        chute[:2]+=cell.domain.pose[3:]
        distance=np.linalg.norm(q[:,:3]-chute,axis=1)
        seated=grip&(tilt<=3.)&(fork>.25)&(distance<.006)
        pressed=seated&(pad>.2)&(travel>=.004)
        t=int(np.argmax(dose>0))
        pickup=bool(len(q)>=6250 and good[6000:6250].all() and len(lifted) and grip[lifted[0]:6250].all())
        valid=bool(t>=79 and t+3500<=len(dose) and pressed[t-79:t+1].all() and pad.max()<=6.
                   and travel.max()<=.008 and not ((pad>.2)&~seated).any()
                   and np.allclose(dose,np.clip((np.arange(len(q))-t+1)/3500,0.,1.),atol=1.e-6,rtol=0.)
                   and seated[t:t+3500].all() and (tilt[t:]<=3.).all())
        passed=bool(not failure and not cell.coffee_fault and len(q)==limit and not grip[0] and pickup
                    and continuous and valid and not handle[lifted[0]:].any() and cell.powder.lost<=.02)
        basket=1000*cell.powder.mass_budget()['basket']
        passed=passed and basket>=17.64
        more=dict(pickup=pickup,basket_g=basket,dose=float(dose[-1]),seated_ms=int(seated.sum()),pressed_ms=int(pressed.sum()),
                  min_distance_mm=float(distance.min()*1000),peak_pad=float(pad.max()),valid_dose=valid,
                  lost=float(cell.powder.lost),coffee_fault=cell.coffee_fault)
    return dict(**more,passed=passed,picked=bool(cell.picked),failure=failure,samples=len(q),
                max_mm=float(h.max()*1000),end_min_mm=float(h[-250:].min()*1000),
                end_tilt_deg=float(tilt[-250:].max()),continuous=continuous,
                grip_ms=int(grip.sum()),level_ms=int(good.sum()),end_min_grip_N=float(np.min(w['grip_n'][-250:])))


def tactile_offset(sensors,gain):
    """Dex3 cells only. Restore a weak opposing digit relative to the strongest one."""
    touch=sensors[-66:].reshape(2,33)[0,:21].reshape(3,7).sum(1)
    if gain==0. or touch.max()<1.:
        return np.zeros(7)
    deficit=np.clip(.45*touch.max()-touch,0.,4.)
    # Positive thumb/index closure values and negative middle/index flexion
    # on H2 Dex3-1: thumb_1, middle_1, index_1 actuated within limits.
    return gain*np.array([0.,deficit[0],0.,0.,-deficit[1],0.,-deficit[2]])


def evaluate(domain,weights,blind=False,limit=6250,*,capture=None,tactile=0.,record=False):
    cfg=BareStation.from_record(domain)
    m,bed=cfg.build(fixed=True)
    drives.apply(m)
    q=park(m)
    q[m.joint('head_pitch_joint').qposadr.item()]=.82
    c=DriveCell(cfg,m,bed,q)
    c.trim=np.zeros(45)
    policy=MotorField(weights)
    c.stiff=0.
    c.damp=float(policy.weights.get('damping',0.))
    c.stiff_log=[]
    c.task_log=[]
    eyes=Eyes(m)
    try:
        frame=eyes.pair(c.data.qpos,bed.surface(),0.,0,cfg.noise,np.random.default_rng([cfg.seed,4242,0]))
        gray=[cv2.cvtColor(x[:,eyes.g.margin:],cv2.COLOR_RGB2GRAY) for x in frame]
    finally:
        eyes.close()
    commands=deque([c.prev.copy() for _ in range(cfg.rgb_lag_ms)])
    rng=np.random.default_rng([cfg.seed,312])
    goal=q.copy()
    fault=None
    visits=[]
    score=None
    offset=np.zeros(7)
    finger=slice(24,31)
    issued=[]
    observed=[]
    trace_poses=[]
    for t in range(limit):
        if capture is not None and t%40==0:
            capture(c,t)
        if limit>=50000 and t>=44000 and t%25==0:
            d=c.data
            pose=[np.r_[d.body(b).xpos,d.body(b).xmat] for b in ('left_hand_mount','right_hand_mount','basket','tamper')]
            trace_poses.append(np.r_[t,np.concatenate(pose),c.trace['tamp_n'][-1] if c.trace['tamp_n'] else 0.])
        if not commands:
            if not policy.ready:
                score=policy.observe(gray,blind=blind)
            obs=history(c,rng).numpy()
            chunk=policy.act(c.prev,obs[-266:-221])
            c.stiff=float(getattr(policy,'stiffness',0.))
            c.task=getattr(policy,'task',None)
            c.anchor=None
            c.task_log.append((len(c.stiff_log),c.task))
            target=tactile_offset(obs[-45-660:-45].reshape(10,-1)[-1],tactile)
            offset+=np.clip(target-offset,-.004,.004)
            chunk[:,finger]+=offset
            if record:
                observed.append(obs)
            visits.append(policy.nearest)
            prev=c.prev
            for dest in chunk:
                start=prev
                for i in range(1,11):
                    prev=prev+np.clip(start+(dest-start)*(.1*i)-prev,-.0039,.0039)
                    commands.append(prev.clip(*m.actuator_ctrlrange.T))
        goal[c.pos]=commands.popleft()
        c.stiff_log.append(c.stiff)
        if record:
            issued.append(goal[c.pos].copy())
        try:
            fault=c.step(goal)
        except (CycleError,ValueError,FloatingPointError) as exc:
            fault=str(exc)
        if fault:
            break
    if limit>=50000:
        from coforobo.audit.bare_score import evaluate as referee
        report=referee(c,str(fault) if fault else None)
        prefix=audit(c,None,len(c.trace['ctrl'])) if len(c.trace['ctrl'])>=6250 else {}
        result=dict(passed=bool(report['physical']),failure=report.get('failure'),samples=len(c.trace['ctrl']),
                    audit=report,picked=bool(c.picked),dose=float(c.dose),returned=bool(c.returned),
                    lift_ok=bool(prefix.get('continuous')),coffee_fault=c.coffee_fault,
                    basket_g=1000*c.powder.mass_budget()['basket'])
        w=c.trace
        qq=np.asarray(w['qpos'])[:,-14:]
        right=np.asarray(w['right_n']).sum(1)+np.asarray(w['palm_n'])
        tamp=np.asarray(w['tamp_n'])
        base=np.asarray(w['base_n'])
        result.update(return_tick=c.return_tick,bound=bool(c.powder.bound),
                      basket_mm_end=float((qq[-1,2]-qq[0,2])*1000),tamper_lift_mm=float((qq[:,9]-qq[0,9]).max()*1000),
                      right_peak=float(right.max()),right_first=int(np.argmax(right>.5)) if (right>.5).any() else None,
                      tamp_peak=float(tamp.max()),base_end=float(base[-500:].min()),
                      tamper_xy_end_mm=((qq[-1,7:9]-qq[0,7:9])*1000).tolist(),
                      basket_xy_end_mm=((qq[-1,:2]-qq[0,:2])*1000).tolist())
        basket=Rotation.from_quat(qq[:,[4,5,6,3]])
        rel=basket.inv().apply(qq[:,7:10]-qq[:,0:3])*1000
        near=np.flatnonzero(np.abs(rel[:,2])<40.)
        result.update(rel_end_mm=rel[-1].tolist(),rel_near_mm=rel[near[0]].tolist() if len(near) else None,
                      rel_min_xy_mm=float(np.linalg.norm(rel[near,:2],axis=1).min()) if len(near) else None,
                      rel_track=rel[max(0,len(rel)-3000)::250].round(2).tolist())
        if result['passed']:
            result['replay']=verify_cycle(cfg,c)
        result['poses']=np.asarray(trace_poses).round(7).tolist()
        return dict(**result,quality=score,visits=visits)
    result=audit(c,str(fault) if fault else None,limit)
    if not blind and result['passed']:
        result['replay']=verify(cfg,c,limit)
    extra=dict(commands=np.asarray(issued,dtype='f'),observations=np.asarray(observed,dtype='f'),
               left=cv2.imencode('.png',gray[0])[1],right=cv2.imencode('.png',gray[1])[1],
               lag=cfg.rgb_lag_ms) if record else {}
    return dict(**result,quality=score,visits=visits,**extra)


def verify_cycle(cfg,original):
    """Second plant from the executed commands; compare state and re-run the referee."""
    from coforobo.audit.bare_score import evaluate as referee
    m,bed=cfg.build(fixed=True)
    drives.apply(m)
    q=park(m)
    q[m.joint('head_pitch_joint').qposadr.item()]=.82
    c=DriveCell(cfg,m,bed,q)
    c.trim=np.zeros(45)
    c.damp=original.damp
    events=dict(original.task_log)
    for t,(cmd,stiff) in enumerate(zip(original.commands,original.stiff_log,strict=True)):
        q[c.pos]=cmd
        c.stiff=stiff
        if t in events:
            c.task,c.anchor=events[t],None
        if error:=c.step(q):
            raise ValueError(f'Cannot replay: {error}')
    for key in ('qpos','qvel','ctrl','grip_n','fork_n','tool_forces'):
        np.testing.assert_array_equal(np.asarray(original.trace[key]),np.asarray(c.trace[key]))
    if not referee(c,None)['physical']:
        raise ValueError('Replay failed the referee')
    return True


def verify(cfg,original,limit):
    """New plant and recorded motor commands only; re-check the entire trace."""
    m,bed=cfg.build(fixed=True)
    drives.apply(m)
    q=park(m)
    q[m.joint('head_pitch_joint').qposadr.item()]=.82
    c=DriveCell(cfg,m,bed,q)
    c.trim=np.zeros(45)
    c.damp=original.damp
    if len(original.commands)!=limit or any(original.stiff_log) or any(t for _,t in original.task_log):
        raise ValueError('Short trace or unsupported reflex in pickup replay')
    for cmd in original.commands:
        q[c.pos]=cmd
        if error:=c.step(q):
            raise ValueError(f'Cannot replay: {error}')
    for key in ('qpos','qvel','grip_n','mat_n','fork_n','ctrl'):
        np.testing.assert_array_equal(np.asarray(original.trace[key]),np.asarray(c.trace[key]))
    if not audit(c,None,limit)['passed']:
        raise ValueError('Replayed grasp failed')
    return True
