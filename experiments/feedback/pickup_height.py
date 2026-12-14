"""Local physical sensitivity to pre-grasp palm placement, training only.

From the identical learner state, perturb just the right arm motor goals in
the hand's local -Y direction (mostly up). No direct tool/state change. The
recorded nominal is used with live wrist and hand feedback, never extended.
The offline Jacobian, reference times and scalar probes are NOT deployed.
"""
import argparse
import copy
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.common.carry_data import branch,Pair
from experiments.common.cell_teacher import save
from experiments.grip.grip_variants import envelope
from experiments.grip.history_pairs import metrics
from experiments.common.physical_readout import clone
from experiments.perception.pickup_gaps import pose,first
from experiments.common.proximal_gap import LINK,distances,runs
from experiments.common.stable_protocol import PROTOCOL
from experiments.common.stable_review import load

START = 40000
LENGTH = 6100
GRASP = 2600
PROBES = dict(control=0.,up1=.1,down1=-.1,up2=.2,down2=-.2,repeat=0.)
KEYS = ('qpos','qvel','ctrl','grip_n','heel_n','base_n','right_n','palm_n','park_n','tool_forces')


def placement(m,goals,lag):
    if len(goals)!=LENGTH or not 0<=lag<100:
        raise ValueError('Different nominal length or camera latency')
    data = mj.MjData(m)
    data.qpos[7:52] = goals[1200+lag]
    mj.mj_kinematics(m,data)
    mj.mj_comPos(m,data)
    link = m.body('right_hand_mount').id
    direction = -data.xmat[link].reshape(3,3)[:,1]
    jac = np.empty((6,m.nv))
    mj.mj_jacBody(m,data,jac[:3],jac[3:],link)
    move = np.r_[direction,np.zeros(3)]
    delta = np.linalg.pinv(jac[:,37:44]) @ move
    np.testing.assert_allclose(jac[:,37:44] @ delta,move,rtol=0.,atol=1.e-9)
    if direction[2]<.9:
        raise ValueError('Different hand orientation')
    return delta,direction.copy()


def drive(goals,lag,delta,mm):
    if not np.isfinite(mm) or abs(mm)>.2:
        raise ValueError('Invalid placement probe')
    offset = envelope(START+np.arange(len(goals))-lag)[:,None]*delta*(mm*.001)
    result = goals.copy()
    result[:,31:38] += offset
    if abs(offset).max()>.025 or abs(np.diff(result,axis=0)).max()>.004:
        raise ValueError('Invalid angular probe')
    np.testing.assert_array_equal(result[2100+lag:],goals[2100+lag:])
    return result


def measure(m,trace,lag,failure):
    q = trace['qpos']
    n = len(q)
    result = dict(samples=n,failure=failure)
    if not n:
        return result
    normal = trace['normal']
    np.testing.assert_array_less(normal,trace['right_n'][:,1]+1.e-7)
    ids = np.flatnonzero(normal>.5)
    gap = distances(m,q,ids)
    bad = ids[gap>PROTOCOL['max_loaded_gap_mm']]
    trace.update(ids=ids,gaps=gap)
    right = trace['right_n'].sum(1)+trace['palm_n']
    on = first(right>.5)
    lift = first(trace['park_n']<.1)
    height = 1000.*(q[:,62]-q[0,62])
    supported = (trace['base_n']>.5)&(trace['heel_n']>.1)
    airborne = height>3.
    lost = airborne&((right<=.5)|(trace['park_n']>.1))
    initial = ids<GRASP
    result.update(checked=len(ids),violations=len(bad),early_violations=int((bad<GRASP).sum()),
                  intervals=runs(bad+START),max_gap_mm=float(gap.max(initial=0.)),
                  grasp_gap_mm=float(gap[initial].max(initial=0.)),left_min_N=float(trace['grip_n'].min()),
                  right_peak_N=float(right.max()),middle_peak_N=float(normal.max()),
                  palm_peak_N=float(trace['palm_n'].max()),lift_ms=lift,lift_mm=float(height.max()),
                  right_lost=int(lost.sum()),unsupported_air_ms=int((airborne&~supported).sum()),
                  first_touch_ms=on)
    if on is not None and on>=50:
        result['prior'] = pose(m,q[on-50])
    if n>=GRASP:
        result.update(grasp=pose(m,q[GRASP-1]),grasp_end_mm=float(height[GRASP-1]),
                      support_gaps_500=int((~supported[GRASP-500:GRASP]).sum()))
    if n==LENGTH:
        rel,tilt = metrics(q)
        radial = np.linalg.norm(rel[:,:2],axis=1)
        result.update(before_press_mm=rel[5150+lag].tolist(),final_mm=rel[-1].tolist(),
                      end_tilt_deg=float(tilt[-1]),last_100_rms_mm=float(np.sqrt((radial[-100:]**2).mean())),
                      peak_material_N=float(trace['tool_forces'][:,2,2].max()))
    return result


def simulate(start,feedback,last,nominal):
    cell = clone(start)
    pair = copy.deepcopy(feedback)
    m = cell.model
    goal = np.zeros(m.nq)
    lo,hi = m.actuator_ctrlrange.T
    finger,tool = m.body(LINK).id,m.body('tamper').id
    force = np.empty(6)
    pressure = []
    failure = None
    for base in nominal:
        try:
            actual = pair.correct(base,last)
            if not np.isfinite(actual).all() or (actual<lo-1e-7).any() or (actual>hi+1e-7).any():
                raise ValueError('Invalid motor goal')
            goal[cell.pos] = actual
            failure = cell.step(goal)
        except (ValueError,RuntimeError,FloatingPointError) as exc:
            failure = str(exc)
        if failure:
            break
        last = cell.controller.history[-1][0]
        load_n = 0.
        for j,c in enumerate(cell.data.contact):
            a,b = m.geom_bodyid[c.geom]
            if (a==finger and b==tool) or (a==tool and b==finger):
                mj.mj_contactForce(m,cell.data,j,force)
                load_n += force[0]
        pressure.append(load_n)
    n = len(pressure)
    trace = {k:np.asarray(cell.trace[k][:n]) for k in KEYS}
    trace.update(normal=np.array(pressure),nominal=nominal[:n],
                 desired=np.asarray([h[6] for h in cell.controller.history[:n]]))
    return trace,failure


def run(folder,wrist,dest):
    torch.set_num_threads(1)
    c,pair,last,goals,source,tick = branch(folder,wrist)
    info = load(folder/'source.json')
    if (tick!=START or len(goals)<LENGTH or info['wrist']!=digest(wrist) or not isinstance(pair,Pair)
            or c.support_n or c.domain.pulse or c.domain.seed>=10**9):
        raise ValueError('Require a full-length pre-grasp development checkpoint')
    lag = c.domain.rgb_lag_ms
    goals = goals[:LENGTH]
    delta,direction = placement(c.model,goals,lag)
    dest.mkdir(exist_ok=False,parents=True)
    save(dest/'source.json',dict(autonomous=False,scope='training, local paired placement only',
                                 folder=str(folder),source=str(source),world=info['hash'],seed=c.domain.seed,
                                 wrist=info['wrist'],hand=info['hand'],lag=lag,probes=PROBES,
                                 direction=direction.tolist(),mrad_per_mm=delta.tolist()))
    with np.load(source/'world.npz') as data:
        expected = {k:data[k][tick:tick+LENGTH] for k in (*KEYS,'nominal','desired')}
    results = {}
    for key,mm in PROBES.items():
        nominal = drive(goals,lag,delta,mm)
        trace,error = simulate(c,pair,last,nominal)
        prefix = LENGTH if not mm else 101+lag
        if len(trace['normal'])<prefix or (not mm and error):
            raise ValueError(('Invalid common prefix',error))
        for channel,w in expected.items():
            np.testing.assert_array_equal(w[:prefix],trace[channel][:prefix])
        result = measure(c.model,trace,lag,error)
        results[key] = result
        print(key,mm,result,flush=True)
        with (dest/(key+'.npz')).open('xb') as f:
            np.savez_compressed(f,**trace)
    if results['control']!=results['repeat']:
        raise ValueError('Control mismatch')
    save(dest/'results.json',results)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('folder','wrist','dest'):
        p.add_argument(key,type=Path)
    run(**vars(p.parse_args()))
