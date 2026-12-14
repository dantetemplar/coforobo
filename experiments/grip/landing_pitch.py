"""Offline sensitivity of a frozen wrist readout to roll-in pitch error.

Perturb seven final biases only. Use one common offline Jacobian, not an
object or time dependent target. Feedback, clipping and contact dynamics are
live. The nominal can be extended after a refusal: no episode credit.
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
from experiments.bare.heel_order import geometry,gaps
from experiments.grip.landing_exchange import KEYS,simulate
from experiments.grip.landing_pair import drive,metrics
from experiments.common.proprio import Packet
from experiments.common.stable_review import load
from experiments.grip.train_support import landmarks

PROBES = dict(control=0.,raise25=.25,lower25=-.25,raise60=.60,lower60=-.60,repeat=0.)


def basis(model,angles):
    # Positive displacement raises the heel relative to the basket. Use a
    # midpoint pivot to avoid changing the mean support height to first order.
    data = mj.MjData(model)
    data.qpos[7:52] = angles
    mj.mj_kinematics(model,data)
    mj.mj_comPos(model,data)
    yaw = np.radians(-10.)
    side = np.array([-np.sin(yaw),np.cos(yaw),0.])
    pivot = np.array([.415,.050,1.065])-.0875*np.array([np.cos(yaw),np.sin(yaw),0.])
    jac = np.empty((6,model.nv))
    mj.mj_jac(model,data,jac[:3],jac[3:],pivot,model.body('left_hand_mount').id)
    move = np.r_[np.zeros(3),side/.175]
    delta = np.linalg.pinv(jac[:,23:30]) @ move
    np.testing.assert_allclose(jac[:,23:30] @ delta,move,atol=1.e-9,rtol=0.)
    return delta


def summarize(w,profile,recorded,failure):
    n = len(w['qpos'])
    result = metrics(w,failure,min(n,recorded))
    on = (w['base_n']>.5)|(w['heel_n']>.1)
    hit = int(on.argmax()) if on.any() else None
    grip = w['grip_n'][:recorded].min(1)
    result.update(at=hit,grip_min_recorded_N=float(grip.min()),
                  survived_to_refusal=bool(n>=recorded and grip.min()>.5),
                  peak_base_N=float(w['base_n'].max()),peak_heel_N=float(w['heel_n'].max()))
    if hit is not None:
        h,b = gaps(w['qpos'][hit:hit+1],profile)[0]
        result['heel_minus_base_mm'] = float(h-b)
    return result


def run(root,case,dest,check=False):
    torch.set_num_threads(1)
    wrist = root/'wrist7/wrist.pt'
    folder = root/f'hover{case}'
    cell,pair,last,goals,src,tick = branch(folder,wrist)
    info = load(folder/'source.json')
    prior = load(folder/'control/result.json')
    if (case not in range(13,17) or cell.support_n or tick!=34200 or not isinstance(pair,Pair) or
            info['wrist']!=digest(wrist) or cell.domain.seed>=10**9 or cell.domain.pulse or
            info['hand'] not in {digest(root/k/'hand.pt') for k in ('fine5','fine8')} or
            max(prior['exact_errors'].values())!=0. or prior['failure']!='Lost grasp or dropped tool'):
        raise ValueError('Only selected failed development landings')
    with np.load(src/'world.npz') as data:
        original = {k:data[k][tick:] for k in (*KEYS,'nominal','desired')}
    count = len(goals)
    nominal = drive(goals,landmarks(root),tick-cell.domain.rgb_lag_ms)
    profile = geometry(cell.model)
    with np.load(root/'helex13/live.npz') as ref:
        direction = basis(cell.model,ref['desired'][1000])
    report = dict(autonomous=False,scope='training sensitivity only, extended nominal',case=case,
                  world=info['hash'],wrist=info['wrist'],hand=info['hand'],seed=cell.domain.seed,
                  tick=tick,recorded=count,mrad_per_mm=direction.tolist(),records={})
    if not check:
        dest.mkdir(exist_ok=False)
    stored = load(dest/'results.json') if check else None
    for name,mm in PROBES.items():
        net = copy.deepcopy(pair)
        with torch.no_grad():
            bias = net.left.net.feedback[-1].bias
            bias.add_(torch.as_tensor(direction*(mm/7.),dtype=bias.dtype))
        path = dest/(name+'.npz')
        if check:
            with np.load(path) as data:
                trace = dict(data)
            failure = stored['records'][name]['failure']
            prev = last
            commands = []
            for i,base in enumerate(trace['nominal']):
                commands.append(net.correct(base,prev))
                prev = Packet(**{k:trace[k][i] for k in Packet.__annotations__})
            np.testing.assert_array_equal(commands,trace['desired'])
        else:
            trace,failure = simulate(cell,net,last,nominal,0,'live')
            with path.open('xb') as f:
                np.savez_compressed(f,**trace)
        n = len(trace['qpos'])
        np.testing.assert_array_equal(trace['nominal'],nominal[:n])
        if abs(np.diff(trace['desired'],axis=0)).max()>.004:
            raise ValueError('Slew limit')
        if mm==0.:
            if failure!=prior['failure']:
                raise ValueError('Different control failure')
            for k,expected in original.items():
                np.testing.assert_array_equal(trace[k],expected)
        row = summarize(trace,profile,count,failure)
        report['records'][name] = dict(row,trace=digest(path))
        print(case,name,n,round(row.get('heel_minus_base_mm',np.nan),3),row['stable'],row['extended'],flush=True)
    if check:
        if stored!=report:
            raise ValueError('Different pitch probe')
    else:
        save(dest/'results.json',report)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('case',type=int,choices=range(13,17))
    p.add_argument('dest',type=Path)
    p.add_argument('--check',action='store_true')
    run(**vars(p.parse_args()))
