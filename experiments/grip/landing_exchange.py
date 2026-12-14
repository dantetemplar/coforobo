"""Matched physical sensor substitutions on failed training landings only.

The offline branch point is the first heel or base load of the unchanged
control. Only the left support network sees the held precontact values;
right feedback, stabilization and physics always get their own observations.
Report any nominal extension explicitly. No episode credit or deployment.
"""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.common.carry_data import branch,Pair
from experiments.common.cell_teacher import save
from experiments.grip.landing_pair import drive,metrics,DURATION
from experiments.grip.landing_response import frozen,MODES
from experiments.common.physical_readout import clone
from experiments.common.proprio import Packet
from experiments.common.stable_review import load
from experiments.grip.train_support import landmarks

KEYS = ('qpos','qvel','ctrl','base_n','heel_n','grip_n')


def simulate(start,pair,last,goals,at,mode):
    cell = clone(start)
    net = copy.deepcopy(pair)
    lo,hi = cell.model.actuator_ctrlrange.T
    target = np.zeros(cell.model.nq)
    error = None
    if mode=='repeat':
        mode = 'live'
    for i,base in enumerate(goals):
        if i==at:
            held = last
        measured = last if i<at else frozen(last,held,mode)
        goal = net.left.correct(base,measured)
        right = net.right.correct(base,last)
        goal[31:38] = right[31:38]
        goal[[39,42]] = right[[39,42]]
        if not np.isfinite(goal).all() or (goal<lo-1e-7).any() or (goal>hi+1e-7).any():
            error = 'Outside actuator limits'
            break
        target[cell.pos] = goal
        try:
            error = cell.step(target)
        except (ValueError,RuntimeError,FloatingPointError) as exc:
            error = str(exc)
        if error:
            break
        last = cell.controller.history[-1][0]
    n = len(cell.trace['ctrl'])
    if n<at+1:
        raise ValueError('Different starting motion')
    log = {k:np.asarray(cell.trace[k][:n]) for k in KEYS}
    log.update(nominal=goals[:n],desired=np.stack([r[6] for r in cell.controller.history[:n]]))
    log.update({k:np.stack([getattr(r[0],k) for r in cell.controller.history[:n]]) for k in Packet.__annotations__})
    return log,error


def run(root,folder,dest):
    torch.set_num_threads(1)
    wrist = root/'wrist7/wrist.pt'
    cell,pair,last,goals,src,tick = branch(folder,wrist)
    info = load(folder/'source.json')
    ref = load(folder/'control/result.json')
    if (tick!=34200 or info['wrist']!=digest(wrist) or cell.support_n or not isinstance(pair,Pair) or
            cell.domain.seed>=10**9 or cell.domain.pulse or max(ref['exact_errors'].values())!=0. or
            info['hand'] not in {digest(root/k/'hand.pt') for k in ('fine5','fine8')}):
        raise ValueError('Expected exact wrist7 training state')
    with np.load(src/'world.npz') as data:
        original = {k:data[k][tick:tick+DURATION] for k in (*KEYS,'nominal','desired')}
    mask = (original['heel_n']>.1)|(original['base_n']>.5)
    if not mask.any():
        raise ValueError('No support contact')
    at = int(mask.argmax())
    count = len(original['nominal'])
    nominal = drive(goals,landmarks(root),tick-cell.domain.rgb_lag_ms)
    np.testing.assert_array_equal(nominal[:count],original['nominal'])
    dest.mkdir(exist_ok=False,parents=True)
    save(dest/'source.json',dict(autonomous=False,scope='training sensor intervention, diagnostic extension',
                                 world=info['hash'],seed=cell.domain.seed,at=at,recorded=count,
                                 wrist=info['wrist'],source=str(src),checkpoint=str(folder),hand=info['hand']))
    result = {}
    for mode in (*MODES,'repeat'):
        trace,error = simulate(cell,pair,last,nominal,at,mode)
        n = len(trace['qpos'])
        same = count if mode in ('live','repeat') else at+1
        for key,value in original.items():
            np.testing.assert_array_equal(trace[key][:same],value[:same])
        row = metrics(trace,error,min(n,count))
        row['contact_ms'] = at+tick
        row['min_grip_recorded_N'] = float(trace['grip_n'][:count].min())
        row['both_at_recorded_end'] = bool(n>=count and trace['base_n'][count-1]>.5 and trace['heel_n'][count-1]>.1)
        with (dest/(mode+'.npz')).open('xb') as f:
            np.savez_compressed(f,**trace)
        result[mode] = row
        print(mode,n,error,row['stable'],row['extended'],row['both_at_recorded_end'],row['min_grip_recorded_N'],flush=True)
    if result['live']!=result['repeat']:
        raise ValueError('Control repeat diverged')
    save(dest/'results.json',result)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','folder','dest'):
        p.add_argument(key,type=Path)
    run(**vars(p.parse_args()))
