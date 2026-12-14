"""Local physical reward probes on unloading. Training only, not a rollout score.

Each loaded state is made by the unmodified controller, including the pressure
stroke. There is no teacher takeover, no contact override, and no movement of
either object except through the dynamics. The common nominal is a diagnostic
recording with the same explicit post-refusal extension as compress_trial.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from coforobo.perception.dino_encoder import digest
from experiments.feedback.approach_stress import warm,offset,KEYS,RIGHT
from experiments.common.carry_data import branch
from experiments.common.cell_teacher import save
from experiments.common.finish_examples import calibration
from experiments.common.physical_readout import basis,simulate
from experiments.common.stable_review import load

# Offline branch points only. No timing is included in policy inputs.
DELAY = 4800
HORIZON = 1750
DIRECTIONS = np.array([[0.,0.],[.18,0.],[-.18,0.],[0.,.18],[0.,-.18]])


def extend(goals,initial,stroke):
    if len(goals)<=initial:
        raise ValueError('Missing actual approach')
    drive = np.tile(goals[initial-1],(len(stroke),1))
    drive[:,31:45] += stroke
    end = len(goals)-initial
    if end>=len(stroke):
        return goals.copy()
    fade = np.maximum(0.,1.-np.arange(len(stroke)-end)/100.)[:,None]
    drive[end:] += (goals[-1]-drive[end-1])*fade
    return np.vstack([goals,drive[end:]])


def evaluate(world,failure):
    n = len(world['qpos'])
    if not n:
        return dict(samples=0,failure=failure,reward=-20.,cleared=False)
    q = world['qpos']
    rel = offset(q)
    radial = np.linalg.norm(rel[:,:2],axis=1)
    vertical = world['tool_forces'][:,2,2]
    in_bore = rel[:,2]<0.
    active = vertical>.5
    tilt = (Rotation.from_quat(q[:,[57,58,59,56]]).inv()*Rotation.from_quat(q[:,[64,65,66,63]]))
    angle = np.degrees(np.arccos(tilt.as_matrix()[:,2,2].clip(-1.,1.)))
    unsupported = (world['base_n']<=.5)|(world['heel_n']<=.1)
    held = (world['grip_n'].min()>.5 and (world['right_n'].sum(1)+world['palm_n']).min()>.5
            and world['park_n'].max()<.1)
    support_loss = int((active&unsupported).sum())
    peak = float(radial[in_bore].max(initial=0.))
    peak_tilt = float(angle[in_bore].max(initial=0.))
    end = float(rel[-1,2])
    ok = bool(n==HORIZON and not failure and held and not support_loss and peak<.5 and peak_tilt<2.
              and vertical[0]>.5 and vertical.max()<115. and vertical[-1]<.5 and end>1.)
    # Penalize staying inside and all failures. The objective rewards a margin
    # below the geometric clearance, not simply duration without an exception.
    cost = float(np.mean(radial**2))+.5*peak**2+.005*peak_tilt**2
    score = 1.-cost if ok else -1.-cost-(1.-n/HORIZON)-.1*max(0.,1.-end)
    if not held or support_loss:
        score -= 2.
    return dict(samples=n,failure=failure,cleared=ok,reward=score,unsupported_ms=support_loss,
                held=bool(held),peak_mm=peak,tilt_deg=peak_tilt,end_mm=end,force_N=float(vertical[0]))


def load_stroke(cell,left,right,previous,goals):
    q = np.zeros(cell.model.nq)
    lo,hi = cell.model.actuator_ctrlrange.T
    for base in goals:
        actual = left.correct(base,previous)
        actual[RIGHT] = right.correct(base,previous)[RIGHT]
        if not np.isfinite(actual).all() or (actual<lo-1e-7).any() or (actual>hi+1e-7).any():
            return previous,'Invalid target'
        q[cell.pos] = actual
        try:
            problem = cell.step(q)
        except (ValueError,RuntimeError,FloatingPointError) as exc:
            problem = str(exc)
        if problem:
            return previous,problem
        previous = cell.controller.history[-1][0]
    return previous,None


def proposal(scores):
    scores = np.asarray(scores,float)
    if scores.shape!=(5,) or not np.isfinite(scores).all():
        raise ValueError('Need five valid physical returns')
    weights = np.exp((scores-scores.max())/.25)
    return (weights @ DIRECTIONS)/weights.sum()


def study(root,folder,wrist,dest):
    torch.set_num_threads(1)
    path = root/'fine6/hand.pt'
    info = load(folder/'source.json')
    if info['seed']>=17452000 or digest(wrist)!=info['wrist'] or not info.get('hand'):
        raise ValueError('Not a training branch with the matched wrist')
    cell,left,previous,nominal,source,tick = branch(folder/'branch',wrist)
    if tick!=45000 or cell.domain.pulse or cell.support_n or info['seed']!=cell.domain.seed or str(source)!=info['source']:
        raise ValueError('Invalid initial state')
    initial = 150+cell.domain.rgb_lag_ms
    boundary = initial+DELAY
    drive = extend(nominal,initial,calibration(root)[1])
    targets = drive[boundary:boundary+HORIZON]
    if len(targets)!=HORIZON:
        raise ValueError('Incomplete training targets')
    dest.mkdir(exist_ok=False,parents=True)
    plan = dict(scope='training probes of late correction only',seed=info['seed'],source=info['world'],
                hand=digest(path),wrist=info['wrist'],boundary=boundary,recorded=len(nominal),
                extended=max(0,boundary+HORIZON-len(nominal)),probes=DIRECTIONS.tolist())
    save(dest/'plan.json',plan)
    right = warm(folder,path)
    previous,fail = load_stroke(cell,left,right,previous,drive[:boundary])
    n = len(cell.trace['ctrl'])
    prefix = {k:np.asarray(cell.trace[k][:n]) for k in (*KEYS,'depth')}
    prefix['desired'] = np.stack([h[6] for h in cell.controller.history[:n]])
    with (dest/'prefix.npz').open('xb') as f:
        np.savez_compressed(f,**prefix,nominal=drive[:n])
    if folder.name.startswith('wstroke'):
        with np.load(folder/'base6/world.npz') as data,np.load(folder/'base6/packets.npz') as packets:
            if n!=min(len(data['ctrl']),boundary):
                raise ValueError('Different learner state duration')
            for k in (*KEYS,'depth'):
                np.testing.assert_array_equal(prefix[k],data[k][:n])
            np.testing.assert_array_equal(prefix['desired'],packets['desired'][:n])
    loaded = float(prefix['tool_forces'][-1,2,2])
    if not fail and (loaded<=.5 or prefix['tool_forces'][:,2,2].max()<50.):
        fail = 'No loaded withdrawal state'
    report = dict(training_only=True,seed=info['seed'],prefix_failure=fail,prefix_steps=n,loaded_N=loaded,rows=[])
    if fail:
        save(dest/'results.json',report)
        print(folder.name,'prefix failure',fail,flush=True)
        return
    axes = basis(cell.model,targets[600])
    def trial(name,move):
        world,error = simulate(cell,left,right,previous,targets,axes @ move)
        for k in (*KEYS,'desired'):
            np.testing.assert_array_equal(world[k][:boundary],prefix[k])
            world[k] = world[k][boundary:]
        row = dict(name=name,move=move.tolist(),**evaluate(world,error))
        with (dest/(name+'.npz')).open('xb') as f:
            np.savez_compressed(f,**world,axes=axes,nominal=targets)
        print(folder.name,row,flush=True)
        report['rows'].append(row)
        return world
    for i,move in enumerate(DIRECTIONS):
        w = trial('probe'+str(i),move)
        if i==0:
            control = w
            if folder.name.startswith('wstroke'):
                with np.load(folder/'base6/world.npz') as data:
                    for k in KEYS:
                        np.testing.assert_array_equal(w[k],data[k][boundary:boundary+HORIZON])
    trial('proposal',proposal([r['reward'] for r in report['rows']]))
    repeated = trial('repeat',DIRECTIONS[0])
    for k in control:
        np.testing.assert_array_equal(control[k],repeated[k])
    report['exact_repeat'] = True
    save(dest/'results.json',report)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','folder','wrist','dest'):
        p.add_argument(key,type=Path)
    args = p.parse_args()
    study(**vars(args))
