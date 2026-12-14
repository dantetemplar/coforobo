"""Local physical finite differences on the continuous Hand readout, training only.

Restore a 45 s learner checkpoint and re-use the first 1250 ms of unextended
nominal commands. Each probe changes *only* seven last-layer bias parameters.
All causal filters and the full physical plant are simulated afresh. Object
state is used for the training loss, never as a feature. No episode credit.
"""
import argparse
import copy
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.feedback.approach_stress import LENGTH,KEYS,RIGHT,warm,offset
from experiments.common.carry_data import branch
from experiments.common.cell_teacher import save
from experiments.common.stable_review import load

STEP_MM = .24
PROBES = np.array([[0.,0.],[STEP_MM,0.],[-STEP_MM,0.],[0.,STEP_MM],[0.,-STEP_MM]])


def basis(model,goal):
    # Local exploration directions only. Not a runtime kinematics module.
    d = mj.MjData(model)
    d.qpos[7:52] = goal
    mj.mj_kinematics(model,d)
    mj.mj_comPos(model,d)
    hand = model.body('right_hand_mount').id
    jac = np.empty((6,model.nv))
    lever = d.xpos[hand]+d.xmat[hand].reshape(3,3) @ [.118,.099,0.]
    mj.mj_jac(model,d,jac[:3],jac[3:],lever,hand)
    return np.linalg.pinv(jac[:,37:44])[:,:2]


def clone(cell):
    # Sequential branches only. Share compiled models, never solver data.
    # Each step calls powder.apply and the payload is initialized here.
    memo = {}
    for item in (cell,cell.controller.state):
        model = item.model
        data = mj.MjData(model)
        mj.mj_copyData(data,model,item.data)
        memo[id(model)] = model
        memo[id(item.data)] = data
    result = copy.deepcopy(cell,memo)
    # Python deepcopy shares function closures. Bind the read callback to
    # the cloned observer so it consumes the current branch's own packet.
    fusion = result.controller.fusion
    fusion.read = lambda: fusion.packet.touch
    result.payload()
    return result


def reward(world,error):
    q = world['qpos']
    if len(q)<LENGTH or error:
        return -10.,None
    rel = offset(q)
    xy = rel[-200:,:2]
    height = rel[-1,2]
    grip = world['grip_n'].min()
    tool = world['right_n'].sum(1)+world['palm_n']
    valid = (grip>.5 and tool.min()>.5 and world['park_n'].max()<.1 and height<5.
             and world['base_n'][-1]>.5 and world['heel_n'][-1]>.1)
    if not valid:
        return -10.,None
    cost = float(np.mean(np.sum(xy**2,axis=1)))
    return -cost,xy.mean(0)


def simulate(start,left0,right0,previous,goals,delta):
    cell = clone(start)
    left,right = copy.deepcopy(left0),copy.deepcopy(right0)
    with torch.no_grad():
        right.model.net[-1].bias[:7] += torch.as_tensor(delta,dtype=torch.float32)/10.
    hidden,gate = [],[]
    def inputs(_,args):
        hidden.append(args[0].detach().numpy().copy())
    def modulation(_,args,value):
        gate.append(value[0].sigmoid().item())
    right.model.net[-1].register_forward_pre_hook(inputs)
    right.model.register_forward_hook(modulation)
    lo,hi = cell.model.actuator_ctrlrange.T
    target = np.zeros(cell.model.nq)
    failure = None
    for base in goals:
        actual = left.correct(base,previous)
        actual[RIGHT] = right.correct(base,previous)[RIGHT]
        if not np.isfinite(actual).all() or (actual<lo-1.e-7).any() or (actual>hi+1.e-7).any():
            failure = 'Invalid target'
            break
        target[cell.pos] = actual
        try:
            failure = cell.step(target)
        except (ValueError,RuntimeError,FloatingPointError) as exc:
            failure = str(exc)
        if failure:
            break
        previous = cell.controller.history[-1][0]
    n = len(cell.trace['ctrl'])
    w = {k:np.asarray(cell.trace[k][:n]) for k in KEYS}
    w.update(desired=np.asarray([h[6] for h in cell.controller.history[:n]]),
             hidden=np.asarray(hidden),gate=np.asarray(gate))
    return w,failure


def update(positions,damping=.12,radius=.42):
    if positions.shape!=(5,2) or not np.isfinite(positions).all():
        raise ValueError('Missing paired translations')
    jac = np.stack([positions[1]-positions[2],positions[3]-positions[4]],axis=1)/(2*STEP_MM)
    move = -np.linalg.solve(jac.T @ jac+damping*np.eye(2),jac.T @ positions[0])
    return jac,move*min(1.,radius/max(np.linalg.norm(move),1.e-12))


def study(root,folder,wrist,dest):
    torch.set_num_threads(1)
    model = root/'fine6/hand.pt'
    meta = load(folder/'source.json')
    if meta['wrist']!=digest(wrist) or meta['seed']>=17452000:
        raise ValueError('Different wrist or reserved diagnostic scene')
    start,left,previous,goals,source,tick = branch(folder/'branch',wrist)
    if (tick!=45000 or start.support_n or start.domain.pulse or start.domain.seed!=meta['seed']
            or len(goals)<LENGTH or not meta.get('hand') or str(source)!=meta['source']):
        raise ValueError('Missing real pressure approach')
    dest.mkdir(exist_ok=False,parents=True)
    right = warm(folder,model)
    grid = goals[:LENGTH]
    directions = basis(start.model,grid[900])
    save(dest/'plan.json',dict(scope='training only, recorded nominal',seed=meta['seed'],
              wrist=meta['wrist'],hand=digest(model),source=meta['world'],probes=PROBES.tolist(),length=LENGTH))
    rows = []
    positions = []
    def measure(name,move):
        w,failure = simulate(start,left,right,previous,grid,directions @ move)
        value,point = reward(w,failure)
        row = dict(name=name,move_mm=move.tolist(),failure=failure,samples=len(w['qpos']),reward=value,
                   position_mm=point.tolist() if point is not None else None)
        print(folder.name,row,flush=True)
        with (dest/(name+'.npz')).open('xb') as f:
            np.savez_compressed(f,**w,directions=directions,nominal=grid)
        rows.append(row)
        return w,point
    for i,probe in enumerate(PROBES):
        w,point = measure(f'probe{i}',probe)
        if not i:
            control = w
            if folder.name.startswith('wstroke'):
                with np.load(folder/'base6/world.npz') as data,np.load(folder/'base6/packets.npz') as packets:
                    for k in KEYS:
                        np.testing.assert_array_equal(control[k],data[k][:LENGTH])
                    np.testing.assert_array_equal(control['desired'],packets['desired'][:LENGTH])
                    np.testing.assert_array_equal(grid,data['nominal'][:LENGTH])
        positions.append(point)
    matrix = None
    if all(p is not None for p in positions):
        jac,move = update(np.stack(positions))
        matrix = jac.tolist()
        measure('proposal',move)
    repeated,_ = measure('repeat',PROBES[0])
    for k in control:
        np.testing.assert_array_equal(control[k],repeated[k])
    save(dest/'results.json',dict(seed=meta['seed'],training_only=True,rows=rows,jacobian=matrix,exact_repeat=True))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('root','folder','wrist','dest'):
        p.add_argument(k,type=Path)
    study(**vars(p.parse_args()))
