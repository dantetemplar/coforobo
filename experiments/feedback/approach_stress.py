"""Local physical disturbance study. Never a full or ordinary autonomous run.

From the same learner state before pressure, compare free-tamper displacement
with live and counterfactually frozen right corrections. Frozen here means
reusing just that arm's *quiet* output sequence, for a negative control only.
Both branches keep live physics, body stabilization, and the left controller.
No external wrench, schedule, object signal or recorded output enters Hand.
"""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from coforobo.perception.dino_encoder import digest
from experiments.common.carry_data import branch
from experiments.common.cell_teacher import save
from experiments.common.compress_net import Hand
from experiments.common.proprio import Packet
from experiments.common.stable_review import load

START = 450
WIDTH = 50
LENGTH = 1250
FORCE = .6
RIGHT = np.r_[31:38,39,42]
KEYS = ('qpos','qvel','ctrl','base_n','heel_n','grip_n','right_n','palm_n','park_n','tool_forces')


def wrench(step,sign):
    if sign not in (-1,0,1):
        raise ValueError('Different intervention')
    return FORCE*sign if START<=step<START+WIDTH else 0.


def warm(folder,model):
    meta = load(folder/'branch/source.json')
    source = Path(meta['source'])
    tick = meta['tick']
    if tick!=45000 or meta['domain']['seed']>=10**9 or digest(source/'world.npz')!=meta['hash']:
        raise ValueError('Need exact 45 s development checkpoint')
    right = Hand(model)
    with np.load(source/'packets.npz') as data,np.load(source/'world.npz') as log:
        signals = {k:data[k][:tick] for k in Packet.__annotations__}
        nominal = log['nominal'][:tick]
    for i,base in enumerate(nominal[1:]):
        right.correct(base,Packet(**{k:v[i] for k,v in signals.items()}))
    return right


def run(folder,wrist,initial,sign,freeze=None):
    cell,left,previous,goals,source,tick = branch(folder/'branch',wrist)
    if cell.support_n or cell.domain.pulse or tick!=45000 or len(goals)<LENGTH:
        raise ValueError('No unmodified prefix of sufficient length')
    right = copy.deepcopy(initial)
    tool = cell.model.body('tamper').id
    target = np.zeros(cell.model.nq)
    force = []
    failure = None
    lo,hi = cell.model.actuator_ctrlrange.T
    for i,base in enumerate(goals[:LENGTH]):
        actual = left.correct(base,previous)
        response = right.correct(base,previous) if freeze is None else freeze[i]
        actual[RIGHT] = response[RIGHT]
        if not np.isfinite(actual).all() or (actual<lo-1.e-7).any() or (actual>hi+1.e-7).any():
            raise ValueError('Out of bounds')
        force.append(wrench(i,sign))
        cell.data.xfrc_applied[tool,1] = force[-1]
        target[cell.pos] = actual
        try:
            failure = cell.step(target)
        except (ValueError,RuntimeError,FloatingPointError) as exc:
            failure = str(exc)
        if failure:
            break
        previous = cell.controller.history[-1][0]
    n = len(cell.trace['ctrl'])
    world = {k:np.asarray(cell.trace[k][:n]) for k in KEYS}
    world.update(nominal=goals[:n],desired=np.stack([h[6] for h in cell.controller.history[:n]]),
                 force_y=np.asarray(force[:n]),touch=np.stack([h[0].touch for h in cell.controller.history[:n]]))
    if n<=START or (n<LENGTH and not failure):
        raise ValueError('Missing post-pulse physics')
    return world,failure


def offset(q):
    frame = Rotation.from_quat(q[:,[57,58,59,56]]).inv()
    return 1000.*frame.apply(q[:,60:63]-q[:,53:56])


def assess(world,quiet,sign,frozen,failure):
    n = len(world['qpos'])
    for k in (*KEYS,'touch','desired'):
        np.testing.assert_array_equal(world[k][:START],quiet[k][:START])
    np.testing.assert_array_equal(world['nominal'],quiet['nominal'][:n])
    np.testing.assert_array_equal(world['force_y'],[wrench(i,sign) for i in range(n)])
    actual = world['desired'][:,RIGHT]
    diff = np.max(abs(actual-quiet['desired'][:n,RIGHT]),axis=1)*1000
    if frozen and np.any(diff):
        raise ValueError('Control action not frozen')
    response = np.flatnonzero(diff>1.e-6)
    rel = offset(world['qpos'])
    baseline = offset(quiet['qpos'][:n])
    displacement = np.linalg.norm(rel[:,:2]-baseline[:,:2],axis=1)
    free = world['tool_forces'][:,2,2]<.5
    if not free[:START+WIDTH].all() or np.any(world['park_n'][:START+WIDTH]>.1):
        raise ValueError('Not a free-air disturbance')
    return dict(samples=n,failure=failure,force_N=sign*FORCE,frozen=bool(frozen),
                change_ms=int(response[0]-START) if len(response) else None,
                max_delta_mrad=float(diff.max()),peak_displacement_mm=float(displacement.max()),
                residual_500_ms_mm=float(displacement[START+WIDTH+500]) if n>START+WIDTH+500 else None,
                final_offset_mm=float(np.linalg.norm(rel[-1,:2])),final_z_mm=float(rel[-1,2]),
                first_bed_ms=int(np.argmax(~free)) if not free.all() else None)


def study(root,index,dest):
    torch.set_num_threads(1)
    folder = root/f'wstroke{index}'
    wrist,hand = root/'wrist7/wrist.pt',root/'fine6/hand.pt'
    info = load(folder/'base6/result.json')
    if (info['hand']!=digest(hand) or info['recorded']<LENGTH or load(folder/'source.json')['wrist']!=digest(wrist)
            or not info['projected'] or info['donor'] or info['autonomous']):
        raise ValueError('Wrong baseline')
    dest.mkdir(exist_ok=False,parents=True)
    seed = info['seed']
    save(dest/'plan.json',dict(scope='local stress only; not autonomous',seed=seed,hand=digest(hand),wrist=digest(wrist),
                               start=START,width=WIDTH,force=FORCE,horizon=LENGTH))
    initial = warm(folder,hand)
    quiet,error = run(folder,wrist,initial,0)
    if error or len(quiet['qpos'])!=LENGTH:
        raise ValueError('Quiet prefix failed')
    with np.load(folder/'base6/world.npz') as data,np.load(folder/'base6/packets.npz') as packets:
        for k in (*KEYS,'nominal'):
            np.testing.assert_array_equal(quiet[k],data[k][:LENGTH])
        for k in ('desired','touch'):
            np.testing.assert_array_equal(quiet[k],packets[k][:LENGTH])
    rows = {}
    for label,sign,frozen in [('quiet',0,False),('minus',-1,False),('minus_fixed',-1,True),
                              ('plus',1,False),('plus_fixed',1,True)]:
        if sign:
            world,failure = run(folder,wrist,initial,sign,quiet['desired'] if frozen else None)
        else:
            world,failure = quiet,None
        with (dest/(label+'.npz')).open('xb') as f:
            np.savez_compressed(f,**world)
        rows[label] = assess(world,quiet,sign,frozen,failure)
        print(label,rows[label],flush=True)
    save(dest/'report.json',dict(seed=seed,local_only=True,rows=rows))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('index',type=int,choices=range(4))
    p.add_argument('dest',type=Path)
    args = p.parse_args()
    study(**vars(args))
