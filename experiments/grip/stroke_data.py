"""Pressure supervision at states actually visited by an autonomous policy.

Offline only. Reconstruct the physical prefix with the learner's own targets and
learned left servo. Continue without a reset, this time querying the privileged
right-hand teacher. Never counts as an autonomous tamp or a full task success.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from coforobo.perception.dino_encoder import digest
from coforobo.world.pickup_motion import arm_bounds
from experiments.common.cell_teacher import save
from experiments.common.held_press import HeldTamp
from experiments.grip.loaded_servo import install
from experiments.common.press_cell import Station
from experiments.common.proprio import Packet


def snapshot(folder,wrist,c,nominal,dest):
    """Keep a matched pre-contact branch with all filters for local experiments."""
    from experiments.common.stable_physics import checkpoint
    from experiments.common.carry_data import filters
    from experiments.common.support_net import Support
    from experiments.bare.heel_net import Servo
    import torch
    tick = len(c.trace['ctrl'])
    if tick%100:
        raise ValueError('Require aligned checkpoint')
    dest.mkdir(exist_ok=False,parents=True)
    state = filters(c)
    history = c.controller.history
    if wrist:
        layout = torch.load(wrist,weights_only=True,map_location='cpu').get('layout','scalar')
        servo = Support(wrist) if layout=='vector' else Servo(wrist)
        applied = np.stack([servo.correct(q,history[i][0]) for i,q in enumerate(nominal[1:])])
        np.testing.assert_array_equal(applied,[h[6] for h in history[1:]])
        state.update(offset=servo.offset,request=servo.request,samples=servo.samples,wrist_filtered=servo.filtered)
    with (dest/'filters.npz').open('xb') as f:
        np.savez(f,**state)
    checkpoint(c,dest,tick)
    c.controller.history = history
    info = json.loads((folder/'initial.json').read_text())
    save(dest/'source.json',dict(source=str(folder),hash=digest(folder/'world.npz'),tick=tick,
                                 domain=info['domain'],wrist=info.get('wrist')))


def reproduce(folder,wrist,branch=None,hand=None):
    info = json.loads((folder/'initial.json').read_text())
    if info.get('hand')!=(digest(hand) if hand else None):
        raise ValueError('Different learner hand')
    if hand:
        from experiments.feedback.audit_hands import check
        check(folder,wrist,hand)
    if (info['scope']!='full-development' or info['domain']['seed']>=1000000000 or
            'intervention' in info or info.get('wrist')!=(digest(wrist) if wrist else None)):
        raise ValueError('Require a development record with the correct wrist weights')
    cfg = Station.from_record(info['domain'])
    # The boundary is for offline supervision only. Use the end of the nominal
    # descent to above the coffee, *prior* to any material contact.
    tick = cfg.rgb_lag_ms+45150
    with np.load(folder/'world.npz') as data:
        stream = 'nominal' if wrist else 'desired'
        if len(data[stream])<=tick:
            raise ValueError('Learner never reached the candidate pressure query')
        expected = {k:data[k][:tick] for k in ('qpos','qvel','ctrl','grip_n','heel_n','base_n','dose','depth')}
        goals = data[stream][:tick]
        if hand:
            # Reproduce the exact learner prefix, including the verified
            # pressure controller outputs already issued before the query.
            goals[:,31:] = data['desired'][:tick,31:]
        final = data['qpos'][tick]
    t = HeldTamp(cfg)
    c = t.cell
    if c.support_n:
        raise ValueError('Teacher support forbidden here')
    nominal = install(c,wrist) if wrist else None
    q = np.zeros(t.model.nq)
    for i,angles in enumerate(goals):
        if branch and i==45000:
            snapshot(folder,wrist,c,nominal,branch)
        q[c.pos] = angles
        error = c.step(q)
        if error:
            raise ValueError((i,error))
    np.testing.assert_array_equal(c.data.qpos,final)
    for k,target in expected.items():
        np.testing.assert_array_equal(c.trace[k],target)
    rel = final[60:63]-final[53:56]
    if (not c.returned or c.dose!=1. or t.bed.depth.any() or not .006<rel[2]<.022 or
            np.linalg.norm(rel[:2])>.004 or c.trace['park_n'][-1]>.1):
        raise ValueError('Not above the basket before contact')
    t.last = t.model.qpos0.copy()
    t.last[c.pos] = c.prev
    t.vertical = t.last[None].copy()
    t.closed = t.last[45:52].copy()
    t.limits = arm_bounds(t.model,'right')
    t.limits[1,1] = .42
    return t,nominal,dict(source=str(folder),world=digest(folder/'world.npz'),seed=cfg.seed,
                          teacher_from_ms=tick,exact=list(expected),wrist=info.get('wrist'),hand=info.get('hand'),
                          scope='offline-privileged-stroke-only')


def assess(w,start):
    q = w['qpos'][start:]
    if not len(q):
        return {'usable':False}
    rel = Rotation.from_quat(q[:,[57,58,59,56]]).inv().apply(q[:,60:63]-q[:,53:56])
    force = w['tool_forces'][start:,2,2]
    active = force>.5
    support = (w['base_n'][start:]>.5)&(w['heel_n'][start:]>.1)
    gap = np.linalg.norm(rel[:,:2],axis=1)*1000
    return dict(peak_N=float(force.max()),active_samples=int(active.sum()),
                unsupported_ms=int((active&~support).sum()),start_mm=(rel[0]*1000).tolist(),
                max_offset_mm=float(gap[active].max(initial=0.)),end_mm=(rel[-1]*1000).tolist(),
                min_heel_N=float(w['heel_n'][start:][active].min()) if active.any() else None)


def collect(folder,wrist,dest,hand=None):
    dest.mkdir(exist_ok=False,parents=True)
    t,nominal,info = reproduce(folder,wrist,dest/'branch',hand)
    save(dest/'source.json',info)
    print(info,flush=True)
    c = t.cell
    tick = t.tick
    failure = None
    try:
        t.press()
    except (ValueError,RuntimeError,FloatingPointError) as e:
        failure = str(e)
    prior = 3000
    interval = slice(tick-prior,t.tick)
    w = {k:np.asarray(c.trace[k][interval]) for k in ('qpos','qvel','tool_forces','base_n','heel_n','right_n',
                                                      'palm_n','grip_n','depth','patch_n','ctrl')}
    history = c.controller.history[interval]
    w['desired'] = np.stack([h[6] for h in history])
    # In teacher continuations 'nominal' is the input of the left servo.
    # Keep the genuine prior actor stream separately for residual supervision.
    w['nominal'] = np.stack(nominal[interval]) if wrist else w['desired']
    if hand:
        with np.load(folder/'world.npz') as data:
            w['actor_input'] = data['nominal'][tick-prior:tick]
    w.update({k:np.stack([getattr(h[0],k) for h in history]) for k in Packet.__annotations__})
    with (dest/'labels.npz').open('xb') as f:
        np.savez_compressed(f,**w)
    report = dict(failure=failure,steps=t.tick-tick,prior=prior,stages=t.stages,
                  autonomous=False,**assess(w,prior))
    save(dest/'report.json',report)
    print(report,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('folder','wrist','dest'):
        p.add_argument(k,type=Path)
    p.add_argument('--hand',type=Path)
    args = p.parse_args()
    if str(args.wrist)=='none':
        args.wrist = None
    collect(**vars(args))
