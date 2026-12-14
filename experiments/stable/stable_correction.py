"""Offline relabelling on learner histories, not a component of the deployed policy.

Pose privilege is used only here. Re-query the IK target for an untouched
holder from the learner's observed physical state. Never treat a nominal IK
plan as a corrective demonstration after contact.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import PROFILES, save
from experiments.common.press_cell import Station
from experiments.stable.stable_examples import labels
from experiments.stable.stable_net import STRIDE, LAGS, KNOTS
from experiments.continuous.stream_examples import targets
from experiments.common.tool_geometry import load
from experiments.stable.train_stable_sight import metric


def align(prior, expert):
    """Find the closest expert state from the available control history alone.

    This is offline matching to label a corrective action, never an actor input.
    Rather than matching a single possibly identical wrist configuration, match
    the shape of the preceding motion. Repeated stationary matches are rejected.
    """
    lags = np.asarray(LAGS)
    observed = prior[np.maximum(0,len(prior)-1-lags)]
    candidate = np.arange(0,len(expert)-KNOTS+1,STRIDE*10)
    desired = expert[np.maximum(0,candidate[:,None]-10*lags)]
    errors = np.linalg.norm(desired-observed[None],axis=-1)
    distance = errors.mean(1)+.25*errors[:,-1]
    ids = np.argsort(distance)
    if distance[ids[0]] > .2 or distance[ids[1]]-distance[ids[0]] < .002:
        return None
    return int(candidate[ids[0]])


def correct(folder, dest):
    info = json.loads((folder/'initial.json').read_text())
    cfg = Station.from_record(info['domain'])
    if cfg.seed >= 1000000000 or info['scope'] != 'prefix-only':
        raise ValueError('Not a training roll-in')
    dest.mkdir(exist_ok=False,parents=True)
    with np.load(folder/'world.npz') as w:
        qpos, grip, issued = w['qpos'],w['grip_n'],w['desired']
    with np.load(folder/'observations.npz') as w:
        ticks,previous,sensors,frames = (w[k] for k in ('ticks','previous','sensors','rgb'))
    if not np.all(np.diff(ticks)==100) or not np.array_equal(issued[ticks-1].astype('f'),previous):
        raise ValueError('Issued command history mismatch')
    m, _ = cfg.build()
    hand = load(PROFILES)['left']
    teacher,_ = labels(m,cfg,hand)
    all_angles = teacher[:,17:38]
    before = int(np.flatnonzero(grip.max(1)>.05)[0]) if np.any(grip>.05) else len(qpos)
    applied = []
    skip = 0
    for j in range(0,len(ticks),STRIDE):
        t = int(ticks[j])
        if t>=before:
            break
        k = align(previous[:j+1,17:38],all_angles)
        if k is None:
            skip += 1
            continue
        # Query the unassisted object only on the mat and before any touch.
        q = qpos[t]
        if abs(q[55]-qpos[0,55])>.0003 or abs(q[57:59]).max()>.003:
            skip += 1
            continue
        pose = (*q[53:55],45.+np.degrees(2*np.arctan2(q[59],q[56])))
        proposal = targets(m,pose,hand)[::10,17:38]
        if k+KNOTS>len(proposal):
            skip += 1
            continue
        goal = proposal[k:k+KNOTS].copy()
        shift = previous[j,17:38]-goal[0]
        if abs(shift).max()>.07:
            skip += 1
            continue
        # Blend toward teacher, retaining the already issued first sample.
        u = np.linspace(0.,1.,KNOTS)[:,None]
        goal += (1-u*u*(3.-2.*u))*shift
        if np.max(abs(np.diff(goal,axis=0)))>.035:
            skip += 1
            continue
        history = np.maximum(0,j-np.asarray(LAGS))
        applied.append((sensors[history,-1],previous[history],frames[j],goal))
    if applied:
        sensor,prior,rgb,action = zip(*applied)
        with (dest/'data.npz').open('xb') as f:
            np.savez_compressed(f,sensors=sensor,previous=prior,rgb=rgb,targets=action)
    # Diagnostic only: where did the actuator targets deviate from the nominal
    # teacher on this reset? Exclude time outside the actual applied prefix.
    times = np.arange(0,len(issued)-ticks[0],10)
    ix = times//10
    pred, target = issued[ticks[0]+times,17:38], all_angles[ix]
    wrist_error = {}
    for key, group, joints in [('left',0,slice(0,7)),('right',2,slice(14,21))]:
        diff = metric(m,group,pred[:,joints])-metric(m,group,target[:,joints])
        d = np.linalg.norm(diff[:,:3],axis=1)
        wrist_error[key] = dict(p95_mm=float(np.percentile(d,95)),peak_mm=float(d.max()),
                                peak_at_ms=int(times[d.argmax()]),
                                grasp_mm=float(d[320]) if len(d)>320 else None)
    stats = dict(seed=cfg.seed,first_contact_or_end=before,corrected=len(applied),skipped=skip,
                 source=digest(folder/'observations.npz'),wrist=wrist_error)
    save(dest/'stats.json',stats)
    print(stats,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('dest',type=Path)
    correct(**vars(p.parse_args()))
