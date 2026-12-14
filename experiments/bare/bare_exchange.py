"""Development counterfactual only: exchange observed stereo streams, not states.

Each original autonomous trace is the control. Replay the recipient's reset,
then present another scene's synchronized image crops to the frozen actor.
Joint, torque, IMU and tactile observations remain live. No retries or scoring
as a new ordinary trial. The four donors are a fixed cyclic permutation.
"""
import argparse
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.bare import BareEnv
from experiments.common.cell_teacher import save
from experiments.stable.stable_actor import Actor
from experiments.common.stable_review import load

QUERIES = 65


def diagnostic(q,grip,fork,mat):
    z = q[:,55]-q[0,55]
    angle = np.degrees(np.arccos(np.clip(1.-2.*np.square(q[:,57:59]).sum(1),-1.,1.)))
    free = (mat<.1)&(fork<.25)
    high = (z>.110)&(angle<=3.)&free
    gap = (grip.min(1)<=.5)&(np.maximum.accumulate(z)>.003)
    return dict(level_lift=bool(high.any() and not gap.any()),max_lift_mm=float(z.max()*1000),
                high_ms=int(high.sum()),lost_ms=int(gap.sum()),tilt_end_deg=float(angle[-1]))


def run(root,index):
    plan = load(root/'lift_plan.json')
    if plan['seeds']!=list(range(17853100,17853104)) or not plan['no_retries']:
        raise ValueError('Different control group')
    name = 'lift'+str(index)
    receiver = root/name
    donor = root/f'lift{(index+1)%4}'
    dest = root/f'exchange{index}'
    weights = root/plan['actor']/'actor.pt'
    visual = root/plan['visual']/'visual.npz'
    controls = load(root/'lift_review.json')
    if controls['weights']!=dict(actor=digest(weights),visual=digest(visual)):
        raise ValueError('Different frozen model')
    for folder in (donor,receiver):
        if (load(folder/'initial.json')['weights']!=controls['weights'] or
                digest(folder/'observations.npz')!=load(root/(folder.name+'_actor.json'))['observations']):
            raise ValueError('Different stereo source')
    with np.load(donor/'observations.npz') as data:
        frames = data['rgb'][:QUERIES]
    if len(frames)!=QUERIES:
        raise ValueError('Truncated donor stream')
    seed = plan['seeds'][index]
    dest.mkdir(exist_ok=False)
    save(dest/'initial.json',dict(scope='stereo intervention only',seed=seed,donor=donor.name,
                                  recipient=name,weights=controls['weights'],donor_hash=digest(donor/'observations.npz')))
    with BareEnv(seed) as env:
        c = env._cell
        actor = Actor(weights,visual,c.model.actuator_ctrlrange,gpu=True)
        obs = env.observe()
        while obs['rgb'] is None and not env.failure:
            obs = env.step(obs['previous'])
        prefix = env._tick
        with np.load(receiver/'observations.npz') as data:
            np.testing.assert_array_equal(obs['sensors'],data['sensors'][0])
            np.testing.assert_array_equal(obs['previous'],data['previous'][0])
            np.testing.assert_array_equal(prefix,data['ticks'][0])
        records = []
        try:
            for frame in frames:
                if env.failure:
                    break
                obs['rgb'][:,192:336,160:336] = frame
                records.append((obs['sensors'],obs['previous']))
                obs = env.step(actor.act(obs))
        except (ValueError,RuntimeError,FloatingPointError) as exc:
            env.failure = str(exc)
        n = len(c.trace['ctrl'])
        trace = {k:np.asarray(v[:n]) for k,v in c.trace.items()}
        trace['nominal'] = np.stack([h[6] for h in c.controller.history[:n]])
        sensors,previous = zip(*records,strict=True)
        with (dest/'world.npz').open('xb') as f:
            np.savez_compressed(f,**trace,sensors=sensors,previous=previous,end_qpos=c.data.qpos)
        keys = ('qpos','grip_n','fork_n','mat_n')
        with np.load(receiver/'world.npz') as data:
            for k in (*keys,'ctrl','qvel','nominal'):
                np.testing.assert_array_equal(trace[k][:prefix],data[k][:prefix])
            diff = abs(trace['nominal']-data['nominal'][:n]).max(1)
            before = diagnostic(*(data[k][:prefix+QUERIES*100] for k in keys))
        changed = np.flatnonzero(diff>1.e-6)
        result = dict(ordinary=False,seed=seed,samples=n,exact_initial_ms=prefix,failure=env.failure,
                      first_change_ms=int(changed[0]) if len(changed) else None,
                      control=before,altered=diagnostic(*(trace[k] for k in keys)))
        save(dest/'result.json',result)
        print(result,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('index',type=int,choices=range(4))
    args = p.parse_args()
    run(args.root,args.index)
