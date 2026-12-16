"""Reduce 1 ms controller logs to causal 10 Hz LeRobot decision rows."""
from __future__ import annotations

import numpy as np

WINDOW = 10
STEP_MS = 10
STRIDE = WINDOW * STEP_MS


def history_ticks(decisions,lag):
    return np.maximum(0,np.asarray(decisions)[...,None]-lag-np.arange(WINDOW-1,-1,-1)*STEP_MS)


def windows(sensors,desired,decisions,lag,*,servo=False):
    """Use only sensed history and the previous command in observations."""
    if sensors.shape!=(len(desired),221) or desired.shape[1:]!=(45,) or not 1<=lag<STRIDE:
        raise ValueError('Expected aligned H2 telemetry')
    if not len(decisions) or decisions[0]<1 or decisions[-1]>=len(desired) or np.any(np.diff(decisions)!=STRIDE):
        raise ValueError('Invalid decision timestamps')
    history = sensors[history_ticks(decisions,lag)]
    future = decisions[:,None]+STEP_MS*np.arange(WINDOW)
    valid = future<len(desired)
    out = {'observation.state':np.column_stack((history[:,-1],desired[decisions-1])),
           'observation.state_hf':history,
           'action':desired[future.clip(max=len(desired)-1)].reshape(len(decisions),-1),
           'target.valid':valid.astype('int64')}
    if servo:
        # Preserve the student encoder's 50 Hz end-of-interval supervision.
        end = decisions[:,None]+np.arange(19,100,20)
        out['target.servo'] = desired[end.clip(max=len(desired)-1)].reshape(len(decisions),-1)
    return out


def privileged(world,domain,frames):
    """Sim-only labels at exposure, before the next integration. No future contacts."""
    t = np.arange(frames)*STRIDE
    q = world['qpos']
    v = world['qvel']
    if t[-1]>=len(q) or len(q)!=len(v):
        raise ValueError('World/decision length mismatch')
    poses = q[t,-14:].reshape(-1,2,7).copy()
    poses[:,:,3:] *= np.where(poses[:,:,3:4]<0,-1.,1.)
    # Contact rows belong to completed steps. There is no latch before tick zero.
    ids = t[:,None]-1-STEP_MS*np.arange(WINDOW-1,-1,-1)
    loads = np.column_stack([world[k] for k in ('grip_n','base_n','fork_n','pad_n','tamp_n','patch_n')])
    forces = loads[ids.clip(min=0)]
    forces[ids<0] = 0.
    def last(key):
        a = world[key][(t-1).clip(min=0)].copy()
        a[0] = 0.
        return a
    def constant(x):
        return np.broadcast_to(np.asarray(x,dtype='f'),(frames,len(x)))
    start = q[0].copy()
    for i in (start.size-11,start.size-4):
        if start[i]<0:
            start[i:i+4] *= -1
    if q.shape[1]==67 and start[3]<0:
        start[3:7] *= -1
    return {'privileged.object_pose':poses.astype('f'),
            'privileged.object_vel':v[t,-12:].reshape(-1,2,6).astype('f'),
            'privileged.contact_force':forces.astype('f'),
            'privileged.tamp_depth':last('depth').astype('f'),
            'privileged.dispensed_mass':(last('dose')*.018).astype('f'),
            'privileged.seed':np.full(frames,domain['seed'],dtype=np.int64),
            'privileged.initial_qpos':constant(start),'privileged.initial_qvel':constant(v[0]),
            'privileged.sim_params':constant([*domain['friction'],domain['pad_time'],domain['gain'],
                                              *domain['com'],domain['light'],*domain['tint'],
                                              domain['noise'],domain['lag_ms'],domain['rgb_lag_ms']])}
