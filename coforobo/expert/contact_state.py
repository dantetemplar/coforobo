"""Training-only starts from a real loaded carry, never used to score a cycle."""
from __future__ import annotations

import mujoco as mj
import numpy as np

SPEC = mj.mjtState.mjSTATE_INTEGRATION
LOADS = ('ctrl','grip_n','right_n','fork_pads_n','base_n','pad_n','palm_n','tamp_n','park_n')


def snapshot(env):
    c = env.cell
    bed = c.powder
    if bed.grains is not None or not c.returned or bed.bound or c.dose!=1. or env.tick%100:
        raise ValueError('Expected deposited, uncompressed column episode')
    state = np.empty(mj.mj_stateSize(env.model,SPEC))
    mj.mj_getState(env.model,c.data,state,SPEC)
    return dict(seed=env.domain.seed,tick=env.tick,state=state,prev=c.prev.copy(),preload=c.preload,
                center=c.center.copy(),alignment=c.alignment.copy(),last_action=env.last_action.copy(),
                h=bed.h.copy(),lost=bed.lost,last=bed.last.copy(),vel=bed.vel.copy(),
                **{k:c.trace[k][-1] for k in LOADS})


def restore(env,path,horizon_steps,pushes=None):
    with np.load(path) as a:
        t = int(a['tick'])
        if int(a['seed'])!=env.domain.seed or t%100:
            raise ValueError('Wrong carry snapshot')
        env.reset(tick=t,horizon_steps=horizon_steps,pushes=pushes)
        c = env.cell
        bed = c.powder
        if bed.grains is not None or not c.returned or bed.bound or c.dose!=1.:
            raise ValueError('Unexpected material state')
        bed.h[:],bed.last,bed.vel,bed.lost = a['h'],a['last'],a['vel'],float(a['lost'])
        bed.update_heights()
        bed.apply(c.model,c.dose)
        c.payload()
        mj.mj_setState(c.model,c.data,a['state'],SPEC)
        c.preload = float(a['preload'])
        c.prev[:],c.center[:],c.alignment[:] = a['prev'],a['center'],a['alignment']
        env.last_action[:] = a['last_action']
        # Only the last contact sample is needed. Keep the 100 ms clock aligned.
        for key in LOADS:
            c.trace[key].extend([None]*99+[a[key]])
        env.events.add('landing')
        return dict(tick=t,loaded=True)
