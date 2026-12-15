"""Physical development diagnostics only. A grinding prefix cannot pass a cycle."""


from __future__ import annotations

import numpy as np

from coforobo.audit.barista import assess
from coforobo.env.bare import VERSION, BareStation
from coforobo.types import JsonObject, Trace


def first(mask: np.ndarray) -> int | None:
    ids = np.flatnonzero(mask)
    return int(ids[0]) if len(ids) else None


def evaluate(w: Trace, domain: BareStation, failure: str | None, anchor: int | None) -> JsonObject:
    q = w['qpos']
    n = len(q)
    height = q[:,55]-q[0,55]
    tilt = np.degrees(np.arccos(np.clip(1.-2.*np.square(q[:,57:59]).sum(1),-1.,1.)))
    grip = w['grip_n'].min(1)>.5
    mat = w['mat_n']
    fork = w['fork_n']
    np.testing.assert_array_equal(mat,w['base_n']+w['handle_mat_n'])
    lift = first(height>.003)
    arrival = first(fork>.25)
    high = first((height>.11)&(mat<.1)&(tilt<=3.)&grip&(fork<.25))
    end = arrival if arrival is not None else n
    gaps = int((~grip[lift:]).sum()) if lift is not None else None
    separate = bool(high is not None and high<end and gaps==0 and (mat[high:end]<.1).all())
    log = {k:w[k] for k in ('grip_n','fork_n','mat_n','pad_n','travel','basket_xyz','steady','dose','ctrl')}
    log.update(qpos=q[:,:60],dt=.001)
    grinding = assess(log,np.asarray(domain.pose),None,vectors=w['force_vectors'],failure=failure,
                      variable_native=True,bare_seed=domain.seed)
    completed = bool(separate and anchor and n==28200+domain.rgb_lag_ms and grinding['task_success'])
    return dict(tool=VERSION,scope='pickup and loaded return only',eligible=False,physical=False,
                samples=n,failure=failure,return_tick=anchor,level_lift=separate,lift_ms=lift,
                high_level_ms=high,fork_ms=arrival,grip_gaps_ms=gaps,grinding=grinding,
                through_return=completed,tilt_at_peak_lift_deg=float(tilt[height.argmax()]),
                tilt_end_deg=float(tilt[-1]),peak_fork_N=float(fork.max()),button_mm=float(w['travel'].max()*1000))
