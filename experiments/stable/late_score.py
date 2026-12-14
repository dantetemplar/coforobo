"""Out-of-band diagnostics through the first physical tamper lift, not a full cycle."""
import numpy as np
from scipy.spatial.transform import Rotation

from experiments.common.barista import assess


def grinding(w, cfg, failure, anchor=None):
    n = len(w['ctrl']) if anchor is None else anchor
    if not 0 < n <= len(w['ctrl']):
        raise ValueError('Bad prefix')
    prefix = {k:w[k][:n] for k in ('grip_n','fork_n','mat_n','pad_n','travel','basket_xyz',
                                    'steady','dose','ctrl')}
    prefix.update(qpos=w['qpos'][:n,:60],dt=.001)
    return assess(prefix,cfg.pose,None,vectors=w['force_vectors'][:n],
                  failure=failure if anchor is None else None,variable_native=True)


def score(w, cfg, failure, anchor):
    grind = grinding(w,cfg,failure,anchor)
    q = w['qpos']
    n = len(q)
    picked = np.flatnonzero(q[:,55]-q[0,55]>.003)
    start = int(picked[0]) if len(picked) else n
    gaps = int((w['grip_n'][start:].min(1)<=.5).sum())
    land = np.flatnonzero((np.arange(n)>=(anchor or n)) & (w['base_n']>.5) & (w['heel_n']>.1))
    z = q[:,62]-q[0,62]
    airborne = z>.003
    right = w['right_n'].sum(1)+w['palm_n']
    lost = int((airborne & ((right<=.5) | (w['park_n']>.1))).sum())
    on_mat = (w['base_n']>.5) & (w['heel_n']>.1)
    held = (z>.090) & (w['park_n']<.1) & (right>.5)
    posture = Rotation.from_quat(q[:,[57,58,59,56]])
    yaw = 45.+posture.as_euler('ZYX',degrees=True)[:,0]
    turn = float(yaw[-1]-yaw[0])
    heights = w['fields']
    first = min((anchor or n)//100,len(heights)-1)
    before = float(heights[first].std()*1000.)
    after = float(heights[-1].std()*1000.)
    issues = [failure] if failure else []
    if not grind['task_success'] or not anchor:
        issues.append('Missing stable loaded return')
    if gaps or not len(picked):
        issues.append('Incomplete continuous left grip')
    if not len(land) or not np.all(on_mat[-500:]):
        issues.append('Missing bottom or heel support')
    if not -15. < yaw[-1] < -5.:
        issues.append('Missing turn')
    if not after < before or float(w['spill'])>.02:
        issues.append('No measured improvement of loose distribution or spill')
    if lost or not np.all(held[-100:]):
        issues.append('Missing continuous tamper lift')
    return dict(grinding=grind['task_success'],through_lift=not issues,errors=issues,
                before_mm=before,after_mm=after,spill=float(w['spill']),left_gaps_ms=gaps,
                landed_ms=int(land[0]) if len(land) else None,yaw_deg=float(yaw[-1]),turn_deg=turn,
                support_at_end_N=[float(w[k][-1]) for k in ('base_n','heel_n')],
                heel_gaps_during_lift_ms=int((airborne & ~on_mat).sum()),
                holder_xyz_mm=(q[-1,53:56]*1000).tolist(),tamper_lift_mm=float(z[-1]*1000),
                max_tamper_lift_mm=float(z.max()*1000),right_gaps_ms=lost,
                peak_palm_N=float(w['palm_n'].max()),peak_right_N=float(right.max()))
