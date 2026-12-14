"""Extend offline arm supervision to a supported landing with a coordinated lean.

Training and scoring only. No path, IK, world data or stage input in Actor.
Four physical training continuations supply an average wrist motion; use
relative wrist frames to transport it to each training grasp independently.
"""
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from coforobo.perception.dino_encoder import digest
from experiments.bare.bare_labels import Chain,smooth
from experiments.bare.bare_prefix import evaluate as grind
from experiments.stable.late_net import JOINTS
from experiments.grip.pair_feedback import Arms
from experiments.common.stable_review import load


def anchors(root):
    targets = []
    for i in range(4):
        folder = root/f'smooth{i}'
        data = load(folder/'source.json')
        report = load(folder/'report.json')
        source = root/f'clear{i}'
        if (Path(data['source'])!=source or digest(source/'world.npz')!=data['world'] or
                data['autonomous'] or report['autonomous'] or report['failure'] or report['samples']!=8050 or
                report['seed']!=17853300+i or report['grip_min_N']<=.5 or report['handle_peak_N']!=0. or
                report['bottom_min_last500_N']<=.5 or report['spread_before_mm']<=report['spread_after_mm']):
            raise ValueError('Missing supported offline landing')
        with np.load(folder/'world.npz') as w,np.load(source/'world.npz') as p:
            y = w['nominal'][::10]
            np.testing.assert_array_equal(y[0],p['nominal'][-1])
            targets.append(y)
    return np.mean(targets,axis=0)


def transfer(chain,start,ref):
    # Position and orientation are wrist quantities in the torso frame. The
    # training reference already includes the common change of torso pitch.
    goal = np.broadcast_to(ref,(len(start),*ref.shape)).copy()
    v = 1.-smooth((np.arange(385)-140)/190.)
    initial = start[:,17:24]
    nominal = ref[:385,17:24]
    p,r,_ = chain.fk(nominal)
    xyz,rot,_ = chain.fk(initial)
    dq = initial-nominal[0]
    rel = Rotation.from_matrix(rot @ r[0].T).as_rotvec()
    angle = Rotation.from_rotvec((rel[:,None,:]*v[None,:,None]).reshape(-1,3)).as_matrix()
    target = (p[None]+(xyz-p[0])[:,None]*v[None,:,None]).reshape(-1,3)
    wrist = angle @ np.tile(r,(len(start),1,1))
    guess = nominal[None]+dq[:,None,:]*v[None,:,None]
    q,mm,deg = chain.solve(guess.reshape(-1,7),target,wrist)
    diff = q.reshape(len(start),-1,7)-guess
    # Dampen null-space transitions of IK, not the distribution orbits.
    # Smooth bounded angles themselves: filtering a residual and adding a
    # curved reference can overshoot the joint limit at a saturated wrist.
    solved = guess+diff
    filtered = gaussian_filter1d(solved,3.2,axis=1,mode='nearest')
    mix = smooth((np.arange(385)-140)/16)*smooth((384-np.arange(385))/16)
    goal[:,:385,17:24] = solved+(filtered-solved)*mix[None,:,None]
    goal[:,0,17:24] = initial
    goal[:,:,24:45] = start[:,None,24:45]
    if np.max(abs(np.diff(goal,axis=1)))>.04 or not np.isfinite(goal).all():
        raise ValueError('Bad synthetic turn')
    return goal,mm,deg


def extend(y,root):
    ref = anchors(root)
    m = Arms().model
    chain = Chain(m)
    # Indices: waist pitch, two arms and both hands. The first 2820 knots
    # are from the same pickup and grinding labels, not a switched model.
    result = np.zeros((len(y),3630,29),dtype='f')
    result[:,:2820,1:22] = y
    result[:,:2820,22:] = ref[0,38:45]
    start = np.zeros((len(y),45))
    start[:,JOINTS] = result[:,2819]
    errors = []
    for i in range(0,len(start),16):
        goal,mm,deg = transfer(chain,start[i:i+16],ref)
        result[i:i+len(goal),2820:3625] = goal[:,:,JOINTS]
        errors.append([mm.max(),deg.max()])
    result[:,3625:] = result[:,3624:3625]
    lo,hi = m.actuator_ctrlrange[JOINTS].T
    peak = np.maximum(result-hi,lo-result).max()
    print('turn IK grid mm/deg',np.max(errors,axis=0),'limit excess',float(peak),flush=True)
    if peak>1.e-6 or np.max(errors)>.05:
        raise ValueError('Invalid turn solution')
    np.testing.assert_allclose(result[:,2820],result[:,2819],atol=1.e-6)
    return result


def evaluate(w,domain,failure,anchor):
    n = len(w['qpos'])
    limit = 28200+domain.rgb_lag_ms
    prefix = {k:v[:limit] if isinstance(v,np.ndarray) and v.ndim and len(v)==n else v for k,v in w.items()}
    result = grind(prefix,domain,failure if n<=limit else None,anchor)
    result.update(scope='through supported landing only',samples=n,failure=failure,landed=False)
    if not result['through_return'] or n<=limit:
        return result
    q = w['qpos']
    rot = Rotation.from_quat(q[:,[57,58,59,56]])
    tilt = np.degrees(np.arccos(rot.as_matrix()[:,2,2].clip(-1.,1.)))
    yaw = 45.+rot.as_euler('ZYX',degrees=True)[:,0]
    start = result['lift_ms']
    gaps = int((w['grip_n'][start:].min(1)<=.5).sum())
    before = float(w['fields'][anchor//100].std()*1000.)
    after = float(w['fields'][-1].std()*1000.)
    minimum = float(w['base_n'][-500:].min())
    drift = float(np.linalg.norm(q[-500:,53:56]-q[-1,53:56],axis=1).max()*1000)
    passed = (not failure and n==36300+domain.rgb_lag_ms and not gaps and minimum>.5 and
              not w['handle_mat_n'][start:].any() and (-15.<yaw[-500:]).all() and (yaw[-500:]<-5.).all()
              and tilt[limit:].max()<=3. and after<before and w['spill']<=.02 and drift<.25)
    result.update(landed=bool(passed),bottom_min_last500_N=minimum,drift_mm=drift,grip_gaps_ms=gaps,
                  spread_mm=[before,after],tilt_end_deg=float(tilt[-1]),yaw_deg=float(yaw[-1]),
                  spill=float(w['spill']),handle_max_N=float(w['handle_mat_n'][start:].max()))
    return result
