"""Offline decomposition of lateral centering errors on matched DAgger histories.

This never drives a robot. A teacher and learner start at the same physical
state; normalized alignment is the one used by train_compress. The differences
are geometric bookkeeping, not a causal model of the result of an intervention.
"""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.common.policy import OUT
from experiments.common.stable_review import load


def alignment(report):
    start = report['prior']
    stages = report['stages']
    end = start+stages['rejoin']-stages['press']
    turn = start+stages['unload']-stages['press']
    if report['failure'] or report['autonomous'] or not start<turn<end:
        raise ValueError('Need completed privileged label')
    return np.r_[np.linspace(start,turn-1,3050),np.linspace(turn,end-1,3850)].round().astype(int)


def wrist(model,states,goals=None):
    d = mj.MjData(model)
    body = model.body('right_hand_mount').id
    points,frames = [],[]
    for i,state in enumerate(states):
        d.qpos[:] = state[:52]
        if goals is not None:
            d.qpos[7:52] = goals[i]
        mj.mj_kinematics(model,d)
        points.append(d.xpos[body].copy())
        frames.append(d.xmat[body].reshape(3,3).copy())
    return np.asarray(points)*1000,np.asarray(frames)


def apply(frame,point):
    return (frame @ point[...,None])[...,0]


def components(model,student,teacher):
    q,goal = student
    t,ref = teacher
    frame = Rotation.from_quat(q[:,[57,58,59,56]]).inv().as_matrix()
    top = 1000*t[:,60:63]
    current = 1000*q[:,60:63]
    centre = 1000*q[:,53:56]
    origin = 1000*t[:,53:56]
    pos,rot = wrist(model,t)
    # Fix the lever at its teacher value for the two kinematic contrasts.
    lever = apply(rot.transpose(0,2,1),top-pos)
    def point(state,commands=None):
        p,r = wrist(model,state,commands)
        return p+apply(r,lever)
    rigid = point(q)
    command = point(q,goal)-point(t,ref)
    # These four terms telescope exactly. Tracking includes arm compliance
    # under load. Grip includes all relative motion of the tool in the hand.
    terms = [command,rigid-top-command,current-rigid,origin-centre]
    raw = current-centre
    target = top-origin
    np.testing.assert_allclose(sum(terms),raw-target,rtol=0.,atol=1.e-9)
    return np.stack([apply(frame,v) for v in [raw,target,*terms]],axis=1)


def compare(folder,model):
    source = load(folder/'source.json')
    report = load(folder/'report.json')
    path = Path(source['source'])
    if source['seed']>=10**9 or source['world']!=digest(path/'world.npz'):
        raise ValueError('Wrong development roll-in')
    tick = report['stages']['press']
    if tick!=source['teacher_from_ms']:
        raise ValueError('No common query boundary')
    with np.load(path/'world.npz') as data:
        learner = data['qpos'][tick:]
        force = data['tool_forces'][tick:,2,2]
        desired = data['desired'][tick:]
    with np.load(folder/'labels.npz') as data:
        at = alignment(report)[:len(learner)]
        np.testing.assert_array_equal(learner[0],data['qpos'][at[0]])
        # Include the last available command even when physics stops early.
        indices = np.unique(np.r_[np.arange(0,len(at),50),len(at)-1])
        target = data['qpos'][at[indices]],data['desired'][at[indices]]
        reference_force = data['tool_forces'][at[indices],2,2]
    traces = components(model,(learner[indices],desired[indices]),target)
    slices = {}
    for label,valid in [('entry',(indices>=850)&(indices<1850)),
                        ('load',(indices>=1850)&(indices<3050)),
                        ('release',(indices>=3050)&(indices<4600)),
                        ('withdraw',(indices>=4600)&(indices<6100))]:
        if not valid.any():
            continue
        values = traces[valid,:,:2]
        error = values[:,0]-values[:,1]
        samples = indices[valid]
        # Sum of signed shares is 1. Negative values oppose the net error.
        shares = np.einsum('nki,ni->k',values[:,2:],error)/max(1.e-12,np.sum(error**2))
        slices[label] = dict(count=int(valid.sum()),rms_mm=np.sqrt(np.mean(np.sum(values**2,axis=2),axis=0)).tolist(),
                             signed_share=shares.tolist(),force_mae_N=float(abs(force[samples]-reference_force[valid]).mean()),
                             final_xyz_mm=traces[valid][-1].tolist())
    return dict(name=folder.name,source=path.name,seed=source['seed'],start_ms=tick,samples=len(at),
                failure=load(path/'prefix.json')['failure'],sections=slices)


def audit(folders):
    model = mj.MjModel.from_xml_path(str(OUT.parent/'wbc_pickup_h2.xml'))
    rows = [compare(p,model) for p in folders]
    summary = {}
    for key in ('entry','load','release','withdraw'):
        available = [r['sections'][key] for r in rows if key in r['sections']]
        if available:
            rms = np.median([s['rms_mm'] for s in available],axis=0)
            share = np.median([s['signed_share'] for s in available],axis=0)
            summary[key] = dict(records=len(available),median_rms_mm=rms.tolist(),median_signed_share=share.tolist())
            print(key,len(available),'rms',np.round(rms,3),'share',np.round(share,3))
    return dict(scope='paired diagnostic, repeated seeds; not rollout success',rows=rows,summary=summary,
                columns=['live','teacher','command','tracking','grip','basket'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dest',type=Path)
    p.add_argument('folders',type=Path,nargs='+')
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    report = audit(args.folders)
    if args.check:
        if report!=load(args.dest):
            raise ValueError('Different decomposition')
    else:
        save(args.dest,report)
