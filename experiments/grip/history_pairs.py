"""Matched physical measurements, never episode credit for a local branch.

The 1250-ms common window can include material contact. Also measure the
250 ms ending strictly before ANY observed upward load in either branch.
A longer tail is analysed separately; some commands are diagnostic extensions.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.common.dense_clearance import intersections
from experiments.common.press_cell import Station
from experiments.common.stable_review import load

WINDOW = 1250


def first(mask):
    indices = np.flatnonzero(mask)
    return int(indices[0]) if len(indices) else len(mask)


def common_air(a,b):
    end = min(first(a>0.),first(b>0.),WINDOW)
    if end<250:
        raise ValueError('Insufficient unloaded samples')
    return end


def metrics(q):
    left = Rotation.from_quat(q[:,[57,58,59,56]])
    right = Rotation.from_quat(q[:,[64,65,66,63]])
    rel = left.inv().apply(q[:,60:63]-q[:,53:56])*1000
    tilt = np.degrees(np.arccos((left.inv()*right).as_matrix()[:,2,2].clip(-1.,1.)))
    return rel,tilt


def window(rel,tilt,end):
    offset = np.linalg.norm(rel[end-250:end,:2],axis=1)
    return dict(rms_mm=float(np.sqrt(np.mean(offset**2))),end_mm=rel[end-1].tolist(),
                max_tilt_deg=float(np.max(tilt[end-250:end])),end_tilt_deg=float(tilt[end-1]))


def inspect(root,folder,names,models):
    source = load(folder/'branch/source.json')
    path = Path(source['source'])
    tick = source['tick']
    cfg = Station.from_record(source['domain'])
    if cfg.seed>=10**9 or cfg.pulse or tick!=45000 or digest(path/'world.npz')!=source['hash']:
        raise ValueError('Different source')
    old = load(folder/'control/result.json')
    if not old['replay_errors'] or max(old['replay_errors'].values())!=0.:
        raise ValueError('Unverified prefix')
    with np.load(path/'world.npz') as data:
        drive = data['nominal'][tick:]
        state = data['qpos'][tick]
    trials = []
    for key,model in zip(names,models,strict=True):
        p = folder/key
        info = load(p/'result.json')
        if (info['seed']!=cfg.seed or info['hand']!=digest(root/model/'hand.pt') or info['autonomous']
                or info['donor'] or not info['projected'] or info['recorded']!=len(drive)):
            raise ValueError('Expected paired ordinary local probes')
        with np.load(p/'world.npz') as data,np.load(p/'packets.npz') as signals:
            q = data['qpos']
            pressure = data['tool_forces'][:,2,2]
            nominal = data['nominal']
            # Refused commands have a sensor packet but no completed trace step.
            issued = signals['desired'][:len(q)]
        n = len(q)
        overlap = min(n,len(drive))
        if (min(overlap,len(issued))<WINDOW or info['samples']!=n or n-overlap!=info['extended']
                or len(issued)!=n or len(pressure)!=n or not np.isfinite(q).all()):
            raise ValueError('Truncated physical comparison')
        np.testing.assert_array_equal(q[0],state)
        np.testing.assert_array_equal(nominal[:overlap],drive[:overlap])
        trials.append((q,pressure,nominal,issued,info))
    n = min(len(t[0]) for t in trials)
    np.testing.assert_array_equal(trials[0][2][:n],trials[1][2][:n])
    shared = min(n,len(drive))
    air = common_air(*(t[1][:shared] for t in trials))
    joint = np.abs(trials[0][3][:shared,31:38]-trials[1][3][:shared,31:38]).max(1)*1000
    loaded = (trials[0][1][:shared]>.5)&(trials[1][1][:shared]>.5)
    row = dict(name=folder.name,seed=cfg.seed,shared_unextended_ms=shared,air_end_exclusive=air,
               first_change_above_001_mrad=first(joint>.01) if (joint>.01).any() else None,
               max_arm_change_mrad=float(joint.max()),jointly_loaded_ms=int(loaded.sum()),
               p95_arm_change_loaded_mrad=float(np.percentile(joint[loaded],95)) if loaded.any() else None)
    model = None
    for key,(q,force,_,_,info) in zip(names,trials,strict=True):
        rel,tilt = metrics(q)
        result = dict(air=window(rel,tilt,air),fixed=window(rel,tilt,WINDOW),
                      fixed_peak_N=float(force[:WINDOW].max()),peak_N=float(force.max()),
                      unsupported_ms=info['unsupported_ms'],failure=info['failure'],extended=info['extended'],
                      peak_offset_mm=info['max_offset_mm'],world=digest(folder/key/'world.npz'),
                      packets=digest(folder/key/'packets.npz'))
        if not info['failure']:
            if model is None:
                model,_ = cfg.build()
            hits,narrow = intersections(model,q)
            result.update(mesh_hits=len(hits),narrow_samples=narrow,first_hit_ms=hits[0] if hits else None,
                          max_z_after_peak_mm=float(rel[force.argmax():,2].max()),end_z_mm=float(rel[-1,2]))
        row[key] = result
    print(folder.name,shared,air,[(round(row[k]['air']['rms_mm'],3),round(row[k]['fixed']['rms_mm'],3),
          row[k].get('mesh_hits'),row[k]['extended']) for k in names],flush=True)
    return row


def compare(root,names,models):
    rows = [inspect(root,root/f'{kind}stroke{i}',names,models) for kind in 'onm' for i in range(4)]
    if len(set(r['seed'] for r in rows))!=len(rows):
        raise ValueError('Repeated scene')
    summary = {}
    for area in ('air','fixed'):
        rms = np.array([[r[k][area]['rms_mm'] for k in names] for r in rows])
        tilt = np.array([[r[k][area]['end_tilt_deg'] for k in names] for r in rows])
        summary[area] = dict(median_rms_mm=np.median(rms,axis=0).tolist(),
                             pooled_rms_mm=np.sqrt(np.mean(rms**2,axis=0)).tolist(),
                             improved=int((rms[:,1]<rms[:,0]).sum()),median_tilt_deg=np.median(tilt,axis=0).tolist())
    print(summary,flush=True)
    return dict(scope='paired diagnostic only, never full episodes',names=names,models=models,rows=rows,summary=summary)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--names',nargs=2,default=['solo8','trusted'])
    p.add_argument('--models',nargs=2,default=['fine8','griptime2'])
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    result = compare(args.root,args.names,args.models)
    if args.check:
        if result!=load(args.dest):
            raise ValueError('Different physical history comparison')
    else:
        save(args.dest,result)
