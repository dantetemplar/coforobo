"""Measure divergence of live unmodified controls after freeing the RGB stream.

This is not a sensor intervention. Neither record uses swapped tactile data.
The paired exposure prefix is checked exactly; the later comparison is
observational, not an attribution of every difference to a particular sensor.
"""
import argparse
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.common.stable_review import load


def first_cross(values,threshold):
    times = np.flatnonzero(values>threshold)
    return int(times[0]) if times.size else None


def onset(a,b):
    n = min(len(a),len(b))
    change = np.abs(a[:n].astype(float)-b[:n]).reshape(n,-1).max(axis=1)
    first = first_cross(change,0.)
    return dict(first=first,initial=None if first is None else float(change[first]),
                maximum=float(change.max()),over_one_micro=first_cross(change,1.e-6))


def case(root,dest,row,index):
    folder = root/row['name']
    sham = dest/f'{index}_sham'
    info = load(sham/'initial.json')
    if (info['intervention']!='right-taxels-sham' or info['reference']!=row['name']
            or info['exchange_plan']!=digest(dest/'plan.json')
            or any(info[k]!=v for k,v in load(folder/'initial.json').items())):
        raise ValueError('Different sham setup')
    with np.load(sham/'packets.npz') as data:
        np.testing.assert_array_equal(np.load(sham/'received.npy')[:len(data['q'])-1],data['touch'][:-1,1])
    with np.load(folder/'observations.npz') as a,np.load(sham/'observations.npz') as b:
        observations = {k:onset(a[k],b[k]) for k in ('estimate','sensors','previous')}
        # Avoid materializing the entire RGB pair in float64.
        x,y = a['rgb'],b['rgb']
        n = min(len(x),len(y))
        first = first_cross((x[:n]!=y[:n]).reshape(n,-1).any(axis=1),0.)
        rgb_ms = None if first is None else int(b['ticks'][first])
        if first is not None and first<=450:
            raise ValueError('Unexpected camera prefix')
    with np.load(folder/'world.npz') as a,np.load(sham/'world.npz') as b:
        commands = {k:onset(a[k],b[k]) for k in ('nominal','desired','ctrl','qpos')}
        first = commands['nominal']['first']
        if first is not None and first<45000+row['lag']:
            raise ValueError('Unexpected actuator prefix')
        n = min(len(a['qpos']),len(b['qpos']))
        delta = np.linalg.norm(a['qpos'][:n,60:63]-b['qpos'][:n,60:63],axis=1)*1000
        tamper = dict(first_10um_ms=first_cross(delta,.01),first_100um_ms=first_cross(delta,.1),
                      peak_mm=float(delta.max()),matched_duration_ms=n)
    return dict(seed=row['seed'],earliest_changed_rgb_delivery_ms=rgb_ms,observations=observations,
                commands=commands,tamper=tamper,original_failure=load(folder/'result.json')['failure'],
                sham_failure=load(sham/'result.json')['failure'],sham_world=digest(sham/'world.npz'))


def report(root,dest):
    rows = [case(root,dest,row,i) for i,row in enumerate(load(dest/'plan.json')['rows'])]
    for r in rows:
        print(r['seed'],r['commands']['nominal'],r['tamper'],r['original_failure'],r['sham_failure'])
    return dict(scope='two sham comparisons only; not reliability',rows=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    result = report(args.root,args.dest)
    path = args.dest/'sensitivity.json'
    if args.check:
        if result!=load(path):
            raise ValueError('Different sensitivity report')
    else:
        save(path,result)
