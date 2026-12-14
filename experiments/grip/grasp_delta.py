"""Offline observability of the required translation just before pressing.

One row per physical grasp, not thousands of windows. Training targets are
local offsets of the two free tools from their corresponding wrist frames.
All variants of a reset share the same split and one vote per seed. No
pose target, elapsed time or reference frame is given to a deployed actor.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from experiments.common.cell_teacher import save
from experiments.grip.pair_feedback import Arms
from experiments.common.stable_review import load


CUT = 17452000
LAGS = (0,150,500,1300,2200)


def readings(data,at):
    idx = at-np.array(LAGS)[:,None]-np.arange(1,51)
    if idx.min()<0:
        raise ValueError('Insufficient history')
    fingers = [data[k][idx,31:].reshape(len(LAGS),50,2,7).mean(1) for k in ('q','tau')]
    return np.concatenate([*fingers,data['touch'][idx].mean(1)],axis=-1).transpose(1,0,2)


def collect_one(path,arm):
    if (path/'labels.npz').exists():
        info = load(path/'source.json')
        seed = info['seed']
        at = load(path/'report.json')['prior']
        data = world = path/'labels.npz'
    elif (path/'trajectory.npz').exists():
        meta = load(path/'report.json')
        seed,at = meta['seed'],meta['prior']
        data = world = path/'trajectory.npz'
    else:
        info = load(path/'initial.json')
        if 'intervention' in info or info['domain']['pulse']:
            raise ValueError('Not an ordinary reference')
        seed = info['domain']['seed']
        at = info['domain']['rgb_lag_ms']+45150
        data,world = path/'packets.npz',path/'world.npz'
    if seed>=10**9:
        raise ValueError('Reserved seed')
    with np.load(data) as d:
        x = readings(d,at)
        joints = d['q'][at-1]
    with np.load(world) as d:
        q = d['qpos'][at-1]
        if d['tool_forces'][at-1,2,2]>.5 or ('park_n' in d and d['park_n'][at-1]>.1):
            raise ValueError('Expected free approach')
    np.testing.assert_array_equal(joints[arm.order],q[arm.address])
    p,r = arm.forward(joints)
    base = Rotation.from_quat(q[[4,5,6,3]]).inv()
    points = 1000*(base.apply(q[[53,54,55,60,61,62]].reshape(2,3)-q[:3])+arm.model.qpos0[:3])
    y = np.einsum('hji,hj->hi',r,points-p)
    np.testing.assert_allclose(p+np.einsum('hij,hj->hi',r,y),points,atol=1.e-10,rtol=0.)
    return dict(name=str(path),seed=seed,x=x,y=y,rotation=r,points=points)


def weights(seeds):
    _,index,counts = np.unique(seeds,return_inverse=True,return_counts=True)
    return 1./counts[index]


def predict(features,targets,seeds,train,method):
    # Fingers are modeled independently to avoid encoding a particular
    # left-right pairing. Only preceding hand telemetry enters the regressor.
    if set(seeds[train])&set(seeds[~train]):
        raise ValueError('A scene crosses the split')
    if not train.any():
        raise ValueError('No training records')
    w = weights(seeds[train])
    w /= w.sum()
    center = np.einsum('n,nij->ij',w,targets[train])
    if method=='fixed':
        return np.broadcast_to(center,targets.shape)
    width = np.repeat([.0002,.015,.05],[7,7,33])
    band = {'q':slice(7),'motors':slice(14),'skin':slice(14,None),'fusion':slice(None)}[method.split('_')[0]]
    count = len(LAGS) if method.endswith('_history') else 1
    output = []
    for i in range(2):
        x = features[:,i,:count,band].reshape(len(seeds),-1)
        avg = w @ x[train]
        scale = np.maximum(np.sqrt(w @ (x[train]-avg)**2),np.tile(width[band],count))
        z = ((x-avg)/scale).clip(-5.,5.)
        design = np.sqrt(w[:,None])*z[train]
        kernel = design @ design.T
        ridge = max(1.e-10,.05*np.trace(kernel)/len(np.unique(seeds[train])))
        alpha = np.linalg.solve(kernel+ridge*np.eye(len(w)),np.sqrt(w[:,None])*(targets[train,i]-center[i]))
        output.append(center[i]+z @ design.T @ alpha)
    return np.stack(output,axis=1)


def evaluate(rows,include_variants):
    selected = [r for r in rows if include_variants or not r['variant']]
    x,y,r,points = [np.stack([v[k] for v in selected]) for k in ('x','y','rotation','points')]
    seeds = np.asarray([v['seed'] for v in selected])
    train = seeds<CUT
    if train.all() or len(set(seeds[~train]))!=8:
        raise ValueError('Missing diagnostic scene')
    test_w = weights(seeds[~train])
    test_w /= test_w.sum()
    actual = (points[:,1]-points[:,0])[~train,:2]
    result = dict(training_grasps=int(train.sum()),training_seeds=len(set(seeds[train])),
                  test=[v['name'] for v in selected if v['seed']>=CUT],actual_mm=actual.tolist(),methods={})
    for method in ('uncorrected','fixed','q','motors','skin','fusion','skin_history','fusion_history'):
        if method=='uncorrected':
            error = -actual
            side = None
        else:
            pred = predict(x,y,seeds,train,method)
            residual = np.einsum('nhij,nhj->nhi',r,pred-y)[~train,:,:2]
            side = np.sqrt(test_w @ np.sum(residual**2,axis=-1)).tolist()
            error = residual[:,1]-residual[:,0]
        size = np.linalg.norm(error,axis=1)
        rms = float(np.sqrt(test_w @ (size**2)))
        result['methods'][method] = dict(rms_mm=rms,left_right_rms_mm=side,within_half_mm=int((size<.5).sum()),
                                         errors_mm=error.tolist())
        print(include_variants,method,round(rms,4),int((size<.5).sum()),np.round(size,3),flush=True)
    return result


def run(root,cache,check):
    if not check:
        paths = [Path(p) for p in load(root/'fine6/fit.json')['sources'] if (Path(p)/'source.json').exists()
                 and (Path(p)/'labels.npz').exists()]
        paths += [root/f'wstroke{i}' for i in range(4)]
        variants = [Path(p) for p in load(root/'scatter_screen.json')['training']]
        test = [root/f'{name}0_{i}' for name in ('splay','slope') for i in range(4)]
        arms = Arms()
        rows = []
        for path in paths+variants+test:
            row = collect_one(path,arms)
            if (row['seed']>=CUT)!=(path in test):
                raise ValueError('Unplanned split')
            rows.append(dict(**row,variant=path in variants))
        with cache.open('xb') as f:
            np.savez_compressed(f,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    with np.load(cache) as data:
        rows = [dict(zip(data.files,row,strict=True)) for row in zip(*[data[k] for k in data.files],strict=True)]
    return dict(scope='offline prediction only, 45150 ms plus camera lag, not physical outcomes',
                original=evaluate(rows,False),augmented=evaluate(rows,True))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','cache','report'):
        p.add_argument(key,type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    report = run(args.root,args.cache,args.check)
    if args.check:
        if report!=load(args.report):
            raise ValueError('Different grouped prediction')
    else:
        save(args.report,report)
