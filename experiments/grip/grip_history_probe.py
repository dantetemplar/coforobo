"""Offline only: separate hand-in-grip variance from motion of the measured wrists.

Fixed times define audit slices, not policy features. Each label is in the
corresponding wrist's local frame; prediction only sees preceding hand packets.
No physical trials, controller, metric or acceptance criteria are changed.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from experiments.common.cell_teacher import save
from experiments.grip.pair_feedback import Arms
from experiments.common.stable_review import load

TRAIN = ('together?','tuned?','sides?_?','adaptiveb?','detailed?')
DEV = ('tangent?_?','visible?_?')
TIMES = (45000,46000,48200,50100)
LAGS = (0,100,300,800,1400,2400,3700)


def history(q,tau,touch,at):
    """Average the last 50 ms ending strictly before each requested observation."""
    ids = np.asarray(at)[:,None,None]-np.asarray(LAGS)[None,:,None]-np.arange(1,51)
    if ids.min()<0 or ids.max()>=min(len(x) for x in (q,tau,touch)):
        raise ValueError('Missing prior packets')
    def fingers(x):
        return x[ids,31:].mean(2).reshape(len(at),len(LAGS),2,7)
    return np.concatenate([fingers(q),fingers(tau),touch[ids].mean(2)],axis=-1)


def extract(path,arms):
    initial = load(path/'initial.json')
    domain = initial['domain']
    if domain['seed']>=10**9 or domain['pulse'] or initial['scope']!='full-development' or 'intervention' in initial:
        raise ValueError('Expected ordinary development episode')
    steps = load(path/'prefix.json')['samples']
    at = np.asarray(TIMES)+domain['rgb_lag_ms']
    at = at[at<steps]
    if not len(at):
        return []
    # Use the same previously delivered packet for both robot FK and labels.
    with np.load(path/'packets.npz') as data:
        q = data['q']
        features = history(q,data['tau'],data['touch'],at)
    with np.load(path/'world.npz') as data:
        actual = data['qpos'][at-1]
        pressure = data['tool_forces'][at-1,2,2]
    np.testing.assert_array_equal(q[at-1][:,arms.order],actual[:,arms.address])
    rows = []
    for i,(angles,state) in enumerate(zip(q[at-1],actual,strict=True)):
        p,r = arms.forward(angles)
        base = Rotation.from_quat(state[[4,5,6,3]]).inv()
        basket = Rotation.from_quat(state[[57,58,59,56]])
        xyz = state[[53,54,55,60,61,62]].reshape(2,3)
        # Both tools in the same root frame as the bare robot. Translation
        # between the wrists is not part of the unknown attachment deviation.
        targets = 1000*(base.apply(xyz-state[:3])+arms.model.qpos0[:3])
        local = np.einsum('hji,hj->hi',r,targets-p)
        basis = (base*basket).inv().as_matrix()
        rel = basis @ (targets[1]-targets[0])
        np.testing.assert_allclose(rel,1000*basket.inv().apply(xyz[1]-xyz[0]),atol=1.e-9)
        rows.append(dict(seed=domain['seed'],name=path.name,at=TIMES[i],x=features[i],y=local,
                         projection=basis @ r,relative=rel,pressure=pressure[i]))
    return rows


def collect(root,dest,patterns):
    arms = Arms()
    rows,missing = [],[]
    for pattern in patterns:
        for path in sorted(root.glob(pattern)):
            if not path.is_dir():
                continue
            samples = extract(path,arms)
            if not samples:
                missing.append(path.name)
            rows.extend(samples)
        print(pattern,len(rows),flush=True)
    if not rows or len(set((x['name'],x['at']) for x in rows))!=len(rows):
        raise ValueError('Empty or repeated source')
    with dest.open('xb') as f:
        np.savez_compressed(f,missing=np.asarray(missing,dtype='U'),**{k:np.stack([r[k] for r in rows]) for k in rows[0]})


def predict(x,y,train,kind):
    # N x lag x hand x (7 measured q + 7 torque + 33 pressure cells).
    outputs = []
    floor = np.repeat([.0002,.015,.05],[7,7,33])
    for h in range(2):
        v = x[:,:,h]
        avg = y[train,h].mean(0)
        if kind=='fixed':
            outputs.append(np.broadcast_to(avg,(len(x),3)))
            continue
        band = {'q':slice(7),'tau':slice(7,14),'touch':slice(14,None),'fused':slice(None)}[kind.split('_')[0]]
        size = len(LAGS) if kind.endswith('_history') else 1
        z = v[:,:size,band].reshape(len(x),-1)
        scale = np.maximum(z[train].std(0),np.tile(floor[band],size))
        z = ((z-z[train].mean(0))/scale).clip(-5.,5.)
        kernel = z @ z[train].T
        ridge = max(1.e-8,.05*np.diag(kernel[train]).mean())
        weights = np.linalg.solve(kernel[train]+ridge*np.eye(train.sum()),y[train,h]-avg)
        outputs.append(avg+kernel @ weights)
    return np.stack(outputs,axis=1)


def score(data):
    result = dict(scope='grouped offline diagnostic, not rollout success',missing=data['missing'].tolist(),slices={})
    for tick in TIMES:
        mask = data['at']==tick
        seeds = data['seed'][mask]
        train = seeds<17400000
        if not train.any() or train.all() or seeds.max()>=10**9:
            raise ValueError('Missing group')
        test = ~train
        rel = data['relative'][mask][test]
        names = data['name'][mask][test]
        x,y = data['x'][mask],data['y'][mask]
        row = dict(train_records=int(train.sum()),train_seeds=len(np.unique(seeds[train])),
                   test_records=len(names),test_seeds=len(np.unique(seeds[test])),test=names.tolist(),
                   actual_mm=rel.tolist(),pressure_N=data['pressure'][mask][test].tolist(),results={})
        for kind in ('fixed','q','tau','touch','fused','q_history','tau_history','touch_history','fused_history'):
            estimate = predict(x,y,train,kind)
            residual = np.einsum('nhij,nhj->nhi',data['projection'][mask][test],(estimate-y)[test])
            errors = np.concatenate([residual,residual[:,1:]-residual[:,:1]],axis=1)[:,:,:2]
            norms = np.linalg.norm(errors,axis=-1)
            # Repeated variants of a seed share one vote in the RMS figure.
            rms = np.sqrt(np.mean([np.mean(norms[seeds[test]==s]**2,axis=0) for s in np.unique(seeds[test])],axis=0))
            row['results'][kind] = dict(rms_left_right_relative_mm=rms.tolist(),
                                        p95_relative_mm=float(np.percentile(norms[:,2],95)),errors_xy_mm=errors.tolist())
            print(tick,kind,*np.round(rms,3),round(row['results'][kind]['p95_relative_mm'],3))
        result['slices'][str(tick)] = row
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','cache','report'):
        p.add_argument(key,type=Path)
    p.add_argument('--check',action='store_true')
    p.add_argument('--test',nargs='+',default=list(DEV))
    args = p.parse_args()
    if not args.check:
        collect(args.root,args.cache,TRAIN+tuple(args.test))
    with np.load(args.cache) as archive:
        results = score(dict(archive))
    if args.check:
        if results!=load(args.report):
            raise ValueError('Different grouped probe')
    else:
        save(args.report,results)
