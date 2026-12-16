"""Fit local wrist-frame calibration from training-only contact labels."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def fit(data):
    a=data.reshape(-1,data.shape[-1])
    y=a[:,:12]
    x=np.c_[a[:,43:57],a[:,-66:]]
    std=np.maximum(x.std(0),np.r_[np.full(14,.00012),np.full(66,.15)])
    out=dict(mean=y.mean(0),x0=x.mean(0),std=std,weights=np.zeros((80,12)))
    for i in range(2):
        ids=np.r_[7*i:7*i+7,14+33*i:14+33*i+33]
        dest=slice(6*i,6*i+6)
        z=(x[:,ids]-out['x0'][ids])/std[ids]
        out['weights'][ids,dest]=np.linalg.solve(z.T@z+.003*len(y)*np.eye(len(ids)),z.T@(y[:,dest]-out['mean'][dest]))
    return out


def calibrate(folder):
    files=sorted(folder.glob('*.calib'))
    train=json.loads(Path(__file__).with_name('split01.json').read_text())['train']
    if len(files)<10 or any(p.stem not in train for p in files):
        raise ValueError('Need train-only snapshots')
    data=np.array([json.loads(f.read_text())[-50:] for f in files])
    errors=[]
    for j in range(len(data)):
        a=fit(np.delete(data,j,axis=0))
        row=data[j,-1]
        x=np.r_[row[43:57],row[-66:]]
        pred=a['mean']+((x-a['x0'])/a['std']).clip(-4,4)@a['weights']
        errors.append(pred-row[:12])
    print(len(data),'cross-fitted rms (mm / axis)',np.round(np.mean(np.square(errors),axis=0)**.5,5))
    return fit(data)


def slip_features(path,split=False):
    from coforobo.control.relative_servo import slip_input
    with np.load(path) as a:
        t,s=a['trace'],a['samples']
    if len(t)<100:
        return None
    active=(t[:,10]>0)&(t[:,14]<9.)
    start=int(np.argmax(active))
    if not active.any():
        return None
    x=np.c_[s[:,43:57],s[:,-66:]]
    xx=slip_input(x,np.broadcast_to(x[start],x.shape),t[:,14],t[:,15])
    # True lateral error minus the estimate made from the frozen grip frame.
    y=t[:,11:13]-t[:,1:3]
    use=(np.arange(len(t))>=start)&(t[:,14]<13.)&(t[:,10]>0)
    if use.sum()<25:
        return None
    if split:
        y0=y[use][:20].mean(0)
        return xx[use],y[use]-y0,np.r_[x[start],s[start,12:43]],y0
    return xx[use],y[use]


def slip_model(rows,reg=.002):
    x=np.concatenate([a for a,b in rows])
    y=np.concatenate([b for a,b in rows])
    mx=x.mean(0)
    sx=np.maximum(x.std(0),np.r_[np.full(14,.00012),np.full(6,.25),np.full(14,.00012),np.full(8,.2),np.ones(5)*.1])
    z=((x-mx)/sx).clip(-4,4)
    weights=np.linalg.solve(z.T@z+reg*len(y)*np.eye(z.shape[1]),z.T@(y-y.mean(0)))
    return dict(mx=mx,sx=sx,bias=y.mean(0),slip=weights)


def base_model(rows):
    from coforobo.control.relative_servo import base_features
    x=np.stack([r[2] for r in rows])
    y=np.stack([r[3] for r in rows])
    out=dict(zero=x.mean(0),sigma=x.std(0).clip(np.r_[np.full(14,.00008),np.full(66,.12),np.full(31,.002)]))
    z=base_features(x,out)
    out.update(intercept=y.mean(0),base=np.linalg.solve(z.T@z+.055*len(z)*np.eye(z.shape[1]),z.T@(y-y.mean(0))))
    return out


def fit_slip(root,folders,target,split=False):
    train=json.loads(Path(__file__).with_name('split01.json').read_text())['train']
    rows={}
    for folder in folders:
        for path in sorted((root/folder).glob('*.npz')):
            if path.stem not in train and path.stem not in {f'train_{1427300000+i}' for i in range(80)}:
                raise ValueError('Expected training-only telemetry')
            row=slip_features(path,split)
            if row is not None:
                rows[(folder,path.stem)]=row
    names=sorted({n for k,n in rows})
    if len(names)<10:
        raise ValueError('Incomplete training set')
    for fold in [0,1,2]:
        test=set(names[fold::3])
        a=slip_model([v[:2] for (k,n),v in rows.items() if n not in test])
        residuals=[]
        for (k,n),(x,y,*_) in rows.items():
            if n in test:
                pred=a['bias']+((x-a['mx'])/a['sx']).clip(-4,4)@a['slip']
                residuals.extend(np.c_[y,y-pred])
        print('fold',fold,'before/after (mm)',np.sqrt(np.mean(np.square(residuals),0)).round(3))
    with np.load(root/'calibration.npz') as data:
        weights=dict(data)
    if split:
        weights.update(base_model(list(rows.values())))
    with (root/target).open('xb') as f:
        np.savez(f,**weights,**slip_model([v[:2] for v in rows.values()]))
    print(target,len(rows),'traces',len(names),'training scenes')


if __name__=='__main__':
    import sys
    root=Path('out/student06')
    if len(sys.argv)>1:
        fit_slip(root,sys.argv[2:],sys.argv[1],split=sys.argv[1].startswith('split'))
    else:
        np.savez(root/'calibration.npz',**calibrate(root/'bank'))
