"""Select dynamics features separately per wrist with grouped training folds.

Training-only exercise. A drift penalty discourages a change in predicted
attachment as the arms move when the actual local grasp did not change. The
readout folds directly into seven angular channels. No time input or bank.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.grip.grasp_delta import CUT,weights
from experiments.grip.grasp_motor import angular
from experiments.grip.grasp_window import diagnostics


FLOOR = np.repeat([.0002,.015,.05,.002,.006,.02],[7,7,33,7,7,7])
BANDS = {'constant':slice(0,0),'skin':slice(14,47),'hands':slice(0,47),
         'skin_motion':slice(14,68),'all':slice(0,68)}


def folds(seed,n=5):
    unique = np.unique(seed)
    if len(unique)<n or unique.max()>=CUT:
        raise ValueError('Require independent training resets')
    rng = np.random.default_rng(2473)
    for subset in np.array_split(rng.permutation(unique),n):
        yield np.isin(seed,subset)


def regress(x,y,seeds,group,band,penalty,drift):
    if np.max(seeds)>=CUT:
        raise ValueError('No diagnostic examples in fit')
    w = weights(seeds)
    w /= w.sum()
    mu = w @ x
    scale = np.maximum(np.sqrt(w @ (x-mu)**2),FLOOR)
    target = w @ y
    z = ((x-mu)/scale).clip(-5.,5.)
    design = z[:,BANDS[band]]
    coef = np.zeros((69,3))
    coef[-1] = target
    if not design.shape[1]:
        return mu,scale,coef
    # Center over each real or simulated trajectory independently. Extra
    # variants share total weight with the original seed, not a new vote.
    a,b = design,y-target
    if drift:
        _,idx = np.unique(group,return_inverse=True)
        mass = np.bincount(idx,weights=w)
        def centered(v):
            avg = np.zeros((len(mass),v.shape[1]))
            np.add.at(avg,idx,w[:,None]*v)
            return v-(avg/mass[:,None])[idx]
        a = np.vstack([a,drift**.5*centered(a)])
        b = np.vstack([b,drift**.5*centered(b)])
        w = np.tile(w,2)
    gram = a.T @ (w[:,None]*a)
    alpha = penalty*np.trace(gram)/len(np.unique(seeds))
    coef[BANDS[band]] = np.linalg.solve(gram+max(alpha,1.e-9)*np.eye(len(gram)),a.T @ (w[:,None]*b))
    return mu,scale,coef


def infer(x,model):
    mu,scale,coef = model
    return ((x-mu)/scale).clip(-5.,5.) @ coef[:-1]+coef[-1]


def score(prediction,y,frame,seed):
    residual = np.einsum('nij,nj->ni',frame,prediction-y)[:,:2]
    w = weights(seed)
    distance = np.linalg.norm(residual,axis=1)
    return dict(rms_mm=float(np.sqrt(np.average(distance**2,weights=w))),
                bias_mm=np.average(residual,axis=0,weights=w).tolist(),p95_mm=float(np.percentile(distance,95)))


def choose(x,y,frame,seed,group):
    stats = []
    masks = list(folds(seed))
    for band in BANDS:
        for reg,drift in ([(0.,0.)] if band=='constant' else [(a,b) for a in (.01,.05,.25) for b in (0.,6.)]):
            pred = np.zeros_like(y)
            for held in masks:
                model = regress(x[~held],y[~held],seed[~held],group[~held],band,reg,drift)
                pred[held] = infer(x[held],model)
            stats.append(dict(band=band,penalty=reg,drift=drift,**score(pred,y,frame,seed)))
    best = min(stats,key=lambda r:r['rms_mm'])
    model = regress(x,y,seed,group,best['band'],best['penalty'],best['drift'])
    return model,dict(best=best,grid=stats)


def fit(root,cache,dest):
    with np.load(cache) as f:
        data = dict(f)
    if data['parent_hash'].item()!=digest(root/'graspwindow1.npz'):
        raise ValueError('Parent corpus changed')
    source = root/'gdelta1/hand.pt'
    state = torch.load(source,map_location='cpu',weights_only=True)
    mapping = state['translation'].numpy()
    valid = data['force']<.5
    training = data['seed']<CUT
    if not np.array_equal(~training,data['source']=='test'):
        raise ValueError('Mixed splits')
    seq,t = np.where(training[:,None]&valid)
    testing,j = np.where(~training[:,None]&valid)
    models,results = [],[]
    for h in range(2):
        x,y,frames = [data[k][:,:,h] for k in ('x','y','frame')]
        model,result = choose(x[seq,t],y[seq,t],frames[seq,t],data['seed'][seq],seq)
        results.append(result)
        models.append(model)
    # No test observation or label is used for model selection above.
    mean,scale,coef = [np.stack(parts) for parts in zip(*models,strict=True)]
    products = np.einsum('hkj,il,h->hijkl',coef,mapping,[-1.,1.]).reshape(-1,7)
    params = mean,scale,mapping,products
    predictions = []
    for h,model in enumerate(models):
        pred = infer(data['x'][testing,j,h],model)
        predictions.append(pred)
        y = data['y'][testing,j,h]
        frame = data['frame'][testing,j,h]
        results[h]['test'] = score(pred,y,frame,data['seed'][testing])
        print(h,results[h]['best'],results[h]['test'],flush=True)
    p = data['position'][testing,j]
    point = p+np.einsum('nhij,nhj->nhi',data['frame'][testing,j],np.stack(predictions,axis=1))
    motor = angular(p,data['frame'][testing,j],data['x'][testing,j],*params)
    np.testing.assert_allclose(motor,(point[:,1]-point[:,0]) @ mapping,atol=1.e-9,rtol=0.)
    windows = diagnostics(data,params)
    for row in windows:
        print(row,flush=True)
    state.update(dynamic=True,mean=torch.from_numpy(mean),scale=torch.from_numpy(scale),products=torch.from_numpy(products))
    dest.mkdir(exist_ok=False,parents=True)
    with (dest/'hand.pt').open('xb') as f:
        torch.save(state,f)
    save(dest/'fit.json',dict(cache=digest(cache),hand=digest(dest/'hand.pt'),source=digest(source),
                               train_seeds=sorted(set(data['seed'][seq].tolist())),hands=results,windows=windows))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','cache','dest'):
        p.add_argument(key,type=Path)
    args = p.parse_args()
    fit(**vars(args))
