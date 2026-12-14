"""Calibrate the hand readout using only grouped development roll-ins.

Select ridge/short-trace weights by out-of-fold lateral error. Each of five
regions has equal influence, each observed reset equal weight within a region.
No test rows, pressure labels or timestamps enter the fitted angular policy.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.grip.grasp_delta import weights
from experiments.grip.grasp_motor import angular
from experiments.grip.history_motor import LAGS
from experiments.common.stable_review import load
from experiments.grip.stroke_observer_probe import FLOOR,REGIONS
from experiments.grip.stroke_pool import pooled
from experiments.grip.train_history_motor import compile_head,fit_trust


def importance(seeds,minimum):
    if minimum<1:
        raise ValueError('Invalid sample count floor')
    _,index,counts = np.unique(seeds,return_inverse=True,return_counts=True)
    w = 1./np.maximum(counts[index],minimum)
    return w/w.sum()


def fit(x,y,seeds,minimum,ridge):
    if ridge<=0 or len(x)!=len(seeds) or not len(x):
        raise ValueError('Invalid calibration set')
    w = importance(seeds,minimum)
    center = np.einsum('n,nij->ij',w,y)
    mean = np.einsum('n,nij->ij',w,x)
    scale = np.maximum(np.sqrt(np.einsum('n,nij->ij',w,(x-mean)**2)),np.tile(FLOOR,len(LAGS)))
    z = ((x-mean)/scale).clip(-5.,5.)
    models = []
    for i in range(2):
        gram = z[:,i].T @ (w[:,None]*z[:,i])
        reg = max(1.e-9,ridge*np.trace(gram)/len(np.unique(seeds)))
        coef = np.linalg.solve(gram+reg*np.eye(len(gram)),z[:,i].T @ (w[:,None]*(y[:,i]-center[i])))
        models.append(np.vstack([coef,center[i]]))
    return mean,scale,np.stack(models)


def predict(x,params):
    mean,scale,coef = params
    z = ((x-mean)/scale).clip(-5.,5.)
    return np.stack([z[:,i] @ coef[i,:-1]+coef[i,-1] for i in range(2)],axis=1)


def export(params,mapping):
    mean,scale,coef = params
    blocks = [sign*np.einsum('kj,il->ijkl',coef[i],mapping) for i,sign in enumerate((-1.,1.))]
    return mean,scale,mapping,np.stack(blocks).reshape(-1,7)


def scores(error,seed,offset):
    rows = {}
    for name,(a,b) in REGIONS.items():
        mask = (offset>=a)&(offset<b)
        w = weights(seed[mask])
        rows[name] = float(np.sqrt(np.average(np.sum(error[mask,:2]**2,axis=1),weights=w)))
    return rows


def study(root):
    torch.set_num_threads(1)
    torch.manual_seed(39421)
    parent,extra = root/'strokeobserved2.npz',root/'strokeextras1.npz'
    data = pooled(parent,extra)
    keep = ~data['teacher'] & ~data['test']
    x,y,seeds,proj,rel,t = [data[k][keep] for k in ('x','y','seed','projection','relative','offset')]
    del data
    features = x.transpose(0,2,1,3).reshape(len(x),2,-1)
    base = root/'griptime3'
    reference = load(base/'fit.json')
    model = base/'hand.pt'
    if (digest(parent)!=reference['cache'] or digest(extra)!=reference['extra'] or
            digest(model)!=reference['hand'] or np.unique(seeds).tolist()!=reference['seeds'] or
            len(x)!=reference['samples'] or not reference['learner_only']):
        raise ValueError('Different learner-only split')
    old = torch.load(model,weights_only=True,map_location='cpu')
    mapping = old['translation'].numpy()
    # The unmodified option must reconstruct the actual nested model.
    original = compile_head(x,y,seeds,mapping)
    baseline = export(fit(features,y,seeds,1,.01),mapping)
    fields = ('mean','scale','translation','products')
    for key,p,q in zip(fields,original,baseline,strict=True):
        np.testing.assert_array_equal(p,q)
        np.testing.assert_allclose(q,old[key].numpy(),atol=1.e-10,rtol=0.)
    folds = np.array_split(np.random.default_rng(4137).permutation(np.unique(seeds)),5)
    rows = []
    best = None
    for minimum in (1,50,200):
        for ridge in (.01,.003,.03):
            pred = np.empty_like(y)
            for group in folds:
                held = np.isin(seeds,group)
                params = fit(features[~held],y[~held],seeds[~held],minimum,ridge)
                pred[held] = predict(features[held],params)
            err = np.einsum('nhij,nhj->nhi',proj,pred-y)
            difference = err[:,1]-err[:,0]
            parts = scores(difference,seeds,t)
            loss = float(np.mean(list(parts.values())))
            print(minimum,ridge,round(loss,4),[round(v,4) for v in parts.values()],flush=True)
            row = dict(minimum=minimum,ridge=ridge,loss=loss,parts=parts)
            rows.append(row)
            if best is None or loss<best[0]['loss']:
                best = row,rel+difference
    selected,estimated = best
    fitted = fit(features,y,seeds,selected['minimum'],selected['ridge'])
    params = export(fitted,mapping)
    trust,_ = fit_trust(x,rel[:,:2],estimated[:,:2],seeds,params)
    # Independent equivalence of fitted offsets and the compiled angular map.
    for ids in np.array_split(np.arange(len(x)),32):
        actual = angular(np.zeros((len(ids),2,3)),proj[ids],features[ids],*params)
        vec = np.einsum('nhij,nhj->nhi',proj[ids],predict(features[ids],fitted))
        np.testing.assert_allclose(actual,(vec[:,1]-vec[:,0]) @ mapping,atol=1.e-8,rtol=0.)
    state = dict(old,trust=trust.state_dict())
    state.update({k:torch.from_numpy(v) for k,v in zip(fields,params,strict=True)})
    report = dict(scope='training cross-validation only, no physical claim',parent=reference['hand'],
                  cache=reference['cache'],extra=reference['extra'],seeds=reference['seeds'],samples=len(x),
                  folds=[v.tolist() for v in folds],options=rows,selected=selected)
    return state,report


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    state,info = study(args.root)
    model = args.dest/'hand.pt'
    if args.check:
        saved = torch.load(model,weights_only=True,map_location='cpu')
        if saved.keys()!=state.keys():
            raise ValueError('Different model fields')
        for k,v in state.items():
            if isinstance(v,(torch.Tensor,dict)):
                torch.testing.assert_close(saved[k],v,rtol=0.,atol=0.)
            elif type(saved[k]) is not type(v) or saved[k]!=v:
                raise ValueError(f'Different model metadata: {k}')
        if dict(info,hand=digest(model))!=load(args.dest/'fit.json'):
            raise ValueError('Changed calibration')
    else:
        args.dest.mkdir(exist_ok=False)
        with model.open('xb') as f:
            torch.save(state,f)
        save(args.dest/'fit.json',dict(info,hand=digest(model)))
