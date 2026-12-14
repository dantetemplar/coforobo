"""Frozen per-hand attachment regressions across the stroke, offline only.

No object, time, load, file ID, phase or split enters the regressors. Basket
basis rotation and pressure labels are used only for diagnostics, after fit.
"""
import argparse
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.grip.grasp_delta import weights
from experiments.common.stable_review import load
from experiments.grip.stroke_observation import LAGS

FLOOR = np.repeat([.0002,.015,.05,.002,.006,.02],[7,7,33,7,7,7])
METHODS = {'fixed':(0,slice(0,0)),'skin':(1,slice(14,47)),'motors':(1,np.r_[0:14,47:68]),
           'all':(1,slice(68)),'skin_memory':(5,slice(14,47)),'memory':(5,slice(68))}
# ms from start of the offline query, not online inputs.
REGIONS = dict(approach=(0,1100),entry=(1100,1900),press=(1900,3000),
               unload=(3000,5150),exit=(5150,6951))


def estimate(x,y,seeds,test,method):
    if np.intersect1d(seeds[test],seeds[~test]).size or not test.any() or test.all():
        raise ValueError('Require disjoint scenes')
    w = weights(seeds[~test])
    w /= w.sum()
    count,band = METHODS[method]
    mean = np.einsum('n,nij->ij',w,y[~test])
    if not count:
        return np.broadcast_to(mean,y[test].shape)
    results = []
    for i in range(2):
        values = x[:,:count,i,:][:,:,band].reshape(len(x),-1)
        center = w @ values[~test]
        scale = np.maximum(np.sqrt(w @ (values[~test]-center)**2),np.tile(FLOOR[band],count))
        z = ((values-center)/scale).clip(-5.,5.)
        train = z[~test]
        gram = train.T @ (w[:,None]*train)
        reg = .01*np.trace(gram)/len(np.unique(seeds[~test]))
        coef = np.linalg.solve(gram+max(1.e-9,reg)*np.eye(len(gram)),
                               train.T @ (w[:,None]*(y[~test,i]-mean[i])))
        results.append(mean[i]+z[test] @ coef)
    return np.stack(results,axis=1)


def summary(error,actual,seeds,force):
    if not len(seeds):
        return dict(samples=0,scenes=0)
    w = weights(seeds)
    w /= w.sum()
    net = error[:,1]-error[:,0]
    distance = np.linalg.norm(net,axis=1)
    def rms(v):
        return float(np.sqrt(w @ np.sum(v*v,axis=1)))
    return dict(samples=len(seeds),scenes=len(np.unique(seeds)),relative_rms=rms(net),
                left_rms=rms(error[:,0]),right_rms=rms(error[:,1]),bias=(w @ net).tolist(),
                p95=float(np.percentile(distance,95)),true_rms=rms(actual),
                fraction_above_half=float(w @ (distance>.5)),load_N=float(w @ force))


def probe(file,static=False):
    with np.load(file) as data:
        x,y,test,seed = [data[k] for k in ('x','y','test','seed')]
        if tuple(data['lags'])!=LAGS or test.dtype!=bool or not np.isfinite(x).all():
            raise ValueError('Invalid data layout')
        pose,actual,offset,teacher,force = [data[k][test] for k in ('projection','relative','offset','teacher','pressure')]
        missing = data['manifest'][data['manifest'][:,3]=='missing',0].tolist()
    if len(np.unique(seed[test]))!=12 or len(np.unique(seed[~test]))!=34 or len(missing)!=3:
        raise ValueError('Unexpected independent scene counts')
    methods = {}
    for method in METHODS:
        prediction = estimate(x,y,seed,test,method)
        error = np.einsum('nhij,nhj->nhi',pose,prediction-y[test])[:,:,:2]
        reports = {}
        for source in ('learner','teacher'):
            rows = {}
            for name,(a,b) in REGIONS.items():
                mask = (teacher==(source=='teacher'))&(offset>=a)&(offset<b)
                rows[name] = summary(error[mask],actual[mask,:2],seed[test][mask],force[mask])
                if static and mask.any():
                    # Counterfactual algebra only: no controller, plant response,
                    # or delay here. NOT a scheduled gain for deployment.
                    rel = actual[mask,:2]
                    predicted = rel+error[mask,1]-error[mask,0]
                    w = weights(seed[test][mask])
                    rows[name]['static_residual_rms_mm'] = {
                        str(g):float(np.sqrt(np.average(np.sum((rel-g*predicted)**2,axis=1),weights=w)))
                        for g in (0.,.25,.5,.75,1.)}
            reports[source] = rows
            print(method,source,[(v['scenes'],round(v['relative_rms'],3)) if v['samples'] else None
                                 for v in rows.values()],flush=True)
        methods[method] = reports
    return dict(scope='offline attachment error in mm, not a physical outcome',dataset=digest(file),
                training=int((~test).sum()),evaluation=int(test.sum()),missing_rollins=missing,
                training_seeds=np.unique(seed[~test]).tolist(),test_seeds=np.unique(seed[test]).tolist(),methods=methods)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('file',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--check',action='store_true')
    p.add_argument('--static',action='store_true')
    args = p.parse_args()
    result = probe(args.file,args.static)
    if args.check:
        if result!=load(args.dest):
            raise ValueError('Different calibration diagnostic')
    else:
        save(args.dest,result)
