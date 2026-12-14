"""Static reliability test of a frozen angular readout on disjoint recordings.

Compare gain 0, 0.5, 1 and learned trust on identical measured histories.
No feedback, modulation by the base policy, or integration in this test.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.grip.grasp_delta import weights
from experiments.grip.grasp_motor import angular
from experiments.grip.history_motor import LAGS,Trust
from experiments.common.stable_review import load
from experiments.grip.stroke_observer_probe import estimate,REGIONS


def inspect(cache,folder,extra=None):
    info = load(folder/'fit.json')
    path = folder/'hand.pt'
    if digest(path)!=info['hand'] or digest(cache)!=info['cache']:
        raise ValueError('Different sensor cache or hand')
    state = torch.load(path,weights_only=True,map_location='cpu')
    if not state['history_motor'] or tuple(state['lags'])!=LAGS:
        raise ValueError('Wrong history weights')
    model = Trust().eval()
    model.load_state_dict(state['trust'])
    params = [state[k].numpy() for k in ('mean','scale','translation','products')]
    with np.load(cache) as data:
        test = data['test']
        x,y,seeds = [data[k] for k in ('x','y','seed')]
        if not np.array_equal(data['lags'],LAGS):
            raise ValueError('Different training sample')
        rel,proj,t,teacher = [data[k][test] for k in ('relative','projection','offset','teacher')]
    if extra:
        from experiments.grip.stroke_pool import pooled
        if digest(extra)!=info.get('extra') or not info.get('learner_only'):
            raise ValueError('Different learner roll-ins')
        corpus = pooled(cache,extra)
        use = corpus['test']|~corpus['teacher']
        x,y,seeds,test = [corpus[k][use] for k in ('x','y','seed','test')]
        del corpus
    if np.unique(seeds[~test]).tolist()!=info['seeds'] or (~test).sum()!=info['samples']:
        raise ValueError('Different training sample')
    predicted = estimate(x,y,seeds,test,'memory')
    delta = np.einsum('nhij,nhj->nhi',proj,predicted-y[test])
    estimated = rel+delta[:,1]-delta[:,0]
    observed = x[test].transpose(0,2,1,3).reshape(len(rel),2,-1)
    center,scale,mapping,_ = params
    z = ((observed-center)/scale).reshape(len(rel),2,len(LAGS),68).transpose(0,2,1,3)
    with torch.no_grad():
        trust = model(torch.from_numpy(z.clip(-5.,5.).astype('f'))).numpy()
    # Audit the compilation independently in each true basket frame. No
    # such frame is provided to HistoryMotor, which uses only wrist FK.
    points = -np.einsum('nhij,nhj->nhi',proj,y[test])
    points[:,1] += rel
    for ids in np.array_split(np.arange(len(rel)),16):
        angles = angular(points[ids],proj[ids],observed[ids],*params)
        np.testing.assert_allclose(angles,estimated[ids] @ mapping,rtol=0.,atol=1.e-8)
    report = {}
    for key in ('learner','teacher'):
        rows = {}
        for name,(a,b) in REGIONS.items():
            mask = (teacher==(key=='teacher'))&(t>=a)&(t<b)
            ids = seeds[test][mask]
            if not len(ids):
                continue
            w = weights(ids)
            w /= w.sum()
            row = dict(samples=len(ids),seeds=len(np.unique(ids)),mean_trust=float(w @ trust[mask]))
            for label,gain in (('zero',0.),('half',.5),('full',1.),('trust',trust[mask,None])):
                diff = rel[mask,:2]-gain*estimated[mask,:2]
                err = np.linalg.norm(diff,axis=1)
                row[label] = dict(rms_mm=float(np.sqrt(w @ (err**2))),p95_mm=float(np.percentile(err,95)))
            rows[name] = row
            print(key,name,round(row['mean_trust'],3),[round(row[k]['rms_mm'],3) for k in ('zero','half','full','trust')])
        report[key] = rows
    return dict(scope='static diagnostic, not simulated feedback',weights=info['hand'],cache=info['cache'],
                tests=np.unique(seeds[test]).tolist(),scores=report)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('cache','folder','dest'):
        p.add_argument(k,type=Path)
    p.add_argument('--check',action='store_true')
    p.add_argument('--extra',type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    result = inspect(args.cache,args.folder,args.extra)
    if args.check:
        if result!=load(args.dest):
            raise ValueError('Different history verification')
    else:
        save(args.dest,result)
